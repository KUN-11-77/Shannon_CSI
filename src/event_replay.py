#!/usr/bin/env python3
"""Event-level replay of a trained bundle over every log in the feature cache.

The cache stores features in recording order, computed by exactly the same
preprocessing used at training and at serial inference.  Replaying cached
features is therefore equivalent to an online replay but avoids recomputing
Hampel/windowing for 2.27M frames.  The online path is exercised separately by
``src/live_presence.py --log``.

Events are counted on the binary state after the hysteresis filter, not on
single-window decisions.  Durations assume the 50 Hz nominal rate because the
logs carry no per-frame timestamp usable after windowing.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import joblib
import numpy as np

BASE = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(BASE))


def value_of(score: np.ndarray, center: float, scale: float) -> np.ndarray:
    z = np.clip((score - center) / max(scale, 1e-9), -40, 40)
    return 100.0 / (1.0 + np.exp(-z))


def replay_one(scores: np.ndarray, enter_thr: float, exit_thr: float,
               enter_count: int, exit_count: int, stride: int,
               warmup: int) -> dict:
    above = below = 0
    state = 0
    states = np.zeros(len(scores), dtype=np.int8)
    rises = []
    for i in range(0, len(scores), stride):
        if i < warmup:
            continue
        val = scores[i]
        if val >= enter_thr:
            above += 1
            below = 0
        elif val <= exit_thr:
            below += 1
            above = 0
        else:
            above = 0
            below = 0
        if state == 0 and above >= enter_count:
            state = 1
            rises.append(i)
        elif state == 1 and below >= exit_count:
            state = 0
        states[i:i + stride] = state
    return {"state": states, "rises": rises}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path,
                        default=BASE / "results/final/model.joblib")
    parser.add_argument("--cache", type=Path,
                        default=BASE / "results/features128_all.npz")
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=80)
    parser.add_argument("--output", type=Path,
                        default=BASE / "results/event_replay.json")
    parser.add_argument("--csv-dir", type=Path, default=None)
    parser.add_argument("--csv-limit", type=int, default=4)
    args = parser.parse_args()

    bundle = joblib.load(args.bundle)
    model = bundle["model"]
    fcount = int(bundle.get("feature_count", 120))
    cal = bundle.get("calibration", {})
    center, scale = float(cal.get("center", 0.0)), float(cal.get("scale", 1.0))
    th = bundle.get("thresholds", {})
    enter_thr, exit_thr = float(th.get("enter", 60)), float(th.get("exit", 40))
    hy = bundle.get("hysteresis", {})
    enter_count, exit_count = int(hy.get("enter_count", 3)), int(hy.get("exit_count", 5))

    layout = bundle.get("feature_layout")
    with np.load(args.cache, allow_pickle=True) as data:
        if layout:
            spans = [tuple(int(v) for v in part.split(":"))
                     for part in layout.split(",")]
            limit = data["x"].shape[1]
            for a, b in spans:
                if a < 0 or b > limit or a >= b:
                    raise ValueError(
                        f"bundle expects columns {a}:{b} but cache has {limit}")
            x = np.concatenate([data["x"][:, a:b] for a, b in spans],
                               axis=1).astype(np.float32)
        else:
            x = data["x"][:, :fcount].astype(np.float32)
        y = data["y"].astype(np.int8)
        groups = data["groups"].astype(str)
        files = data["files"].astype(str)

    logs = []
    csv_paths = {}
    for name in np.unique(files):
        idx = np.flatnonzero(files == name)
        scores = value_of(model.decision_function(x[idx]), center, scale)
        res = replay_one(scores, enter_thr, exit_thr, enter_count, exit_count,
                         args.stride, args.warmup)
        hours = len(idx) / 50.0 / 3600.0
        label = int(y[idx][0])
        positive_fraction = float(np.mean(res["state"])) if len(idx) else 0.0
        rec = {
            "file": name, "group": groups[idx][0], "label": label,
            "windows": int(len(idx)), "hours": round(hours, 5),
            "mean_value": float(np.mean(scores)), "max_value": float(np.max(scores)),
            "positive_fraction": positive_fraction,
            "state_rises": len(res["rises"]),
            "state_rises_per_hour": round(len(res["rises"]) / max(hours, 1e-9), 3),
            "first_rise_seconds": round(res["rises"][0] / 50.0, 2) if res["rises"] else None,
            "thresholds": {"enter": enter_thr, "exit": exit_thr},
        }
        logs.append(rec)
        if args.csv_dir is not None and len(csv_paths) < args.csv_limit:
            args.csv_dir.mkdir(parents=True, exist_ok=True)
            path = args.csv_dir / (Path(name).stem.replace("/", "_")[:80] + ".csv")
            np.savetxt(path, np.column_stack([
                np.arange(len(idx)) / 50.0, scores, res["state"]]),
                delimiter=",", header="seconds,value,state", comments="")
            csv_paths[name] = str(path)

    empty = [r for r in logs if r["label"] == 0]
    person = [r for r in logs if r["label"] == 1]
    group_rows = {}
    for rec in logs:
        g = group_rows.setdefault(rec["group"], {
            "label": rec["label"], "hours": 0.0, "windows": 0,
            "rises": 0, "positive_fraction": []})
        g["hours"] += rec["hours"]
        g["windows"] += rec["windows"]
        g["rises"] += rec["state_rises"]
        g["positive_fraction"].append(rec["positive_fraction"])
    groups_out = {name: {
        "label": v["label"], "hours": round(v["hours"], 4),
        "windows": v["windows"], "state_rises": v["rises"],
        "state_rises_per_hour": round(v["rises"] / max(v["hours"], 1e-9), 3),
        "mean_positive_fraction": float(np.mean(v["positive_fraction"])),
    } for name, v in group_rows.items()}
    summary = {
        "bundle": str(args.bundle), "cache": str(args.cache),
        "stride": args.stride, "warmup_windows": args.warmup,
        "thresholds": {"enter": enter_thr, "exit": exit_thr},
        "hysteresis": {"enter_count": enter_count, "exit_count": exit_count},
        "empty_hours": round(sum(r["hours"] for r in empty), 4),
        "empty_events": int(sum(r["state_rises"] for r in empty)),
        "empty_events_per_hour": round(
            sum(r["state_rises"] for r in empty) /
            max(sum(r["hours"] for r in empty), 1e-9), 3),
        "empty_mean_positive_fraction": float(np.mean(
            [r["positive_fraction"] for r in empty])) if empty else None,
        "person_hours": round(sum(r["hours"] for r in person), 4),
        "person_mean_positive_fraction": float(np.mean(
            [r["positive_fraction"] for r in person])) if person else None,
        "person_logs_detected": int(sum(
            1 for r in person if r["positive_fraction"] > 0.5)),
        "person_logs_total": len(person),
    }
    result = {"summary": summary, "logs": logs, "groups": groups_out,
              "csv": csv_paths}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
