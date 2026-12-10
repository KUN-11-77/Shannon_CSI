#!/usr/bin/env python3
"""Sweep enter/exit confirmation counts on the event-replay protocol.

The exit edge is controlled by ``exit_count`` and the feature history; the
static-room false-alarm rate is controlled mainly by ``enter_count``.  This
tool keeps the classifier and thresholds fixed and only changes the two
counters, so it can answer whether a stricter entry confirmation removes
short empty-room spikes without making the exit slower.

Example:
    python src/tune_hysteresis.py --features 128 \
      --enter-counts 8,15,20,25,30 --output results/reference/hysteresis_128.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "src"))
from optimize_teacher_stage1 import group_splits  # noqa: E402
from src.eval_gate_132 import (feature_matrix, gate_positions,  # noqa: E402
                               kind_of, load_gate_rule)
from src.event_replay import replay_one  # noqa: E402
from src.learning_curve import nested_sample  # noqa: E402
from src.train_final import balanced_groups, make_model, value_of  # noqa: E402

FEATURES = BASE / "results/features160_all.npz"
LONG = BASE / "results/longwindow_all.npz"


def summarize(rows: list[dict]) -> dict:
    out = {}
    for kind in ("person", "static", "artifact"):
        part = [r for r in rows if r["kind"] == kind]
        if not part:
            continue
        hours = sum(r["hours"] for r in part)
        out[kind] = {
            "groups": len(part),
            "hours": round(hours, 4),
            "events_per_hour": round(
                sum(r["events"] for r in part) / max(hours, 1e-9), 3),
            "positive_fraction": round(float(np.mean(
                [r["positive_fraction"] for r in part])), 4),
            "window_accuracy": round(float(np.mean(
                [r["window_accuracy"] for r in part])), 4),
        }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", default="128")
    parser.add_argument("--cache", type=Path, default=FEATURES)
    parser.add_argument("--long-cache", type=Path, default=LONG)
    parser.add_argument("--train-windows", type=int, default=50_000)
    parser.add_argument("--enter-counts", default="8,15,20,25,30")
    parser.add_argument("--exit-count", type=int, default=15)
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path,
                        default=BASE / "results/reference/hysteresis_128.json")
    args = parser.parse_args()

    enters = [int(v) for v in args.enter_counts.split(",") if v.strip()]
    with np.load(args.cache, allow_pickle=True) as data:
        x_all = np.asarray(data["x"], dtype=np.float32)
        y = data["y"].astype(np.int8)
        groups = data["groups"].astype(str)
        files = data["files"].astype(str)
    x = feature_matrix(x_all, args.features)

    rule = load_gate_rule(args.long_cache)
    positions, gate_groups = gate_positions(args.long_cache, files)
    folds = group_splits(y, groups, 5, args.seed)
    per_config = {str(e): [] for e in enters}

    for fold, (train, test) in enumerate(folds, 1):
        sampled = nested_sample(train, groups,
                                min(args.train_windows, len(train)), args.seed)
        xs, ys, gs = x[sampled], y[sampled], groups[sampled]
        calib_groups, fit_groups = balanced_groups(gs, ys, 0.2, args.seed + fold)
        calib = np.isin(gs, calib_groups)
        fit = np.isin(gs, fit_groups)

        cal_model = make_model("logreg", 0.01, 0.001)
        cal_model.fit(xs[fit], ys[fit])
        scores = cal_model.decision_function(xs[calib])
        empty = scores[ys[calib] == 0]
        person = scores[ys[calib] == 1]
        center = 0.5 * (float(np.median(empty)) + float(np.median(person)))
        scale = max((float(np.median(person)) - float(np.median(empty))) / 4.0,
                    1e-6)
        enter_raw = float(np.quantile(empty, 0.999))
        exit_raw = float(np.quantile(empty, 0.99))
        if exit_raw >= enter_raw:
            exit_raw = float(np.quantile(empty, 0.98))
        enter_thr = float(value_of(np.array([enter_raw]), center, scale)[0])
        exit_thr = float(value_of(np.array([exit_raw]), center, scale)[0])

        model = make_model("logreg", 0.01, 0.001)
        model.fit(xs, ys)
        for group in sorted(set(groups[test])):
            idx = np.flatnonzero(groups == group)
            values = value_of(model.decision_function(x[idx]), center, scale)
            pred = model.predict(x[idx])
            flags = np.zeros(len(idx), dtype=bool)
            selected = gate_groups == group
            for position, flag in zip(positions[selected], rule[selected]):
                at = int(np.searchsorted(idx, position))
                if at < len(idx):
                    flags[at:at + 10] = flag
            cumulative = np.concatenate(([0.0], np.cumsum(flags.astype(float))))
            starts = np.maximum(0, np.arange(len(flags)) + 1 - 300)
            smooth = ((cumulative[np.arange(len(flags)) + 1] - cumulative[starts])
                      / (np.arange(len(flags)) + 1 - starts))
            gated = values.copy()
            gated[smooth > 0.5] = 0.0
            hours = len(idx) / 50.0 / 3600.0
            base = {
                "group": group, "kind": kind_of({
                    "group": group, "label": int(y[idx][0])}),
                "hours": hours,
                "window_accuracy": float(np.mean(pred == y[idx])),
            }
            for enter_count in enters:
                res = replay_one(gated, enter_thr, exit_thr, enter_count,
                                 args.exit_count, args.stride, 80)
                row = dict(base)
                row["events"] = len(res["rises"])
                row["positive_fraction"] = float(np.mean(res["state"]))
                per_config[str(enter_count)].append(row)
        print(f"[{args.features}] fold {fold} done", flush=True)

    result = {
        "protocol": {
            "features": args.features,
            "train_windows": args.train_windows,
            "exit_count": args.exit_count,
            "stride": args.stride,
            "enter_counts": enters,
        },
        "configs": {},
    }
    for count in enters:
        result["configs"][str(count)] = summarize(per_config[str(count)])
        row = result["configs"][str(count)]
        print(f"enter={count}: static={row.get('static')} "
              f"person={row.get('person')}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=1),
                           encoding="utf-8")
    print(f"saved {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
