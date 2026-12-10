#!/usr/bin/env python3
"""Formal five-fold event evaluation of the periodic-interference gate.

The feature sets 120/124/128/132/152 are supported.  For every group-wise
fold the script trains the same logistic regression as the strict event
protocol: 50k windows sampled across the training groups, 20% of those groups
held out for score calibration, C=0.01, enter/exit thresholds at the
99.9%/99% quantiles of empty calibration scores, and 8/15 hysteresis.  It then
replays every held-out group and compares the main and gated state sequences.

Gate: trailing 1200 filtered amplitude frames, five conditions (dominant
frequency 0.20-1.5 Hz, segment-frequency std < 0.26, kurtosis < -0.1,
autocorrelation peak < 0.8, permutation entropy > 0.99), a flag every 10
detection windows, and a 300-window moving average of those flags.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "src"))
from optimize_teacher_stage1 import group_splits  # noqa: E402
from src.event_replay import replay_one  # noqa: E402
from src.learning_curve import nested_sample  # noqa: E402
from src.train_final import balanced_groups, make_model, value_of  # noqa: E402

FEATURES = BASE / "results/features160_all.npz"
LONG = BASE / "results/longwindow_all.npz"
GATE_INDEX = {"dominant": 13, "segment_std": 15, "kurtosis": 20,
              "autocorr": 11, "permutation": 18}


def load_gate_rule(path: Path) -> np.ndarray:
    with np.load(path, allow_pickle=True) as data:
        x = data["x"].astype(np.float64)
    return (
        (x[:, GATE_INDEX["dominant"]] > 0.20)
        & (x[:, GATE_INDEX["dominant"]] < 1.5)
        & (x[:, GATE_INDEX["segment_std"]] < 0.26)
        & (x[:, GATE_INDEX["kurtosis"]] < -0.1)
        & (x[:, GATE_INDEX["autocorr"]] < 0.8)
        & (x[:, GATE_INDEX["permutation"]] > 0.99)
    )


def gate_positions(path: Path, files: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=True) as data:
        groups = data["groups"].astype(str)
        long_files = data["files"].astype(str)
        window_idx = data["window_idx"].astype(np.int64)
    offsets = {f: int(np.flatnonzero(files == f)[0]) for f in np.unique(long_files)}
    positions = np.array([offsets[f] + w for f, w in zip(long_files, window_idx)],
                         dtype=np.int64)
    return positions, groups


def feature_matrix(x_all: np.ndarray, name: str) -> np.ndarray:
    if name == "120":
        return x_all[:, :120]
    if name == "124":
        return np.concatenate([x_all[:, :120], x_all[:, 148:152]], axis=1)
    if name == "128":
        return np.concatenate([x_all[:, :120], x_all[:, 148:156]], axis=1)
    if name == "132":
        return np.concatenate([x_all[:, :120], x_all[:, 148:160]], axis=1)
    if name == "152":
        return np.concatenate([x_all[:, :120], x_all[:, 128:160]], axis=1)
    raise ValueError(f"unsupported feature set: {name}")


def kind_of(row: dict) -> str:
    if "金属" in row["group"] or "绿植" in row["group"]:
        return "artifact"
    return "person" if row["label"] == 1 else "static"


def aggregate(rows: list[dict]) -> dict:
    out = {}
    for kind in ("person", "artifact", "static"):
        part = [r for r in rows if kind_of(r) == kind]
        if not part:
            continue
        out[kind] = {
            "groups": len(part),
            "main_events_per_hour": float(np.mean(
                [r["main_events_per_hour"] for r in part])),
            "gated_events_per_hour": float(np.mean(
                [r["gated_events_per_hour"] for r in part])),
            "main_positive": float(np.mean([r["main_positive"] for r in part])),
            "gated_positive": float(np.mean([r["gated_positive"] for r in part])),
            "main_window_acc": float(np.mean(
                [r["main_window_acc"] for r in part])),
            "gated_window_acc": float(np.mean(
                [r["gated_window_acc"] for r in part])),
        }
    empty = [r for r in rows if r["label"] == 0]
    hours = sum(r["hours"] for r in empty)
    out["overall"] = {
        "empty_groups": len(empty),
        "empty_hours": hours,
        "main_events_per_hour": sum(
            r["main_events_per_hour"] * r["hours"] for r in empty) / max(hours, 1e-9),
        "gated_events_per_hour": sum(
            r["gated_events_per_hour"] * r["hours"] for r in empty) / max(hours, 1e-9),
    }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", default="132,152")
    parser.add_argument("--cache", type=Path, default=FEATURES)
    parser.add_argument("--long-cache", type=Path, default=LONG)
    parser.add_argument("--output", type=Path,
                        default=BASE / "results/reference/gate_event.json")
    parser.add_argument("--train-windows", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with np.load(args.cache, allow_pickle=True) as data:
        x_all = np.asarray(data["x"], dtype=np.float32)
        y = data["y"].astype(np.int8)
        groups = data["groups"].astype(str)
        files = data["files"].astype(str)

    rule = load_gate_rule(args.long_cache)
    positions, gate_groups = gate_positions(args.long_cache, files)
    folds = group_splits(y, groups, 5, args.seed)
    result = {"cache": str(args.cache.resolve()),
              "long_cache": str(args.long_cache.resolve()),
              "protocol": {"folds": 5, "train_windows": args.train_windows,
                           "C": 0.01, "enter_quantile": 0.999,
                           "exit_quantile": 0.99, "hysteresis": [8, 15],
                           "stride": 3, "gate_smooth_windows": 300},
              "feature_sets": {}}

    for name in [n.strip() for n in args.features.split(",") if n.strip()]:
        x = feature_matrix(x_all, name)
        rows = []
        for fold, (train, test) in enumerate(folds, 1):
            sampled = nested_sample(train, groups, min(args.train_windows, len(train)),
                                    args.seed)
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
            scale = max((float(np.median(person)) - float(np.median(empty))) / 4.0, 1e-6)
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
                gate_on = smooth > 0.5

                gated_values = values.copy()
                gated_values[gate_on] = 0.0
                gated_pred = pred.copy()
                gated_pred[gate_on] = 0

                main_res = replay_one(values, enter_thr, exit_thr, 8, 15, 3, 80)
                gate_res = replay_one(gated_values, enter_thr, exit_thr, 8, 15, 3, 80)
                hours = len(idx) / 50.0 / 3600.0
                rows.append({
                    "fold": fold, "group": group, "label": int(y[idx][0]),
                    "hours": hours, "windows": int(len(idx)),
                    "rule_flag": float(np.mean(flags)),
                    "gate_on": float(np.mean(gate_on)),
                    "main_events_per_hour": len(main_res["rises"]) / max(hours, 1e-9),
                    "gated_events_per_hour": len(gate_res["rises"]) / max(hours, 1e-9),
                    "main_positive": float(np.mean(main_res["state"])),
                    "gated_positive": float(np.mean(gate_res["state"])),
                    "main_window_acc": float(np.mean(pred == y[idx])),
                    "gated_window_acc": float(np.mean(gated_pred == y[idx])),
                    "windows_gated": int(gate_on.sum()),
                })
            print(f"[{name}] fold {fold} done", flush=True)

        agg = aggregate(rows)
        result["feature_sets"][name] = {
            "aggregate": {k: v for k, v in agg.items() if k != "overall"},
            "overall": agg["overall"],
            "metal": [r for r in rows if "金属" in r["group"]],
            "per_group": rows,
        }
        print(f"[{name}] overall={agg['overall']}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=1),
                           encoding="utf-8")
    print(f"saved {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
