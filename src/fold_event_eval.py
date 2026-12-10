#!/usr/bin/env python3
"""Honest event-level evaluation: one model per outer fold, replayed on the
held-out groups only.

Window metrics are optimistic on logs whose groups were in training; event
metrics on the outer test groups are not.  This script produces the latter:
for every fold it calibrates the 0-100 mapping on an inner split of the
training groups, fits on the fold training windows, then replays each test
group's windows in recording order with the deployment hysteresis.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(BASE))
from optimize_teacher_stage1 import group_splits  # noqa: E402
from src.event_replay import replay_one, value_of  # noqa: E402
from src.learning_curve import nested_sample  # noqa: E402
from src.train_final import (balanced_groups, choose_thresholds,  # noqa: E402
                               make_model)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path,
                        default=BASE / "results/features160_all.npz")
    parser.add_argument("--feature-count", type=int, default=120)
    parser.add_argument("--columns", default=None,
                        help="column spans into the cache, e.g. 0:120,128:160")
    parser.add_argument("--model", choices=("rbf", "linear", "logreg"), default="logreg")
    parser.add_argument("--C", type=float, default=0.01)
    parser.add_argument("--gamma", type=float, default=0.001)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--train-windows", type=int, default=50000)
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=80)
    parser.add_argument("--enter-quantile", type=float, default=None)
    parser.add_argument("--exit-quantile", type=float, default=None)
    parser.add_argument("--enter-count", type=int, default=3)
    parser.add_argument("--exit-count", type=int, default=5)
    parser.add_argument("--ewma", type=float, default=0.0,
                        help="EWMA alpha applied to each test-group score series")
    parser.add_argument("--output", type=Path,
                        default=BASE / "results/fold_event_eval.json")
    args = parser.parse_args()
    started = time.time()

    spans = None
    if args.columns:
        spans = [tuple(int(v) for v in part.split(":"))
                 for part in args.columns.split(",")]
    with np.load(args.cache, allow_pickle=True) as data:
        if spans:
            limit = data["x"].shape[1]
            for a, b in spans:
                if a < 0 or b > limit or a >= b:
                    raise ValueError(
                        f"columns {a}:{b} outside cache with {limit} columns")
            x_all = np.concatenate([data["x"][:, a:b] for a, b in spans],
                                   axis=1).astype(np.float32)
        else:
            x_all = data["x"][:, :args.feature_count].astype(np.float32)
        y_all = data["y"].astype(np.int8)
        groups_all = data["groups"].astype(str)
    outer = group_splits(y_all, groups_all, args.folds, 42)
    rows = []
    for fold, (train, test) in enumerate(outer, 1):
        sampled = nested_sample(train, groups_all, min(args.train_windows, len(train)))
        x, y, g = x_all[sampled], y_all[sampled], groups_all[sampled]
        calib_groups, fit_groups = balanced_groups(g, y, 0.2, 42 + fold)
        calib = np.isin(g, calib_groups)
        fit = np.isin(g, fit_groups)
        cal_model = make_model(args.model, args.C, args.gamma)
        cal_model.fit(x[fit], y[fit])
        cal_scores = np.asarray(cal_model.decision_function(x[calib]))
        empty = cal_scores[y[calib] == 0]
        person = cal_scores[y[calib] == 1]
        center = 0.5 * (float(np.median(empty)) + float(np.median(person)))
        scale = max((float(np.median(person)) - float(np.median(empty))) / 4.0, 1e-6)
        if args.enter_quantile is not None:
            enter_raw = float(np.quantile(empty, args.enter_quantile))
            exit_raw = float(np.quantile(empty, args.exit_quantile))
            if exit_raw >= enter_raw:
                exit_raw = float(np.quantile(empty, max(0.0, args.exit_quantile - 0.01)))
        else:
            enter_raw, exit_raw = choose_thresholds(empty, person)
        enter_thr = float(value_of(np.array([enter_raw]), center, scale)[0])
        exit_thr = float(value_of(np.array([exit_raw]), center, scale)[0])

        model = make_model(args.model, args.C, args.gamma)
        model.fit(x, y)
        test_groups = sorted(set(groups_all[test]))
        group_rows = []
        for name in test_groups:
            idx = np.flatnonzero(groups_all == name)
            scores = value_of(model.decision_function(x_all[idx]), center, scale)
            if args.ewma > 0:
                alpha = float(args.ewma)
                smooth = np.empty_like(scores)
                acc = 0.0
                for i, v in enumerate(scores):
                    acc = alpha * float(v) + (1.0 - alpha) * acc
                    smooth[i] = acc
                scores = smooth
            res = replay_one(scores, enter_thr, exit_thr,
                             args.enter_count, args.exit_count,
                             args.stride, args.warmup)
            hours = len(idx) / 50.0 / 3600.0
            group_rows.append({
                "group": name, "label": int(y_all[idx][0]),
                "windows": int(len(idx)), "hours": round(hours, 5),
                "state_rises": len(res["rises"]),
                "state_rises_per_hour": round(len(res["rises"]) / max(hours, 1e-9), 3),
                "positive_fraction": float(np.mean(res["state"])) if len(idx) else 0.0,
                "mean_value": float(np.mean(scores)),
            })
        rows.append({"fold": fold, "calibration": {
            "center": center, "scale": scale,
            "enter_threshold": enter_thr, "exit_threshold": exit_thr,
            "calib_groups": calib_groups,
            "empty_q95": float(np.quantile(empty, 0.95)),
            "empty_q99": float(np.quantile(empty, 0.99)),
            "person_q05": float(np.quantile(person, 0.05)),
        }, "groups": group_rows})
        empty_rows = [r for r in group_rows if r["label"] == 0]
        person_rows = [r for r in group_rows if r["label"] == 1]
        print(f"fold {fold}: empty events/h="
              f"{sum(r['state_rises'] for r in empty_rows)/max(sum(r['hours'] for r in empty_rows),1e-9):.2f}"
              f" person positive={np.mean([r['positive_fraction'] for r in person_rows]):.3f}",
              flush=True)

    all_groups = [r for fold in rows for r in fold["groups"]]
    empty = [r for r in all_groups if r["label"] == 0]
    person = [r for r in all_groups if r["label"] == 1]
    summary = {
        "cache": str(args.cache.resolve()), "model": args.model,
        "C": args.C, "gamma": args.gamma, "feature_count": args.feature_count,
        "train_windows_per_fold": args.train_windows,
        "stride": args.stride, "warmup": args.warmup,
        "enter_quantile": args.enter_quantile, "exit_quantile": args.exit_quantile,
        "enter_count": args.enter_count, "exit_count": args.exit_count,
        "empty_groups": len(empty), "empty_hours": round(sum(r["hours"] for r in empty), 4),
        "empty_events": int(sum(r["state_rises"] for r in empty)),
        "empty_events_per_hour": round(
            sum(r["state_rises"] for r in empty) / max(sum(r["hours"] for r in empty), 1e-9), 3),
        "empty_mean_positive_fraction": float(np.mean([r["positive_fraction"] for r in empty])),
        "person_groups": len(person), "person_hours": round(sum(r["hours"] for r in person), 4),
        "person_mean_positive_fraction": float(np.mean([r["positive_fraction"] for r in person])),
        "person_groups_detected": int(sum(1 for r in person if r["positive_fraction"] > 0.5)),
        "worst_person_group": min(person, key=lambda r: r["positive_fraction"])["group"],
        "worst_empty_group": max(empty, key=lambda r: r["state_rises_per_hour"])["group"],
    }
    result = {"summary": summary, "folds": rows, "elapsed_seconds": round(time.time() - started, 2)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
