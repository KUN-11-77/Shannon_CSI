#!/usr/bin/env python3
"""Training-window learning curve on the full-frame cache.

For every outer fold (fixed group split, seed 42) the model is fitted on
nested, group-stratified prefixes of the outer training windows.  The outer
test groups are used only for evaluation.  Larger prefixes contain smaller
ones within each group.

RBF prediction on hundreds of thousands of test windows is expensive, so the
test set can be capped (evenly per group); the cap is reported.
"""
from __future__ import annotations

import argparse
import io
import json
import time
from pathlib import Path

import joblib
import numpy as np

BASE = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(BASE))
from optimize_teacher_stage1 import group_splits, metrics  # noqa: E402
from src.train_final import make_model  # noqa: E402


def nested_sample(train_idx: np.ndarray, groups: np.ndarray, n: int,
                  seed: int = 42) -> np.ndarray:
    """Group-stratified prefix of a fixed per-group permutation.

    The permutation is seeded once, so a larger budget keeps every window
    already used by a smaller budget (true nesting), as required for a
    learning curve.
    """
    rng = np.random.default_rng(seed)
    total = len(train_idx)
    chosen = []
    for name in np.unique(groups[train_idx]):
        idx = train_idx[groups[train_idx] == name]
        order = idx[rng.permutation(len(idx))]
        take = max(1, int(round(n * len(idx) / total)))
        chosen.append(order[:min(take, len(order))])
    return np.sort(np.concatenate(chosen))


def cap_test(test_idx: np.ndarray, groups: np.ndarray, cap: int,
             seed: int = 42) -> np.ndarray:
    if cap <= 0 or len(test_idx) <= cap:
        return test_idx
    rng = np.random.default_rng(seed)
    parts = []
    names = np.unique(groups[test_idx])
    per = max(1, cap // len(names))
    for name in names:
        idx = test_idx[groups[test_idx] == name]
        take = min(per, len(idx))
        parts.append(rng.choice(idx, size=take, replace=False))
    return np.sort(np.concatenate(parts))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path,
                        default=BASE / "results/features128_all.npz")
    parser.add_argument("--feature-count", type=int, default=120)
    parser.add_argument("--model", choices=("rbf", "linear", "logreg"), default="logreg")
    parser.add_argument("--C", type=float, default=0.01)
    parser.add_argument("--gamma", type=float, default=0.001)
    parser.add_argument("--sizes", default="2000,5000,10000,20000,50000,100000")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--test-cap", type=int, default=20000)
    parser.add_argument("--output", type=Path,
                        default=BASE / "results/learning_curve.json")
    args = parser.parse_args()
    sizes = [int(s) for s in args.sizes.split(",") if s.strip()]
    started = time.time()

    with np.load(args.cache, allow_pickle=True) as data:
        x_all = data["x"][:, :args.feature_count].astype(np.float32)
        y_all = data["y"].astype(np.int8)
        groups_all = data["groups"].astype(str)
    outer = group_splits(y_all, groups_all, args.folds, 42)
    rows = []
    for fold, (train, test) in enumerate(outer, 1):
        test_small = cap_test(test, groups_all, args.test_cap)
        for n in sizes:
            idx = nested_sample(train, groups_all, min(n, len(train)))
            model = make_model(args.model, args.C, args.gamma)
            t0 = time.perf_counter()
            model.fit(x_all[idx], y_all[idx])
            train_s = time.perf_counter() - t0
            t0 = time.perf_counter()
            pred = model.predict(x_all[test_small])
            predict_s = time.perf_counter() - t0
            m = metrics(y_all[test_small], pred, groups_all[test_small])
            stream = io.BytesIO()
            joblib.dump(model, stream)
            row = {
                "fold": fold, "requested_size": int(n),
                "train_windows": int(len(idx)),
                "test_windows": int(len(test_small)),
                "group_macro_balanced_accuracy": m["group_macro_balanced_accuracy"],
                "window_balanced_accuracy": m["window_balanced_accuracy"],
                "window_accuracy": m["window_accuracy"],
                "train_seconds": round(train_s, 3),
                "predict_ms_per_window": round(1000 * predict_s / max(1, len(test_small)), 5),
                "model_bytes": stream.tell(),
                "groups_covered": int(len(np.unique(groups_all[idx]))),
            }
            rows.append(row)
            print(f"fold {fold} n={len(idx):6d}: group_BA="
                  f"{m['group_macro_balanced_accuracy']:.4f} "
                  f"train={train_s:6.1f}s model={row['model_bytes']/1024:.0f}KB",
                  flush=True)
    summary = {}
    for n in sizes:
        part = [r for r in rows if r["requested_size"] == n]
        summary[str(n)] = {
            key: float(np.mean([r[key] for r in part]))
            for key in ("group_macro_balanced_accuracy", "window_balanced_accuracy",
                        "window_accuracy", "train_seconds",
                        "predict_ms_per_window", "model_bytes")
        }
        summary[str(n)]["groups_covered"] = int(np.mean([r["groups_covered"] for r in part])) if part else 0
        summary[str(n)]["train_windows_mean"] = float(np.mean([r["train_windows"] for r in part])) if part else 0
    result = {
        "cache": str(args.cache.resolve()), "model": args.model,
        "C": args.C, "gamma": args.gamma, "feature_count": args.feature_count,
        "test_cap": args.test_cap, "sizes": sizes,
        "summary": summary, "folds": rows,
        "elapsed_seconds": round(time.time() - started, 2),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
