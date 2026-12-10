#!/usr/bin/env python3
"""Reproduce the full-data numbers used in the report.

Protocols
---------
P1  group five-fold on all 2,269,887 windows, logistic regression C=0.01
P2  random 8:2 on all windows, same model and C
P3  event replay with the periodic gate, five group folds, 50k training
    windows per fold (run separately by ``src/eval_gate_132.py``)

Feature layouts in the 160-column cache
---------------------------------------
41   0:41                    course variance features
120  0:120                   amplitude statistics
124  0:120 + 148:152         amplitude + 80-frame spectral
128  0:120 + 148:156         amplitude + 80/160-frame spectral
132  0:120 + 148:160         amplitude + full multi-scale spectral
152  0:120 + 128:160         amplitude + all 32 new features

The script writes one JSON with per-fold and per-group metrics.  It is
deliberately self-contained: the only inputs are the feature cache and the
same fold definition used everywhere else in the project.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=RuntimeWarning)

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "src"))
from optimize_teacher_stage1 import group_splits, metrics  # noqa: E402


LAYOUTS = {
    "41": [(0, 41)],
    "120": [(0, 120)],
    "124": [(0, 120), (148, 152)],
    "128": [(0, 120), (148, 156)],
    "132": [(0, 120), (148, 160)],
    "152": [(0, 120), (128, 160)],
}


def select(x: np.ndarray, spans: list[tuple[int, int]]) -> np.ndarray:
    if len(spans) == 1:
        return x[:, spans[0][0]:spans[0][1]]
    return np.concatenate([x[:, a:b] for a, b in spans], axis=1)


def fit_model(x: np.ndarray, y: np.ndarray):
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.01, class_weight="balanced",
                           max_iter=5000, random_state=42),
    )
    model.fit(x, y)
    return model


def model_bytes(model) -> int:
    stream = io.BytesIO()
    joblib.dump(model, stream)
    return int(stream.tell())


def evaluate(y, pred, groups) -> dict:
    base = metrics(y, pred, groups)
    return {
        "window_accuracy": base["window_accuracy"],
        "window_balanced_accuracy": base["window_balanced_accuracy"],
        "group_macro_balanced_accuracy": base["group_macro_balanced_accuracy"],
        "group_majority_accuracy": base["group_majority_accuracy"],
        "per_group": base["per_group"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path,
                        default=BASE / "results/features160_all.npz")
    parser.add_argument("--output", type=Path,
                        default=BASE / "results/report/full_protocol.json")
    parser.add_argument("--features", default="41,120,132,152")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--skip-random", action="store_true")
    parser.add_argument("--skip-group", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    names = [n.strip() for n in args.features.split(",") if n.strip()]
    unknown = [n for n in names if n not in LAYOUTS]
    if unknown:
        raise SystemExit(f"unknown feature set(s): {unknown}")

    started = time.time()
    with np.load(args.cache, allow_pickle=True) as data:
        x_all = np.asarray(data["x"], dtype=np.float32)
        y = data["y"].astype(np.int8)
        groups = data["groups"].astype(str)

    folds = group_splits(y, groups, args.folds, args.seed)
    result = {
        "cache": str(args.cache.resolve()),
        "windows": int(len(y)),
        "groups": int(len(np.unique(groups))),
        "protocol": {
            "group_folds": args.folds,
            "seed": args.seed,
            "model": "StandardScaler + LogisticRegression",
            "C": 0.01,
            "class_weight": "balanced",
        },
        "random_8_2": {},
        "group_five_fold": {},
    }

    train_idx, test_idx = train_test_split(
        np.arange(len(y)), test_size=0.2, random_state=args.seed, shuffle=True)

    for name in names:
        x = select(x_all, LAYOUTS[name])
        print(f"[{name}] {x.shape[1]} features", flush=True)

        if not args.skip_random:
            t0 = time.time()
            model = fit_model(x[train_idx], y[train_idx])
            pred = model.predict(x[test_idx])
            row = evaluate(y[test_idx], pred, groups[test_idx])
            row["train_windows"] = int(len(train_idx))
            row["test_windows"] = int(len(test_idx))
            row["model_bytes"] = model_bytes(model)
            row["seconds"] = round(time.time() - t0, 1)
            result["random_8_2"][name] = row
            print(f"[{name}] random 8:2 acc={row['window_accuracy']:.4f} "
                  f"ba={row['window_balanced_accuracy']:.4f} "
                  f"({row['seconds']}s)", flush=True)
            del model, pred

        if args.skip_group:
            del x
            continue

        t0 = time.time()
        fold_rows = []
        for fold, (train, test) in enumerate(folds, 1):
            model = fit_model(x[train], y[train])
            pred = model.predict(x[test])
            row = evaluate(y[test], pred, groups[test])
            row.update({
                "fold": fold,
                "train_windows": int(len(train)),
                "test_windows": int(len(test)),
                "model_bytes": model_bytes(model),
            })
            fold_rows.append(row)
            print(f"[{name}] fold {fold}: group_ba="
                  f"{row['group_macro_balanced_accuracy']:.4f} "
                  f"window_acc={row['window_accuracy']:.4f}", flush=True)
            del model, pred
        result["group_five_fold"][name] = {
            "mean_group_macro_balanced_accuracy": float(np.mean([
                r["group_macro_balanced_accuracy"] for r in fold_rows])),
            "mean_window_accuracy": float(np.mean([
                r["window_accuracy"] for r in fold_rows])),
            "mean_window_balanced_accuracy": float(np.mean([
                r["window_balanced_accuracy"] for r in fold_rows])),
            "model_bytes": fold_rows[0]["model_bytes"],
            "seconds": round(time.time() - t0, 1),
            "folds": fold_rows,
        }
        print(f"[{name}] group 5-fold BA="
              f"{result['group_five_fold'][name]['mean_group_macro_balanced_accuracy']:.4f}",
              flush=True)
        del x

    result["elapsed_seconds"] = round(time.time() - started, 1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=1),
                           encoding="utf-8")
    print(f"saved {args.output} ({result['elapsed_seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
