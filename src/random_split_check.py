#!/usr/bin/env python3
"""Course-protocol check: stratified random 8:2 split on the 120-D features.

This is the protocol used by the course report ("90%+").  It is reported only
as a protocol comparison; the grouped five-fold numbers remain the
generalisation estimate.  The split is fixed (seed 42) and stratified so the
positive/negative ratio matches the full sample.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

BASE = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(BASE))
from src.train_final import make_model  # noqa: E402
from optimize_teacher_stage1 import select_windows  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path,
                        default=BASE / "results_legacy/teacher_extended/features120_4000.npz")
    parser.add_argument("--feature-count", type=int, default=120)
    parser.add_argument("--windows-per-file", type=int, default=160,
                        help="0 uses every window in the cache")
    parser.add_argument("--model", choices=("rbf", "linear", "logreg"), default="logreg")
    parser.add_argument("--C", type=float, default=0.01)
    parser.add_argument("--gamma", type=float, default=0.001)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    with np.load(args.cache, allow_pickle=True) as data:
        idx = (select_windows(data["files"], args.windows_per_file)
               if args.windows_per_file else np.arange(len(data["y"])))
        x = data["x"][idx, :args.feature_count].astype(np.float32)
        y = data["y"][idx].astype(int)
        groups = data["groups"][idx].astype(str)
    train, test = train_test_split(np.arange(len(y)), test_size=0.2,
                                   random_state=42, stratify=y)
    model = make_model(args.model, args.C, args.gamma).fit(x[train], y[train])
    pred = model.predict(x[test])
    cm = confusion_matrix(y[test], pred).tolist()
    result = {
        "protocol": "stratified random 8:2 (course protocol), seed 42",
        "cache": str(args.cache.resolve()),
        "feature_count": args.feature_count,
        "windows_per_file": args.windows_per_file,
        "model": args.model, "C": args.C, "gamma": args.gamma,
        "windows_total": int(len(y)),
        "groups_total": int(len(np.unique(groups))),
        "train_windows": int(len(train)), "test_windows": int(len(test)),
        "test_positive": int(y[test].sum()),
        "accuracy": float(accuracy_score(y[test], pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y[test], pred)),
        "confusion_matrix": cm,
        "caveat": "random split leaks adjacent windows from the same recording; "
                  "use the grouped five-fold result for generalisation claims",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
