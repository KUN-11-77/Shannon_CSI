#!/usr/bin/env python3
"""Stage 1: tune an RBF SVM on the teacher's 41-dimensional features.

The outer test groups never participate in parameter selection. Windows from
the same recording condition (including both boards) stay in one fold.
Sampling is for the search only; report the cache and sampling scope clearly.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

BASE = Path(__file__).resolve().parent
DEFAULT_CACHE = BASE / "results/baseline/teacher_baseline/teacher41_rebuilt.npz"
DEFAULT_OUTPUT = BASE / "results/baseline/optimization_stage1/results.json"


def select_windows(files: np.ndarray, limit: int) -> np.ndarray:
    """Take evenly spaced windows per file, preserving every recording."""
    if limit <= 0:
        return np.arange(len(files))
    selected = []
    for name in np.unique(files):
        indices = np.flatnonzero(files == name)
        positions = np.linspace(0, len(indices) - 1,
                                min(limit, len(indices)), dtype=np.int64)
        selected.append(indices[positions])
    return np.sort(np.concatenate(selected))


def group_labels(y: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    names, inverse = np.unique(groups, return_inverse=True)
    labels = np.empty(len(names), dtype=np.int8)
    for i in range(len(names)):
        values = np.unique(y[inverse == i])
        if len(values) != 1:
            raise ValueError(f"group contains both labels: {names[i]}")
        labels[i] = values[0]
    return names, labels


def group_splits(y: np.ndarray, groups: np.ndarray, folds: int,
                 seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    names, labels = group_labels(y, groups)
    counts = np.bincount(labels.astype(int), minlength=2)
    if min(counts) < folds:
        raise ValueError(f"need at least {folds} groups in each class; got {counts.tolist()}")
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    return [
        (np.flatnonzero(np.isin(groups, names[train])),
         np.flatnonzero(np.isin(groups, names[test])))
        for train, test in splitter.split(names, labels)
    ]


def make_model(scaled: bool, c: float, gamma: float | str):
    svm = SVC(kernel="rbf", C=c, gamma=gamma, cache_size=500)
    return make_pipeline(StandardScaler(), svm) if scaled else svm


def metrics(y: np.ndarray, pred: np.ndarray, groups: np.ndarray) -> dict:
    names, labels = group_labels(y, groups)
    group_rows = []
    for name, label in zip(names, labels):
        mask = groups == name
        recall = float(np.mean(pred[mask] == label))
        group_rows.append({"group": str(name), "label": int(label),
                           "windows": int(mask.sum()), "correct_fraction": recall,
                           "majority_correct": bool(recall >= 0.5)})
    macro = float(np.mean([
        np.mean([row["correct_fraction"] for row in group_rows
                 if row["label"] == label]) for label in (0, 1)
    ]))
    return {
        "window_accuracy": float(accuracy_score(y, pred)),
        "window_balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "group_macro_balanced_accuracy": macro,
        "group_majority_accuracy": float(np.mean(
            [row["majority_correct"] for row in group_rows])),
        "per_group": group_rows,
    }


def evaluate(x: np.ndarray, y: np.ndarray, groups: np.ndarray,
             train: np.ndarray, test: np.ndarray,
             scaled: bool, c: float, gamma: float | str) -> dict:
    model = make_model(scaled, c, gamma)
    model.fit(x[train], y[train])
    pred = model.predict(x[test])
    return metrics(y[test], pred, groups[test])


def candidates(quick: bool, grid_name: str) -> list[tuple[float, float | str]]:
    cs = (1.0, 10.0) if quick else (0.1, 1.0, 10.0, 100.0)
    gammas = (0.01, "scale") if quick else (0.001, 0.01, 0.1, "scale")
    if not quick and grid_name == "expanded":
        cs = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
        gammas = (0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, "scale")
    return [(c, gamma) for c in cs for gamma in gammas]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--windows-per-file", type=int, default=160,
                        help="0 uses every window; search samples only")
    parser.add_argument("--feature-count", type=int, choices=(41, 120, 128),
                        default=None, help="use the first 41 or all 120 columns")
    parser.add_argument("--grid", choices=("original", "expanded"),
                        default="original", help="expanded checks gamma below 0.001")
    parser.add_argument("--quick", action="store_true",
                        help="3 outer / 2 inner folds and a four-point grid")
    args = parser.parse_args()
    started = time.time()
    with np.load(args.cache, allow_pickle=True) as data:
        chosen = select_windows(data["files"], args.windows_per_file)
        x = data["x"][chosen].astype(np.float32)
        if args.feature_count is not None:
            if x.shape[1] < args.feature_count:
                raise ValueError("cache has fewer columns than --feature-count")
            x = x[:, :args.feature_count]
        y = data["y"][chosen].astype(np.int8)
        groups = data["groups"][chosen].astype(str)
        source_windows = len(data["y"])
        source_files = len(np.unique(data["files"]))
    if x.ndim != 2 or x.shape[1] not in (41, 120, 128):
        raise ValueError(f"expected 41, 120 or 128 features, got {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("feature cache contains NaN or infinity")

    outer_folds, inner_folds = (3, 2) if args.quick else (5, 3)
    outer = group_splits(y, groups, outer_folds, 42)
    grid = candidates(args.quick, args.grid)
    print(f"cache: {args.cache} ({source_windows} windows / {source_files} files)", flush=True)
    print(f"search sample: {len(y)} windows / {len(np.unique(groups))} groups; "
          f"{len(grid)} candidates, {outer_folds}x{inner_folds} grouped CV", flush=True)
    rows = []
    for fold, (train, test) in enumerate(outer, 1):
        baseline = evaluate(x, y, groups, train, test, False, 32.0, 2.0)
        inner = group_splits(y[train], groups[train], inner_folds, 100 + fold)
        trials = []
        for c, gamma in grid:
            scores = []
            for inner_train, inner_test in inner:
                result = evaluate(x[train], y[train], groups[train],
                                  inner_train, inner_test, True, c, gamma)
                scores.append(result["group_macro_balanced_accuracy"])
            trials.append({"C": c, "gamma": gamma,
                           "inner_group_macro_ba": float(np.mean(scores)),
                           "inner_fold_scores": scores})
        best = max(trials, key=lambda item: item["inner_group_macro_ba"])
        tuned = evaluate(x, y, groups, train, test, True,
                         best["C"], best["gamma"])
        rows.append({"fold": fold, "train_groups": len(np.unique(groups[train])),
                     "test_groups": len(np.unique(groups[test])),
                     "baseline": baseline, "best": best, "tuned": tuned,
                     "trials": trials})
        print(f"fold {fold}: baseline group BA={baseline['group_macro_balanced_accuracy']:.4f}; "
              f"tuned={tuned['group_macro_balanced_accuracy']:.4f}; "
              f"C={best['C']} gamma={best['gamma']}", flush=True)

    summary = {}
    for key in ("baseline", "tuned"):
        summary[key] = {
            name: float(np.mean([row[key][name] for row in rows]))
            for name in ("window_accuracy", "window_balanced_accuracy",
                         "group_macro_balanced_accuracy", "group_majority_accuracy")
        }
    # This selection uses all sampled groups only for the later final fit.
    # It is never substituted for the nested outer-fold evaluation above.
    final_splits = group_splits(y, groups, inner_folds, 2026)
    final_trials = []
    for c, gamma in grid:
        scores = [evaluate(x, y, groups, train, test, True, c, gamma)
                  ["group_macro_balanced_accuracy"]
                  for train, test in final_splits]
        final_trials.append({"C": c, "gamma": gamma,
                             "group_macro_ba": float(np.mean(scores))})
    final_choice = max(final_trials, key=lambda item: item["group_macro_ba"])
    result = {
        "protocol": "nested stratified group CV; each condition/board pair stays together",
        "cache": str(args.cache.resolve()),
        "source_windows": source_windows,
        "source_files": source_files,
        "sample_windows": len(y),
        "sample_groups": len(np.unique(groups)),
        "windows_per_file": args.windows_per_file,
        "grid": args.grid,
        "outer_folds": outer_folds,
        "inner_folds": inner_folds,
        "feature_count": int(x.shape[1]),
        "baseline_model": "unscaled RBF SVM C=32 gamma=2 (sklearn LIBSVM)",
        "tuned_model": "StandardScaler + RBF SVM; group-macro BA selects C/gamma",
        "summary": summary,
        "final_choice_for_later_fit": final_choice,
        "final_selection_trials": final_trials,
        "folds": rows,
        "elapsed_seconds": round(time.time() - started, 2),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    print(json.dumps({"summary": summary, "final_choice": final_choice,
                      "seconds": result["elapsed_seconds"],
                      "output": str(args.output)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
