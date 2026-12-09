#!/usr/bin/env python3
"""Fair nested group-CV comparison of candidate models on one feature cache.

Every candidate uses the same pre-computed outer folds (seed 42) and the same
inner folds.  Hyper-parameters are chosen only on inner validation groups; the
outer test groups are predicted once.

Models:
  rbf        StandardScaler + SVC(RBF), small C/gamma grid
  linear     StandardScaler + LinearSVC, C grid
  logreg     StandardScaler + LogisticRegression, C grid
  extratrees ExtraTreesClassifier (fixed, screening budget)
  histgb     HistGradientBoostingClassifier (fixed, screening budget)

Outputs per-fold and per-group metrics, model size and timings.
"""
from __future__ import annotations

import argparse
import io
import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

BASE = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(BASE))
from optimize_teacher_stage1 import group_splits, metrics, select_windows  # noqa: E402
warnings.filterwarnings('ignore', category=RuntimeWarning)


def scene_of(group: str) -> str:
    return str(group).split("/")[0]


def model_specs(feature_count: int) -> dict:
    rbf_grid = [(c, g) for c in (0.3, 1.0, 3.0, 10.0, 30.0)
                for g in (1e-4, 3e-4, 1e-3, 3e-3)]
    return {
        "rbf": [
            ("rbf", c, g, lambda c=c, g=g: make_pipeline(
                StandardScaler(),
                SVC(C=c, gamma=g, kernel="rbf", class_weight="balanced",
                    cache_size=500, random_state=42)))
            for c, g in rbf_grid
        ],
        "linear": [
            ("linear", c, None, lambda c=c: make_pipeline(
                StandardScaler(),
                LinearSVC(C=c, class_weight="balanced", dual="auto",
                          max_iter=20000, random_state=42)))
            for c in (0.01, 0.1, 1.0, 10.0)
        ],
        "logreg": [
            ("logreg", c, None, lambda c=c: make_pipeline(
                StandardScaler(),
                LogisticRegression(C=c, class_weight="balanced",
                                   max_iter=5000, random_state=42)))
            for c in (0.01, 0.1, 1.0, 10.0)
        ],
        "extratrees": [
            ("extratrees", None, None, lambda: ExtraTreesClassifier(
                n_estimators=300, min_samples_leaf=5, max_features="sqrt",
                class_weight="balanced", n_jobs=-1, random_state=42))
        ],
        "histgb": [
            ("histgb", None, None, lambda: HistGradientBoostingClassifier(
                max_iter=200, max_leaf_nodes=15, learning_rate=0.05,
                l2_regularization=1.0, random_state=42))
        ],
    }


def fit_predict(model, x_train, y_train, x_test):
    started = time.perf_counter()
    model.fit(x_train, y_train)
    train_seconds = time.perf_counter() - started
    started = time.perf_counter()
    pred = model.predict(x_test)
    predict_seconds = time.perf_counter() - started
    return np.asarray(pred, dtype=int), train_seconds, predict_seconds


def summarize(y, pred, groups) -> dict:
    base = metrics(y, pred, groups)
    rows = base["per_group"]
    per_scene = {}
    for scene in sorted({scene_of(r["group"]) for r in rows}):
        part = [r for r in rows if scene_of(r["group"]) == scene]
        pos = [r["correct_fraction"] for r in part if r["label"] == 1]
        neg = [r["correct_fraction"] for r in part if r["label"] == 0]
        per_scene[scene] = {
            "groups": len(part),
            "positive_recall": float(np.mean(pos)) if pos else None,
            "empty_recall": float(np.mean(neg)) if neg else None,
            "empty_false_alarm_rate": float(1 - np.mean(neg)) if neg else None,
        }
    worst = min(rows, key=lambda r: r["correct_fraction"])
    return {
        "window_accuracy": base["window_accuracy"],
        "window_balanced_accuracy": base["window_balanced_accuracy"],
        "group_macro_balanced_accuracy": base["group_macro_balanced_accuracy"],
        "group_majority_accuracy": base["group_majority_accuracy"],
        "per_scene": per_scene,
        "worst_group": {"group": worst["group"], "label": worst["label"],
                        "windows": worst["windows"],
                        "correct_fraction": worst["correct_fraction"]},
        "per_group": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--feature-count", type=int, default=120)
    parser.add_argument("--windows-per-file", type=int, default=160)
    parser.add_argument("--models", default="rbf,linear,logreg,extratrees,histgb")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fold-index", type=Path,
                        default=BASE / "results/folds_seed42.json")
    args = parser.parse_args()

    with np.load(args.cache, allow_pickle=True) as data:
        chosen = select_windows(data["files"], args.windows_per_file)
        x = data["x"][chosen, :args.feature_count].astype(np.float32)
        y = data["y"][chosen].astype(np.int8)
        groups = data["groups"][chosen].astype(str)
        files = data["files"][chosen].astype(str)
    if not np.isfinite(x).all():
        raise ValueError("non-finite features")
    outer = group_splits(y, groups, args.folds, 42)
    fold_index = []
    for fold, (train, test) in enumerate(outer, 1):
        train_groups = sorted(set(groups[train]))
        test_groups = sorted(set(groups[test]))
        assert set(train_groups).isdisjoint(test_groups), "group leakage"
        assert len(set(y[test])) == 2, f"fold {fold} single-class test"
        fold_index.append({"fold": fold, "train_groups": train_groups,
                           "test_groups": test_groups,
                           "train_windows": int(len(train)),
                           "test_windows": int(len(test))})
    args.fold_index.parent.mkdir(parents=True, exist_ok=True)
    args.fold_index.write_text(json.dumps(fold_index, ensure_ascii=False, indent=2),
                               encoding="utf-8")

    specs = model_specs(args.feature_count)
    rows = []
    started_all = time.time()
    for fold, (train, test) in enumerate(outer, 1):
        inner = group_splits(y[train], groups[train], args.inner_folds, 100 + fold)
        fold_row = {"fold": fold, "models": {}}
        for name in [m.strip() for m in args.models.split(",") if m.strip()]:
            best = None
            for spec_name, c, gamma, factory in specs[name]:
                inner_scores = []
                for inner_train, inner_test in inner:
                    model = factory()
                    pred, _, _ = fit_predict(model, x[train][inner_train],
                                             y[train][inner_train],
                                             x[train][inner_test])
                    inner_scores.append(metrics(y[train][inner_test], pred,
                                                 groups[train][inner_test])
                                        ["group_macro_balanced_accuracy"])
                score = float(np.mean(inner_scores))
                if best is None or score > best[0]:
                    best = (score, c, gamma, factory)
            score, c, gamma, factory = best
            model = factory()
            pred, train_s, predict_s = fit_predict(model, x[train], y[train], x[test])
            stream = io.BytesIO()
            joblib.dump(model, stream)
            row = summarize(y[test], pred, groups[test])
            row.update({
                "inner_group_macro_ba": score, "C": c, "gamma": gamma,
                "train_seconds": round(train_s, 3),
                "predict_ms_per_window": round(
                    1000 * predict_s / max(1, len(test)), 5),
                "model_bytes": stream.tell(),
            })
            fold_row["models"][name] = row
            print(f"fold {fold} {name}: inner={score:.4f} outer_group="
                  f"{row['group_macro_balanced_accuracy']:.4f} "
                  f"(C={c} gamma={gamma})", flush=True)
        rows.append(fold_row)
    def mean_or_none(values):
        vals = [float(v) for v in values if v is not None and np.isfinite(v)]
        return float(np.mean(vals)) if vals else None

    summary = {}
    for name in [m.strip() for m in args.models.split(",") if m.strip()]:
        summary[name] = {
            key: float(np.mean([r["models"][name][key] for r in rows]))
            for key in ("group_macro_balanced_accuracy",
                        "window_balanced_accuracy", "window_accuracy",
                        "group_majority_accuracy", "train_seconds",
                        "predict_ms_per_window", "model_bytes")
        }
        summary[name]["per_scene"] = {
            scene: {
                "positive_recall": mean_or_none([
                    r["models"][name]["per_scene"].get(scene, {}).get("positive_recall")
                    for r in rows]),
                "empty_false_alarm_rate": mean_or_none([
                    r["models"][name]["per_scene"].get(scene, {}).get("empty_false_alarm_rate")
                    for r in rows]),
            }
            for scene in sorted({s for r in rows for s in r["models"][name]["per_scene"]})
        }
    result = {
        "cache": str(args.cache.resolve()),
        "feature_count": args.feature_count,
        "windows_per_file": args.windows_per_file,
        "sample_windows": int(len(y)),
        "groups": int(len(np.unique(groups))),
        "outer_folds": args.folds, "inner_folds": args.inner_folds,
        "fold_index": fold_index,
        "summary": summary, "folds": rows,
        "elapsed_seconds": round(time.time() - started_all, 2),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
