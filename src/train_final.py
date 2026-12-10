#!/usr/bin/env python3
"""Train and calibrate the final deployment model.

Protocol
--------
1. Hold out 20% of *training groups* (stratified by label) only to calibrate the
   0-100 mapping and the enter/exit thresholds.
2. Fit the same model on the remaining groups to obtain validation scores.
3. Refit on all sampled training windows and save a self-contained joblib
   bundle used by ``src/live_presence.py``.

The calibration groups never overlap the outer test groups used for reporting;
for the final deployment model all groups are used for fitting after the
calibration step.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

BASE = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(BASE))
from optimize_teacher_stage1 import group_labels  # noqa: E402


def balanced_groups(groups: np.ndarray, y: np.ndarray, fraction: float,
                    seed: int = 42) -> tuple[list[str], list[str]]:
    names, labels = group_labels(y, groups)
    rng = np.random.default_rng(seed)
    calib, fit = [], []
    for label in (0, 1):
        idx = np.flatnonzero(labels == label)
        rng.shuffle(idx)
        k = max(1, int(round(len(idx) * fraction)))
        calib.extend(names[idx[:k]].tolist())
        fit.extend(names[idx[k:]].tolist())
    return sorted(calib), sorted(fit)


def sample_windows(files: np.ndarray, total: int, seed: int = 42) -> np.ndarray:
    """Even coverage across every file, deterministic."""
    if total <= 0 or total >= len(files):
        return np.arange(len(files))
    rng = np.random.default_rng(seed)
    unique = np.unique(files)
    per_file = max(1, total // len(unique))
    chosen = []
    for name in unique:
        idx = np.flatnonzero(files == name)
        take = min(per_file, len(idx))
        # evenly spaced so short logs are not over-represented at the ends
        pos = np.linspace(0, len(idx) - 1, take, dtype=np.int64)
        chosen.append(idx[pos])
    out = np.sort(np.concatenate(chosen))
    if len(out) > total:
        out = np.sort(rng.choice(out, size=total, replace=False))
    return out


def make_model(kind: str, c: float, gamma: float | str):
    if kind == "rbf":
        return make_pipeline(StandardScaler(),
                             SVC(C=c, gamma=gamma, kernel="rbf",
                                 class_weight="balanced", cache_size=1000,
                                 random_state=42))
    if kind == "linear":
        from sklearn.svm import LinearSVC
        return make_pipeline(StandardScaler(),
                             LinearSVC(C=c, class_weight="balanced",
                                       dual="auto", max_iter=20000,
                                       random_state=42))
    if kind == "logreg":
        return make_pipeline(StandardScaler(),
                             LogisticRegression(C=c, class_weight="balanced",
                                                max_iter=5000, random_state=42))
    raise ValueError(kind)


def parse_columns(spec: str | None) -> list[tuple[int, int]] | None:
    if not spec:
        return None
    spans = []
    for part in spec.split(","):
        a, b = part.split(":")
        spans.append((int(a), int(b)))
    return spans


def select_columns(x: np.ndarray, spans: list[tuple[int, int]] | None) -> np.ndarray:
    if spans is None:
        return x
    for a, b in spans:
        if a < 0 or b > x.shape[1] or a >= b:
            raise ValueError(f"column span {a}:{b} outside cache with {x.shape[1]} columns")
    return np.concatenate([x[:, a:b] for a, b in spans], axis=1)


def value_of(score: np.ndarray, center: float, scale: float) -> np.ndarray:
    z = np.clip((score - center) / max(scale, 1e-9), -40, 40)
    return 100.0 / (1.0 + np.exp(-z))


def choose_thresholds(empty_scores: np.ndarray, person_scores: np.ndarray) -> tuple[float, float]:
    """Pick raw-score thresholds: high for enter, lower for exit."""
    if len(empty_scores) == 0 or len(person_scores) == 0:
        return 0.0, 0.0
    q99 = float(np.quantile(empty_scores, 0.99))
    q95 = float(np.quantile(empty_scores, 0.95))
    p05 = float(np.quantile(person_scores, 0.05))
    if p05 > q99:
        return q99, q95
    # overlap: sweep a single threshold for best balanced accuracy
    candidates = np.unique(np.quantile(np.r_[empty_scores, person_scores],
                                       np.linspace(0.01, 0.99, 99)))
    best = (0.0, -1.0)
    for t in candidates:
        tpr = float(np.mean(person_scores >= t))
        tnr = float(np.mean(empty_scores < t))
        ba = 0.5 * (tpr + tnr)
        if ba > best[1]:
            best = (float(t), ba)
    t = best[0]
    return t, t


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
    parser.add_argument("--train-windows", type=int, default=50000)
    parser.add_argument("--calib-fraction", type=float, default=0.2)
    parser.add_argument("--output", type=Path,
                        default=BASE / "results/final/model.joblib")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    started = time.time()

    spans = parse_columns(args.columns)
    with np.load(args.cache, allow_pickle=True) as data:
        x_all = np.asarray(data["x"], dtype=np.float32)
        y_all = data["y"].astype(np.int8)
        groups_all = data["groups"].astype(str)
        files_all = data["files"].astype(str)
    idx = sample_windows(files_all, args.train_windows, args.seed)
    x = select_columns(x_all[idx], spans)
    if spans is None:
        x = x[:, :args.feature_count]
    y, groups = y_all[idx], groups_all[idx]

    calib_groups, fit_groups = balanced_groups(groups, y, args.calib_fraction, args.seed)
    calib_mask = np.isin(groups, calib_groups)
    fit_mask = np.isin(groups, fit_groups)
    print(f"windows={len(y)} calibration_groups={len(calib_groups)} "
          f"fit_groups={len(fit_groups)}", flush=True)

    model = make_model(args.model, args.C, args.gamma)
    model.fit(x[fit_mask], y[fit_mask])
    scores = np.asarray(model.decision_function(x[calib_mask]))
    empty = scores[y[calib_mask] == 0]
    person = scores[y[calib_mask] == 1]
    med_empty, med_person = float(np.median(empty)), float(np.median(person))
    center = 0.5 * (med_empty + med_person)
    scale = max((med_person - med_empty) / 4.0, 1e-6)
    enter_raw, exit_raw = choose_thresholds(empty, person)
    enter_val = float(value_of(np.array([enter_raw]), center, scale)[0])
    exit_val = float(value_of(np.array([exit_raw]), center, scale)[0])

    final = make_model(args.model, args.C, args.gamma)
    fit_started = time.perf_counter()
    final.fit(x, y)
    fit_seconds = time.perf_counter() - fit_started

    import io
    stream = io.BytesIO()
    joblib.dump(final, stream)
    model_bytes = stream.tell()
    bundle = {
        "model": final,
        "model_type": args.model,
        "feature_count": int(x.shape[1]),
        "feature_layout": args.columns,
        "source_feature_count": int(x_all.shape[1]),
        "window_size": 80,
        "C": args.C, "gamma": args.gamma,
        "calibration": {"center": center, "scale": scale,
                        "median_empty": med_empty, "median_person": med_person},
        "thresholds": {"enter": enter_val, "exit": exit_val,
                       "enter_raw": enter_raw, "exit_raw": exit_raw},
        "hysteresis": {"enter_count": 8, "exit_count": 15},
        "training": {
            "cache": str(args.cache.resolve()),
            "windows_requested": args.train_windows,
            "windows_sampled": int(len(y)),
            "calibration_groups": calib_groups,
            "fit_groups": fit_groups,
            "seed": args.seed,
            "fit_seconds": round(fit_seconds, 3),
            "model_bytes": model_bytes,
        },
        "calibration_scores": {
            "empty_windows": int(len(empty)), "person_windows": int(len(person)),
            "empty_median": med_empty, "person_median": med_person,
            "empty_q95": float(np.quantile(empty, 0.95)) if len(empty) else None,
            "empty_q99": float(np.quantile(empty, 0.99)) if len(empty) else None,
            "person_q05": float(np.quantile(person, 0.05)) if len(person) else None,
        },
        "environment": {"python": platform.python_version(),
                        "numpy": np.__version__,
                        "scikit_learn": sklearn.__version__},
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.output)
    meta = {k: v for k, v in bundle.items() if k != "model"}
    args.output.with_suffix(".json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in meta.items()
                      if k in ("model_type", "feature_count", "C", "gamma",
                               "calibration", "thresholds", "training")},
                     ensure_ascii=False, indent=2))
    print(f"saved {args.output} ({model_bytes/1024:.1f} KB model, "
          f"elapsed {time.time()-started:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
