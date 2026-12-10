#!/usr/bin/env python3
"""Tune RBF-SVM hyperparameters on a feature cache with group five-fold splits.

For each feature width, every fold samples training windows evenly across the
training groups, selects C/gamma on a held-out 20% of those groups, then refits
on a capped training sample and predicts every window of the outer test groups.
Test windows are never subsampled.  ``--grid-only`` saves the inner validation
scores for the heatmap; ``--fold`` runs one outer fold.  ``--compare-logreg``
trains logistic regression on the same final training set.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
from optimize_teacher_stage1 import group_splits, metrics  # noqa: E402

GRID = [(c, g) for c in (0.3, 1.0, 3.0, 10.0, 30.0)
        for g in (1e-4, 3e-4, 1e-3, 3e-3)]
LR_GRID = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)


def sample_per_group(groups: np.ndarray, per_group: int) -> np.ndarray:
    chosen = []
    for name in np.unique(groups):
        idx = np.flatnonzero(groups == name)
        pos = np.linspace(0, len(idx) - 1, min(per_group, len(idx)), dtype=np.int64)
        chosen.append(idx[pos])
    return np.sort(np.concatenate(chosen))


def fit_score(x_fit, y_fit, x_val, y_val, groups_val, c, gamma):
    model = make_pipeline(
        StandardScaler(),
        SVC(C=c, gamma=gamma, kernel="rbf", class_weight="balanced",
            cache_size=500, random_state=42),
    )
    model.fit(x_fit, y_fit)
    pred = model.predict(x_val)
    return metrics(y_val, pred, groups_val)["group_macro_balanced_accuracy"]


def fit_score_lr(x_fit, y_fit, x_val, y_val, groups_val, c):
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=c, class_weight="balanced",
                           max_iter=5000, random_state=42),
    )
    model.fit(x_fit, y_fit)
    pred = model.predict(x_val)
    return metrics(y_val, pred, groups_val)["group_macro_balanced_accuracy"]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path,
                   default=BASE / "results/features160_all.npz")
    p.add_argument("--dims", default="41,120")
    p.add_argument("--per-group", type=int, default=1000)
    p.add_argument("--refit-cap", type=int, default=0,
                   help="cap the refit sample per fold; 0 = no cap")
    p.add_argument("--compare-logreg", action="store_true",
                   help="fit logistic regression on the same final training set")
    p.add_argument("--grid-only", action="store_true",
                   help="only score the C/gamma grid; skip refit and test")
    p.add_argument("--fold", type=int, default=0,
                   help="run one 1-based outer fold; 0 = all folds")
    p.add_argument("--cs", default="", help="comma-separated C values; overrides the default grid")
    p.add_argument("--gammas", default="", help="comma-separated gamma values; overrides the default grid")
    p.add_argument("--random-82", action="store_true",
                   help="evaluate a random 8:2 split, selecting C/gamma unless fixed values are given")
    p.add_argument("--fixed-c", type=float, default=None,
                   help="skip random-split selection and use this C")
    p.add_argument("--fixed-gamma", type=float, default=None,
                   help="skip random-split selection and use this gamma")
    p.add_argument("--select-cap", type=int, default=30000,
                   help="training windows used for random 8:2 parameter selection")
    p.add_argument("--lr-c", type=float, default=0.01,
                   help="logistic-regression C used with --random-82 --compare-logreg")
    p.add_argument("--output", type=Path,
                   default=BASE / "results/reference/svm_tuning.json")
    args = p.parse_args()

    if args.cs or args.gammas:
        if not (args.cs and args.gammas):
            raise SystemExit("--cs and --gammas must be given together")
        grid = [(float(c), float(g)) for c in args.cs.split(",") if c.strip()
                for g in args.gammas.split(",") if g.strip()]
    else:
        grid = GRID

    with np.load(args.cache, allow_pickle=True) as data:
        x_all = np.asarray(data["x"], dtype=np.float32)
        y = data["y"].astype(np.int8)
        groups = data["groups"].astype(str)

    dim = int(args.dims.split(",")[0])
    x = x_all[:, :dim]

    if args.random_82:
        if (args.fixed_c is None) != (args.fixed_gamma is None):
            raise SystemExit("give both or neither of --fixed-c/--fixed-gamma")
        train_idx, test_idx = train_test_split(
            np.arange(len(y)), test_size=0.2, random_state=42)
        if args.fixed_c is None:
            rng = np.random.default_rng(42)
            select_idx = rng.choice(
                train_idx, size=min(args.select_cap, len(train_idx)), replace=False)
            fit_idx, val_idx = train_test_split(
                select_idx, test_size=0.2, random_state=42,
                stratify=y[select_idx])
            best = None
            for c, gamma in grid:
                model = make_pipeline(
                    StandardScaler(),
                    SVC(C=c, gamma=gamma, kernel="rbf",
                        class_weight="balanced", cache_size=500, random_state=42),
                )
                model.fit(x[fit_idx], y[fit_idx])
                pred = model.predict(x[val_idx])
                score = float(np.mean(pred == y[val_idx]))
                if best is None or score > best[0]:
                    best = (score, c, gamma)
            selection_score, sel_c, sel_gamma = best
        else:
            selection_score, sel_c, sel_gamma = None, args.fixed_c, args.fixed_gamma
        if args.refit_cap and len(train_idx) > args.refit_cap:
            rng = np.random.default_rng(42)
            chosen = []
            for label in (0, 1):
                idx = train_idx[y[train_idx] == label]
                take = int(round(args.refit_cap * len(idx) / len(train_idx)))
                chosen.append(rng.choice(idx, size=min(take, len(idx)), replace=False))
            train_idx = np.sort(np.concatenate(chosen))
        model = make_pipeline(
            StandardScaler(),
            SVC(C=sel_c, gamma=sel_gamma, kernel="rbf",
                class_weight="balanced", cache_size=500, random_state=42),
        )
        model.fit(x[train_idx], y[train_idx])
        row = metrics(y[test_idx], model.predict(x[test_idx]), groups[test_idx])
        row.update({"C": sel_c, "gamma": sel_gamma,
                    "selection_accuracy": selection_score,
                    "train_windows": int(len(train_idx)),
                    "test_windows": int(len(test_idx))})
        if args.compare_logreg:
            lr = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=args.lr_c, class_weight="balanced",
                                   max_iter=5000, random_state=42),
            )
            lr.fit(x[train_idx], y[train_idx])
            lr_row = metrics(y[test_idx], lr.predict(x[test_idx]), groups[test_idx])
            row["logreg_C"] = args.lr_c
            row["logreg_window_accuracy"] = lr_row["window_accuracy"]
            row["logreg_window_balanced_accuracy"] = lr_row["window_balanced_accuracy"]
            row["logreg_group_macro_balanced_accuracy"] = lr_row["group_macro_balanced_accuracy"]
        out = {"protocol": {"split": "random 8:2", "seed": 42,
                            "select_cap": args.select_cap,
                            "train_cap": args.refit_cap,
                            "compare_logreg": bool(args.compare_logreg)},
               "dimensions": {str(dim): {"random_8_2": row}}}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(out, ensure_ascii=False, indent=1),
                               encoding="utf-8")
        print(json.dumps(row, ensure_ascii=False, indent=1))
        return 0

    folds = group_splits(y, groups, 5, 42)
    if args.fold:
        if not 1 <= args.fold <= len(folds):
            raise SystemExit(f"--fold must be 1..{len(folds)}")
        folds = [folds[args.fold - 1]]
    result = {"protocol": {"outer_folds": 5, "seed": 42,
                           "only_fold": args.fold or None,
                           "sampling": f"{args.per_group} windows/group",
                           "selection": "20% training groups",
                           "refit_cap": args.refit_cap,
                           "compare_logreg": bool(args.compare_logreg),
                           "grid_only": bool(args.grid_only),
                           "grid": grid,
                           "logreg_grid": LR_GRID},
              "dimensions": {}}
    for dim in [int(v) for v in args.dims.split(",") if v.strip()]:
        x = x_all[:, :dim]
        fold_rows = []
        started = time.time()
        for fold, (train, test) in enumerate(folds, 1):
            fold_no = args.fold or fold
            sampled = sample_per_group(groups[train], args.per_group)
            # one group-held-out split inside the sampled training set
            inner = group_splits(y[sampled], groups[sampled], 5, 200 + fold)
            fit_idx, val_idx = inner[0]
            best = None
            grid_rows = []
            for c, gamma in grid:
                score = fit_score(
                    x[sampled][fit_idx], y[sampled][fit_idx],
                    x[sampled][val_idx], y[sampled][val_idx],
                    groups[sampled][val_idx], c, gamma)
                grid_rows.append({"C": c, "gamma": gamma,
                                  "inner_group_ba": score})
                if best is None or score > best[0]:
                    best = (score, c, gamma)
            inner_score, c, gamma = best
            if args.grid_only:
                fold_rows.append({"fold": fold_no, "grid": grid_rows})
                print(f"dim {dim} fold {fold_no}: best C={c} gamma={gamma} "
                      f"inner_group_ba={inner_score:.4f}", flush=True)
                continue
            model = make_pipeline(
                StandardScaler(),
                SVC(C=c, gamma=gamma, kernel="rbf", class_weight="balanced",
                    cache_size=500, random_state=42),
            )
            if args.refit_cap:
                n_groups = len(np.unique(groups[train]))
                per_group = max(1, int(np.ceil(args.refit_cap / n_groups)))
                fit_idx_final = train[sample_per_group(groups[train], per_group)]
            else:
                fit_idx_final = sampled
            model.fit(x[fit_idx_final], y[fit_idx_final])
            pred = model.predict(x[test])
            row = metrics(y[test], pred, groups[test])
            row.update({"fold": fold_no, "C": c, "gamma": gamma,
                        "inner_group_ba": inner_score,
                        "sampled_windows": int(len(sampled)),
                        "fit_windows": int(len(fit_idx_final))})
            if args.compare_logreg:
                best_lr = None
                for c_lr in LR_GRID:
                    lr_score = fit_score_lr(
                        x[sampled][fit_idx], y[sampled][fit_idx],
                        x[sampled][val_idx], y[sampled][val_idx],
                        groups[sampled][val_idx], c_lr)
                    if best_lr is None or lr_score > best_lr[0]:
                        best_lr = (lr_score, c_lr)
                lr_score, c_lr = best_lr
                lr = make_pipeline(
                    StandardScaler(),
                    LogisticRegression(C=c_lr, class_weight="balanced",
                                       max_iter=5000, random_state=42),
                )
                lr.fit(x[fit_idx_final], y[fit_idx_final])
                lr_row = metrics(y[test], lr.predict(x[test]), groups[test])
                row["logreg_C"] = c_lr
                row["logreg_inner_group_ba"] = lr_score
                row["logreg_group_macro_balanced_accuracy"] = (
                    lr_row["group_macro_balanced_accuracy"])
                row["logreg_window_accuracy"] = lr_row["window_accuracy"]
            fold_rows.append(row)
            print(f"dim {dim} fold {fold_no}: C={c} gamma={gamma} "
                  f"group_ba={row['group_macro_balanced_accuracy']:.4f}", flush=True)
        if args.grid_only:
            cs = sorted({r["C"] for fold in fold_rows for r in fold["grid"]})
            gs = sorted({r["gamma"] for fold in fold_rows for r in fold["grid"]})
            matrix = []
            for c in cs:
                row = []
                for g in gs:
                    values = [r["inner_group_ba"] for fold in fold_rows
                              for r in fold["grid"] if r["C"] == c and r["gamma"] == g]
                    row.append(float(np.mean(values)))
                matrix.append(row)
            result["dimensions"][str(dim)] = {
                "grid_C": cs,
                "grid_gamma": gs,
                "mean_grid_group_ba": matrix,
                "folds": fold_rows,
                "seconds": round(time.time() - started, 1),
            }
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, ensure_ascii=False, indent=1),
                                   encoding="utf-8")
            continue
        result["dimensions"][str(dim)] = {
            "mean_group_macro_balanced_accuracy": float(np.mean(
                [r["group_macro_balanced_accuracy"] for r in fold_rows])),
            "mean_window_accuracy": float(np.mean(
                [r["window_accuracy"] for r in fold_rows])),
            "mean_logreg_group_macro_balanced_accuracy": (
                float(np.mean([r["logreg_group_macro_balanced_accuracy"]
                               for r in fold_rows]))
                if args.compare_logreg else None),
            "mean_logreg_window_accuracy": (
                float(np.mean([r["logreg_window_accuracy"] for r in fold_rows]))
                if args.compare_logreg else None),
            "folds": fold_rows,
            "seconds": round(time.time() - started, 1),
        }
        # Write after each width so a long run keeps completed results.
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=1),
                               encoding="utf-8")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=1),
                           encoding="utf-8")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "folds"}
                      for k, v in result["dimensions"].items()},
                     ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
