#!/usr/bin/env python3
"""Evaluate the E1 signal-quality and E2 correlation/spectral features.

Feature sets (160-column cache)
-------------------------------
E0_120        columns 0:120            existing hand-crafted set
E0_128        columns 0:128            + 8 periodicity / burstiness
E1_signal     0:120 + 128:138          RSSI / raw amplitude / quality
E2a_corr      0:120 + 138:148          cross-subcarrier correlation
E2b_spectral  0:120 + 148:160          80/160/300-frame spectral features
E1+E2a        0:120 + 128:148
E1+E2a+E2b    0:120 + 128:160
all_160       0:160

Two protocols, same split/seeds as the rest of the project:
1. group-wise five-fold screen (160 evenly spaced windows per log, C=0.01);
2. hard-case adaptation on the fold-4 held-out metal/middle logs with the
   validated weights (metal 0.2, middle 2, ordinary empty 10).

The script is read-only apart from the results JSON.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
from optimize_teacher_stage1 import (  # noqa: E402
    group_splits, metrics, select_windows)
from src.train_final import make_model, sample_windows  # noqa: E402
from src.hard_case_stage1 import (  # noqa: E402
    split_segments, HARD_GROUPS, METAL, MIDDLE, SEED)

def _pick(*spans):
    def apply(x):
        parts = [x[:, a:b] for a, b in spans]
        return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=1)
    return apply


# 160-column layout: base 0:120, old extras 120:128,
# E1 128:138, E2a 138:148, E2b 148:160.
FEATURE_SETS = {
    "E0_120": _pick((0, 120)),
    "E0_128": _pick((0, 128)),
    "E1_signal": _pick((0, 120), (128, 138)),
    "E2a_corr": _pick((0, 120), (138, 148)),
    "E2b_spectral": _pick((0, 120), (148, 160)),
    "E1+E2a": _pick((0, 120), (128, 148)),
    "E1+E2a+E2b": _pick((0, 120), (128, 160)),
    "all_160": _pick((0, 160)),
}


def groupwise_screen(x_all, y, groups, files):
    chosen = select_windows(files, 160)
    x = x_all[chosen]
    yy, gg = y[chosen], groups[chosen]
    rows = {}
    for name, pick in FEATURE_SETS.items():
        folds = group_splits(yy, gg, 5, SEED)
        bas, accs, wbas = [], [], []
        for train, test in folds:
            model = make_model("logreg", 0.01, 0.001)
            model.fit(pick(x)[train], yy[train])
            pred = model.predict(pick(x)[test])
            m = metrics(yy[test], pred, gg[test])
            bas.append(m["group_macro_balanced_accuracy"])
            accs.append(m["window_accuracy"])
            wbas.append(m["window_balanced_accuracy"])
        rows[name] = {
            "group_macro_balanced_accuracy": float(np.mean(bas)),
            "window_accuracy": float(np.mean(accs)),
            "window_balanced_accuracy": float(np.mean(wbas)),
            "per_fold_group_ba": [float(v) for v in bas],
            "windows": int(len(chosen)),
        }
    return rows


def hard_case(x_all, y, groups, files):
    train_idx, test_idx = group_splits(y, groups, 5, SEED)[3]
    train_groups = np.unique(groups[train_idx])
    normal_groups = [g for g in np.unique(groups[test_idx]) if g not in HARD_GROUPS]
    base_all = np.flatnonzero(np.isin(groups, train_groups))
    base_idx = base_all[sample_windows(files[base_all], 100_000, SEED)]

    hard = {name: {} for name in HARD_GROUPS}
    for name in HARD_GROUPS:
        mask = groups == name
        parts = {k: [] for k in ("train", "val", "test")}
        for f in np.unique(files[mask]):
            seg = split_segments(np.flatnonzero(mask & (files == f)))
            for k in parts:
                parts[k].append(seg[k])
        hard[name] = {k: np.sort(np.concatenate(v)) for k, v in parts.items()}
    metal_train = hard[METAL]["train"]
    middle_train = hard[MIDDLE]["train"]
    hard_train = np.concatenate([metal_train, middle_train])
    norm_idx = {g: np.flatnonzero(groups == g) for g in normal_groups}

    def normal_ba(pred):
        per = [float(np.mean(pred[norm_idx[g]] == y[norm_idx[g]]))
               for g in normal_groups]
        pos = [v for g, v in zip(normal_groups, per) if y[norm_idx[g]][0] == 1]
        neg = [v for g, v in zip(normal_groups, per) if y[norm_idx[g]][0] == 0]
        return 0.5 * (float(np.mean(pos)) + float(np.mean(neg))), per

    rows = {}
    for name, pick in FEATURE_SETS.items():
        x = pick(x_all)
        variants = {"baseline": (base_idx, None)}
        idx = np.concatenate([base_idx, hard_train])
        sw = np.concatenate([
            np.where(y[base_idx] == 0, 10.0, 1.0),
            np.full(len(metal_train), 0.2),
            np.full(len(middle_train), 2.0),
        ]).astype(np.float64)
        variants["adapted"] = (idx, sw)
        out = {}
        for label, (fit_idx, weights) in variants.items():
            model = make_model("logreg", 0.01, 0.001)
            model.fit(x[fit_idx], y[fit_idx],
                      **({"logisticregression__sample_weight": weights}
                         if weights is not None else {}))
            pred = model.predict(x)
            ba, per = normal_ba(pred)
            out[label] = {
                "metal_test_fpr": float(np.mean(pred[hard[METAL]["test"]] == 1)),
                "metal_val_tnr": 1.0 - float(np.mean(pred[hard[METAL]["val"]] == 1)),
                "middle_test_recall": float(np.mean(pred[hard[MIDDLE]["test"]] == 1)),
                "middle_val_recall": float(np.mean(pred[hard[MIDDLE]["val"]] == 1)),
                "normal_test_ba": ba,
                "normal_per_group": {g: v for g, v in zip(normal_groups, per)},
            }
        rows[name] = out
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path,
                        default=BASE / "results/features160_all.npz")
    parser.add_argument("--output", type=Path,
                        default=BASE / "results/hardcase/extra_features_results.json")
    args = parser.parse_args()

    with np.load(args.cache, allow_pickle=True) as data:
        x_all = data["x"].astype(np.float32)
        y = data["y"].astype(np.int8)
        groups = data["groups"].astype(str)
        files = data["files"].astype(str)
    finite = np.isfinite(x_all).all()
    print(f"cache={args.cache} windows={len(y)} features={x_all.shape[1]} finite={finite}")

    screen = groupwise_screen(x_all, y, groups, files)
    print("\n== group-wise screen (160 windows/log, C=0.01) ==")
    for name, r in screen.items():
        print(f"{name}: group_BA={r['group_macro_balanced_accuracy']:.4f} "
              f"window_acc={r['window_accuracy']:.4f} "
              f"window_BA={r['window_balanced_accuracy']:.4f}")

    hard_rows = hard_case(x_all, y, groups, files)
    print("\n== hard-case (time-held-out segments) ==")
    for name, r in hard_rows.items():
        b, a = r["baseline"], r["adapted"]
        print(f"{name}: baseline metalFPR={b['metal_test_fpr']:.3f} "
              f"midRec={b['middle_test_recall']:.3f} normalBA={b['normal_test_ba']:.4f} | "
              f"adapted metalFPR={a['metal_test_fpr']:.3f} "
              f"midRec={a['middle_test_recall']:.3f} normalBA={a['normal_test_ba']:.4f}")

    result = {
        "cache": str(args.cache),
        "feature_count": int(x_all.shape[1]),
        "columns": {"base": [0, 120], "old_extra": [120, 128],
                    "new_extra": [128, 144]},
        "groupwise_screen": screen,
        "hard_case": hard_rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    print(f"\nsaved {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
