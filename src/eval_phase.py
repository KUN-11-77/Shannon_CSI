#!/usr/bin/env python3
"""E3: does phase add independent information on top of the 152-D set?

Feature sets
------------
f120        120 amplitude features
f134        120 + 14 phase
f152        120 + E1 + E2a + E2b
f166        152 + 14 phase
f146        120 + E2b + 14 phase

Two protocols, identical splits/seeds to the earlier experiments:
1. group-wise five-fold screen (160 evenly spaced windows per log, C=0.01);
2. hard-case time-held-out segments with the validated adaptation weights.

The phase cache must align one-to-one with the 160-D cache; the script
asserts this before evaluating.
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

BASE_FEATURES = BASE / "results/features160_all.npz"
PHASE_FEATURES = BASE / "results/features_phase_all.npz"


def build_sets(x160: np.ndarray, phase: np.ndarray) -> dict:
    base120 = x160[:, :120]
    e2b = x160[:, 148:160]
    e1e2 = x160[:, 128:160]
    return {
        "f120": base120,
        "f134": np.concatenate([base120, phase], axis=1),
        "f152": np.concatenate([base120, e1e2], axis=1),
        "f166": np.concatenate([base120, e1e2, phase], axis=1),
        "f146": np.concatenate([base120, e2b, phase], axis=1),
    }


def groupwise_screen(sets: dict, y, groups, files) -> dict:
    chosen = select_windows(files, 160)
    yy, gg = y[chosen], groups[chosen]
    rows = {}
    for name, x in sets.items():
        bas, accs = [], []
        for train, test in group_splits(yy, gg, 5, SEED):
            model = make_model("logreg", 0.01, 0.001)
            model.fit(x[chosen][train], yy[train])
            pred = model.predict(x[chosen][test])
            m = metrics(yy[test], pred, gg[test])
            bas.append(m["group_macro_balanced_accuracy"])
            accs.append(m["window_accuracy"])
        rows[name] = {
            "group_macro_balanced_accuracy": float(np.mean(bas)),
            "window_accuracy": float(np.mean(accs)),
            "per_fold_group_ba": [float(v) for v in bas],
        }
    return rows


def hard_case(sets: dict, y, groups, files) -> dict:
    train_idx, test_idx = group_splits(y, groups, 5, SEED)[3]
    train_groups = np.unique(groups[train_idx])
    normal_groups = [g for g in np.unique(groups[test_idx]) if g not in HARD_GROUPS]
    base_all = np.flatnonzero(np.isin(groups, train_groups))
    base_idx = base_all[sample_windows(files[base_all], 100_000, SEED)]

    hard = {}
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
    norm_idx = {g: np.flatnonzero(groups == g) for g in normal_groups}

    def norm_ba(pred):
        per = [float(np.mean(pred[norm_idx[g]] == y[norm_idx[g]]))
               for g in normal_groups]
        pos = [v for g, v in zip(normal_groups, per) if y[norm_idx[g]][0] == 1]
        neg = [v for g, v in zip(normal_groups, per) if y[norm_idx[g]][0] == 0]
        return 0.5 * (float(np.mean(pos)) + float(np.mean(neg))), per

    rows = {}
    for name, x in sets.items():
        out = {}
        variants = {
            "baseline": (base_idx, None),
            "adapted": (
                np.concatenate([base_idx, metal_train, middle_train]),
                np.concatenate([
                    np.where(y[base_idx] == 0, 10.0, 1.0),
                    np.full(len(metal_train), 0.2),
                    np.full(len(middle_train), 2.0),
                ]).astype(np.float64)),
        }
        for label, (idx, weights) in variants.items():
            model = make_model("logreg", 0.01, 0.001)
            model.fit(x[idx], y[idx],
                      **({"logisticregression__sample_weight": weights}
                         if weights is not None else {}))
            pred = model.predict(x)
            ba, per = norm_ba(pred)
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
    parser.add_argument("--output", type=Path,
                        default=BASE / "results/hardcase/phase_results.json")
    args = parser.parse_args()

    with np.load(BASE_FEATURES, allow_pickle=True) as a, \
            np.load(PHASE_FEATURES, allow_pickle=True) as b:
        x160 = np.asarray(a["x"], dtype=np.float32)
        y = a["y"].astype(np.int8)
        groups = a["groups"].astype(str)
        files = a["files"].astype(str)
        phase = np.asarray(b["x"], dtype=np.float32)
        assert len(phase) == len(y), "phase cache length mismatch"
        assert np.array_equal(y, b["y"]) and np.array_equal(groups, b["groups"]), \
            "phase cache alignment mismatch"
        assert np.array_equal(files, b["files"]), "phase cache file mismatch"
    print(f"windows={len(y)} phase features={phase.shape[1]} "
          f"phase finite={bool(np.isfinite(phase).all())}")

    sets = build_sets(x160, phase)
    screen = groupwise_screen(sets, y, groups, files)
    print("\n== group-wise screen (160 windows/log, C=0.01) ==")
    for name, r in screen.items():
        print(f"{name}: group_BA={r['group_macro_balanced_accuracy']:.4f} "
              f"window_acc={r['window_accuracy']:.4f}")

    hard = hard_case(sets, y, groups, files)
    print("\n== hard-case (time-held-out) ==")
    for name, r in hard.items():
        b, a = r["baseline"], r["adapted"]
        print(f"{name}: baseline metalFPR={b['metal_test_fpr']:.3f} "
              f"midRec={b['middle_test_recall']:.3f} normalBA={b['normal_test_ba']:.4f} | "
              f"adapted metalFPR={a['metal_test_fpr']:.3f} "
              f"midRec={a['middle_test_recall']:.3f} normalBA={a['normal_test_ba']:.4f}")

    result = {"groupwise_screen": screen, "hard_case": hard,
              "phase_features": int(phase.shape[1])}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    print(f"\nsaved {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
