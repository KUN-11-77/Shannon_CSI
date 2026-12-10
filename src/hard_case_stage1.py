#!/usr/bin/env python3
"""Stage 1: hard-case adaptation with the existing difficult-scene logs.

Protocol
--------
* Base training uses the fold-4 *training* groups of the original group-wise
  split (seed 42), sampled evenly per log to 100k windows.  The original
  cross-group scoreboard is untouched and is never mixed with the adaptation
  numbers.
* The two difficult conditions are fold-4 *test* groups.  Each of their logs
  is split into contiguous early / middle / late segments (60 / 15 / 25 %)
  with a guard gap of 300 windows.  Windows are 80 frames with stride 1 and
  the Hampel filter keeps 41 frames of history, so a 300-window gap means no
  raw frame (nor filter context) is shared between segments.
* Early segments are added to training: metal rotation is a hard negative,
  the middle room is a hard positive.  Ordinary empty windows can be
  up-weighted to protect the empty class, because a cluster of high-motion
  negatives otherwise moves the linear boundary against ordinary empty scenes.
* Selection uses the middle segments only:
    1. a candidate must reach metal validation TNR >= 0.96 and middle
       validation recall >= 0.85;
    2. among those, take the smallest metal weight (least boundary movement),
       then the smallest middle weight, then the largest ordinary-empty
       protection.
  The late segments are the independent test.  The four other fold-4 test
  groups are a held-out no-degradation check.

Outputs
-------
``results/hardcase/stage1_results.json``
``results/hardcase/benchmark.npz``
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
from optimize_teacher_stage1 import group_splits  # noqa: E402
from src.train_final import make_model, sample_windows  # noqa: E402

OUT = BASE / "results/hardcase"
CACHE = BASE / "results/features160_all.npz"
FEATURE_COUNT = 120
TRAIN_WINDOWS = 100_000
GUARD = 300
FRACTIONS = (0.60, 0.15, 0.25)
SEED = 42
MIN_METAL_TNR = 0.96
MIN_MIDDLE_RECALL = 0.85

METAL = "小会议室场景/小会议室_APSTA间距2米_无人_加金属设备在LOS径附近转动_24G频段"
MIDDLE = "公寓场景/公寓场景_APSTA间距二堵墙_活动人员_在中间房间活动_24G频段"
HARD_GROUPS = (METAL, MIDDLE)

# (metal hard-negative weight, middle hard-positive weight, ordinary-empty weight)
GRID = [(mw, pw, ew)
        for mw in (0.1, 0.2, 0.5, 1.0)
        for pw in (1.0, 2.0)
        for ew in (5.0, 10.0, 20.0)]


def split_segments(idx: np.ndarray) -> dict[str, np.ndarray]:
    """Contiguous train / val / test slices with a guard gap between them."""
    idx = np.sort(idx)
    n = len(idx)
    train_n = int(round(FRACTIONS[0] * n))
    val_n = int(round(FRACTIONS[1] * n))
    val_start = train_n + GUARD
    val_end = val_start + val_n
    test_start = val_end + GUARD
    if train_n <= 0 or val_end >= n or test_start >= n:
        raise ValueError(f"log too short for the requested split: n={n}")
    return {"train": idx[:train_n], "val": idx[val_start:val_end],
            "test": idx[test_start:]}


def log_segments(files: np.ndarray, mask: np.ndarray) -> dict[str, np.ndarray]:
    parts = {k: [] for k in ("train", "val", "test")}
    for name in np.unique(files[mask]):
        sub = split_segments(np.flatnonzero(mask & (files == name)))
        for k in parts:
            parts[k].append(sub[k])
    return {k: np.sort(np.concatenate(v)) for k, v in parts.items()}


def positive_rate(pred: np.ndarray, idx: np.ndarray) -> float:
    """Recall for a positive group, FPR for an empty group."""
    return float(np.mean(pred[idx] == 1))


def group_scores(pred: np.ndarray, y: np.ndarray, idx_by_group: dict[str, np.ndarray]) -> dict:
    per = {name: float(np.mean(pred[idx] == y[idx]))
           for name, idx in idx_by_group.items()}
    pos = [v for name, v in per.items() if y[idx_by_group[name]][0] == 1]
    neg = [v for name, v in per.items() if y[idx_by_group[name]][0] == 0]
    ba = 0.5 * (float(np.mean(pos)) + float(np.mean(neg))) if pos and neg else float("nan")
    return {"per_group": per, "group_macro_balanced_accuracy": ba}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    with np.load(CACHE, allow_pickle=True) as data:
        x_all = data["x"][:, :FEATURE_COUNT].astype(np.float32)
        y_all = data["y"].astype(np.int8)
        groups_all = data["groups"].astype(str)
        files_all = data["files"].astype(str)

    train_idx, test_idx = group_splits(y_all, groups_all, 5, SEED)[3]
    train_groups = np.unique(groups_all[train_idx])
    normal_groups = [g for g in np.unique(groups_all[test_idx]) if g not in HARD_GROUPS]
    print(f"fold-4 train groups={len(train_groups)}, normal test groups={len(normal_groups)}")

    base_all = np.flatnonzero(np.isin(groups_all, train_groups))
    base_idx = base_all[sample_windows(files_all[base_all], TRAIN_WINDOWS, SEED)]
    base_is_empty = y_all[base_idx] == 0

    hard = {name: log_segments(files_all, groups_all == name) for name in HARD_GROUPS}
    for name, seg in hard.items():
        print(f"{name.split('/')[-1][:40]}: "
              f"train={len(seg['train'])} val={len(seg['val'])} test={len(seg['test'])}")

    metal_train = hard[METAL]["train"]
    middle_train = hard[MIDDLE]["train"]
    hard_train = np.concatenate([metal_train, middle_train])
    norm_idx = {g: np.flatnonzero(groups_all == g) for g in normal_groups}

    def fit(metal_w: float, middle_w: float, empty_w: float, include_hard: bool):
        if not include_hard:
            idx, sw = base_idx, None
        else:
            idx = np.concatenate([base_idx, hard_train])
            sw = np.concatenate([
                np.where(base_is_empty, empty_w, 1.0),
                np.full(len(metal_train), metal_w),
                np.full(len(middle_train), middle_w),
            ]).astype(np.float64)
        model = make_model("logreg", 0.01, 0.001)
        model.fit(x_all[idx], y_all[idx],
                  **({"logisticregression__sample_weight": sw} if sw is not None else {}))
        return model

    def evaluate(model) -> dict:
        pred = model.predict(x_all)
        return {
            "metal_val_tnr": 1.0 - positive_rate(pred, hard[METAL]["val"]),
            "metal_test_fpr": positive_rate(pred, hard[METAL]["test"]),
            "middle_val_recall": positive_rate(pred, hard[MIDDLE]["val"]),
            "middle_test_recall": positive_rate(pred, hard[MIDDLE]["test"]),
            "normal": group_scores(pred, y_all, norm_idx),
        }

    baseline = evaluate(fit(0, 0, 1.0, include_hard=False))
    print(f"\nbaseline: metal_test_FPR={baseline['metal_test_fpr']:.3f} "
          f"middle_test_recall={baseline['middle_test_recall']:.3f} "
          f"normal-test_BA={baseline['normal']['group_macro_balanced_accuracy']:.4f}")

    rows, models = [], {}
    for metal_w, middle_w, empty_w in GRID:
        m = evaluate(fit(metal_w, middle_w, empty_w, include_hard=True))
        rows.append({"metal_w": metal_w, "middle_w": middle_w, "empty_w": empty_w, **m})
        models[(metal_w, middle_w, empty_w)] = m
        print(f"mw={metal_w:>3} pw={middle_w:>3} ew={empty_w:>4}: "
              f"val metal_TNR={m['metal_val_tnr']:.3f} "
              f"middle_recall={m['middle_val_recall']:.3f} | "
              f"test metal_FPR={m['metal_test_fpr']:.3f} "
              f"middle_recall={m['middle_test_recall']:.3f} "
              f"normal-test_BA={m['normal']['group_macro_balanced_accuracy']:.4f}")

    feasible = [r for r in rows
                if r["metal_val_tnr"] >= MIN_METAL_TNR
                and r["middle_val_recall"] >= MIN_MIDDLE_RECALL]
    pool = feasible or rows
    best_row = min(pool, key=lambda r: (r["metal_w"], r["middle_w"], -r["empty_w"]))
    key = (best_row["metal_w"], best_row["middle_w"], best_row["empty_w"])
    print(f"\nselected metal_w={key[0]} middle_w={key[1]} ordinary_empty_w={key[2]} "
          f"(feasible={bool(feasible)})")
    print("normal-test per group (baseline -> adapted):")
    for g in normal_groups:
        b = baseline["normal"]["per_group"][g]
        a = best_row["normal"]["per_group"][g]
        print(f"  {g.split('/')[-1][:52]}: {b:.3f} -> {a:.3f}")

    best_model = fit(*key, include_hard=True)
    model_base = fit(0, 0, 1.0, include_hard=False)
    base_pred = model_base.predict(x_all)
    best_pred = best_model.predict(x_all)
    bench_idx = np.sort(np.concatenate([hard[n]["test"] for n in HARD_GROUPS]))
    np.savez_compressed(
        OUT / "benchmark.npz",
        index=bench_idx,
        group=groups_all[bench_idx],
        files=files_all[bench_idx],
        label=y_all[bench_idx],
        score_base=model_base.decision_function(x_all)[bench_idx].astype(np.float32),
        pred_base=base_pred[bench_idx].astype(np.int8),
        score_adapted=best_model.decision_function(x_all)[bench_idx].astype(np.float32),
        pred_adapted=best_pred[bench_idx].astype(np.int8),
    )
    summary = {
        "protocol": {
            "fractions": FRACTIONS, "guard_windows": GUARD,
            "window_frames": 80, "stride_frames": 1, "filter_history_frames": 41,
            "base_sample": "fold-4 train groups, evenly spaced per log",
            "base_windows": int(len(base_idx)),
            "hard_train_windows": {"metal": int(len(metal_train)),
                                   "middle": int(len(middle_train))},
            "selection": f"metal val TNR >= {MIN_METAL_TNR} and middle val "
                         f"recall >= {MIN_MIDDLE_RECALL}; then smallest metal "
                         "weight, smallest middle weight, largest empty protection",
        },
        "segments": {name: {k: int(len(v)) for k, v in seg.items()}
                     for name, seg in hard.items()},
        "baseline": baseline,
        "sweep": rows,
        "selected": {"metal_w": key[0], "middle_w": key[1],
                     "ordinary_empty_w": key[2], "feasible": bool(feasible),
                     "metrics": best_row},
        "benchmark": {
            "path": str((OUT / "benchmark.npz").relative_to(BASE)),
            "windows": int(len(bench_idx)),
            "metal_test_FP_base": int((base_pred[hard[METAL]["test"]] == 1).sum()),
            "metal_test_FP_adapted": int((best_pred[hard[METAL]["test"]] == 1).sum()),
            "middle_test_miss_base": int((base_pred[hard[MIDDLE]["test"]] == 0).sum()),
            "middle_test_miss_adapted": int((best_pred[hard[MIDDLE]["test"]] == 0).sum()),
        },
    }
    (OUT / "stage1_results.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved {OUT / 'stage1_results.json'}")
    print(f"saved {OUT / 'benchmark.npz'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
