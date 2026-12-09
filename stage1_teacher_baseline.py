#!/usr/bin/env python3
"""Reproduce the teacher's original SVM baseline on the full labelled dataset.

The teacher's `process_all_logs__24G_len228.py` only accepts filenames that
contain ``exist`` / ``none`` and only reads one flat directory.  This adapter
keeps the teacher's preprocessing and feature extraction unchanged:

    course_dir/csi_data_preprocess_class.py
      -> DataPreprocess(38, 40, 80)
      -> Hampel(40, 2.5 sigma) + 80-frame window + mean normalization
      -> 38 per-subcarrier variances + 3 global statistics = 41 dims

It only replaces the file discovery/labelling so that the Chinese-named
dataset logs can be processed.  The SVM is still RBF, C=32, gamma=2, trained
with the teacher's random 80/20 split; the grouped 5-fold result is printed
for comparison.

Examples
--------
Quick smoke test (4 logs, 3000 frames each):
    python reproduce_teacher_baseline.py --max-logs 4 --max-frames 3000

Full reproduction (all 59 logs, every frame; slow):
    python reproduce_teacher_baseline.py

Reuse an existing feature cache:
    python reproduce_teacher_baseline.py --reuse
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.svm import SVC

BASE = Path(__file__).resolve().parent
_LOCAL_TOOLS = BASE / "course_tools"
COURSE_DIR = (
    _LOCAL_TOOLS
    if (_LOCAL_TOOLS / "csi_data_preprocess_class.py").exists()
    else (
        BASE.parent
        / "操作说明"
        / "wifi感知实践操作"
        / "3. 特征提取和模型训练"
        / "SVM模型"
        / "从采集的日志数据提取出SVM数据集__脚本工具"
    )
)
sys.path.insert(0, str(COURSE_DIR))
from csi_data_preprocess_class import DataPreprocess  # noqa: E402

from csi_baseline import infer_label, parse_csi_line, recording_group  # noqa: E402

DATASET = Path(os.environ.get(
    "CSI_DATASET", str(BASE.parent / "数据集/发出给高校学生")))
CACHE = BASE / "results/baseline/teacher_baseline/teacher41.npz"
OUTPUT = BASE / "results/baseline/teacher_baseline/teacher_baseline_result.json"


def discover_logs(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*.txt") if infer_label(p) is not None)


def build_cache(dataset: Path, cache: Path, max_logs: int, max_frames: int,
                stride: int, quiet: bool) -> dict:
    logs = discover_logs(dataset)
    if max_logs:
        logs = logs[:max_logs]
    x_parts, y_parts, group_parts, file_parts = [], [], [], []
    for index, path in enumerate(logs, start=1):
        label = infer_label(path)
        group = recording_group(path)
        dp = DataPreprocess(38, 40, 80)
        features = []
        frames = 0
        for line in path.open("r", encoding="utf-8", errors="replace"):
            parsed = parse_csi_line(line)
            if parsed is None:
                continue
            frames += 1
            if stride > 1 and frames % stride != 0:
                continue
            if max_frames and frames > max_frames:
                break
            if quiet:
                with contextlib.redirect_stdout(io.StringIO()):
                    feat = dp.data_preprocess(parsed[0].tolist())
            else:
                feat = dp.data_preprocess(parsed[0].tolist())
            if len(feat) == 0:
                continue
            features.append(np.asarray(feat, dtype=np.float32))
        if features:
            x_parts.append(np.asarray(features))
            y_parts.append(np.full(len(features), label, dtype=np.int8))
            group_parts.append(np.full(len(features), group, dtype=object))
            file_parts.append(np.full(len(features), str(path), dtype=object))
        print(f"[{index:02d}/{len(logs):02d}] {path.name}: "
              f"{frames} frames -> {len(features)} features", flush=True)
    x = np.vstack(x_parts)
    y = np.concatenate(y_parts)
    groups = np.concatenate(group_parts)
    files = np.concatenate(file_parts)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, x=x, y=y, groups=groups, files=files)
    return {"x": x, "y": y, "groups": groups, "files": files}


def svm_train_predict(x_train, y_train, x_test, y_test, mode: str):
    """Use the teacher's libsvm C=32/gamma=2 if available, else sklearn."""
    if mode == "libsvm":
        try:
            from libsvm.svmutil import svm_predict, svm_train
        except ImportError:
            mode = "sklearn"
        else:
            model = svm_train(y_train.tolist(), x_train.tolist(), "-t 2 -c 32 -g 2 -q")
            labels, p_acc, _ = svm_predict(y_test.tolist(), x_test.tolist(), model, "-q")
            return np.asarray(labels, dtype=int), float(p_acc[0]) / 100.0, "libsvm"
    model = SVC(C=32.0, gamma=2.0, kernel="rbf", random_state=42)
    model.fit(x_train, y_train)
    prediction = (model.decision_function(x_test) >= 0.0).astype(int)
    return prediction, float(accuracy_score(y_test, prediction)), "sklearn"


def capped_indices(indices: np.ndarray, y: np.ndarray, cap: int,
                   seed: int = 42) -> np.ndarray:
    """Stratified subsample of *training* indices; test folds stay untouched."""
    if cap <= 0 or len(indices) <= cap:
        return indices
    rng = np.random.default_rng(seed)
    chosen = []
    for label in np.unique(y[indices]):
        class_idx = indices[y[indices] == label]
        share = max(1, int(round(cap * len(class_idx) / len(indices))))
        chosen.append(rng.choice(class_idx, size=min(share, len(class_idx)),
                                 replace=False))
    return np.sort(np.concatenate(chosen))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--reuse", action="store_true", help="reuse feature cache")
    parser.add_argument("--max-logs", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--stride", type=int, default=1,
                        help="1 = teacher's every-frame; >1 = faster subsampling")
    parser.add_argument("--mode", choices=["libsvm", "sklearn"], default="libsvm")
    parser.add_argument("--train-cap", type=int, default=0,
                        help="max stratified training windows per fit; 0 = all")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    if args.reuse and args.cache.exists():
        data = np.load(args.cache, allow_pickle=True)
        x, y, groups = data["x"], data["y"].astype(int), data["groups"]
        print(f"loaded cache {args.cache}: {x.shape}")
    else:
        data = build_cache(args.dataset, args.cache, args.max_logs,
                           args.max_frames, args.stride, args.quiet)
        x, y, groups = data["x"], data["y"].astype(int), data["groups"]
        print(f"built cache {args.cache}: {x.shape}")

    # Teacher protocol: random 80/20, one split.
    train_index, test_index = train_test_split(
        np.arange(len(y)), test_size=0.2, random_state=42
    )
    train_index = capped_indices(train_index, y, args.train_cap)
    if args.train_cap and len(train_index) < int(0.8 * len(y)):
        print(f"training cap: {len(train_index)} windows (stratified)", flush=True)
    prediction, accuracy, used = svm_train_predict(
        x[train_index], y[train_index], x[test_index], y[test_index], args.mode
    )
    random_ba = float(balanced_accuracy_score(y[test_index], prediction))
    print(f"teacher protocol (random 8:2, seed=42, {used}): "
          f"acc={accuracy:.4f}, BA={random_ba:.4f}")

    # Grouped 5-fold, for comparison.
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    truth, pred = [], []
    for train_idx, test_idx in splitter.split(np.zeros(len(y)), y, groups):
        if len(np.unique(y[train_idx])) < 2 or len(np.unique(y[test_idx])) < 2:
            continue
        train_idx = capped_indices(train_idx, y, args.train_cap)
        prediction, _, _ = svm_train_predict(
            x[train_idx], y[train_idx], x[test_idx], y[test_idx], args.mode
        )
        truth.append(y[test_idx])
        pred.append(prediction)
    if truth:
        truth = np.concatenate(truth)
        pred = np.concatenate(pred)
        grouped_acc = float(accuracy_score(truth, pred))
        grouped_ba = float(balanced_accuracy_score(truth, pred))
    else:
        grouped_acc = grouped_ba = None
    if grouped_acc is None:
        print("grouped 5-fold: skipped (a fold had a single class; use more logs)")
    else:
        print(f"grouped 5-fold ({used}): acc={grouped_acc:.4f}, BA={grouped_ba:.4f}")

    result = {
        "features": list(x.shape),
        "labels": int(len(y)),
        "groups": int(len(np.unique(groups))),
        "protocol_random_8_2": {
            "accuracy": accuracy,
            "balanced_accuracy": random_ba,
            "seed": 42,
        },
        "protocol_grouped_5fold": {
            "accuracy": grouped_acc,
            "balanced_accuracy": grouped_ba,
        },
        "svm": "RBF C=32 gamma=2",
        "preprocessing": "Hampel(40,2.5) + 80-frame + mean normalization",
        "features_note": "38 variance + 3 global stats = 41 dims",
        "backend": used,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
