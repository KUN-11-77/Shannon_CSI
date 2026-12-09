#!/usr/bin/env python3
"""Build 120-D or 128-D features with the course Hampel/window pipeline.

Columns 0:41 are the original teacher features. The remaining columns are
38 mean absolute temporal differences, 38 robust 90-10 spans, and three
summaries. The 128-D option appends eight periodicity/burstiness summaries.
Only windows accepted by the teacher preprocessing are emitted.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np

from stage1_teacher_baseline import (
    BASE, DATASET, DataPreprocess, discover_logs, infer_label,
    parse_csi_line, recording_group,
)


def extended_features(teacher: np.ndarray, window: np.ndarray,
                      feature_count: int) -> np.ndarray:
    scale = np.mean(window, axis=0)
    if np.any(scale <= 0):
        raise ValueError("nonpositive subcarrier mean in accepted window")
    z = window / scale
    difference = np.mean(np.abs(np.diff(z, axis=0)), axis=0)
    span = np.percentile(z, 90, axis=0) - np.percentile(z, 10, axis=0)
    summary = np.array([np.mean(difference), np.std(difference),
                        np.mean(span)], dtype=np.float64)
    base = np.concatenate((teacher, difference, span, summary))
    if feature_count == 120:
        return base.astype(np.float32)
    # Hypothesis: periodic interference concentrates spectral power, whereas
    # intermittent motion produces uneven energy across 20-frame segments.
    centered = z - np.mean(z, axis=0)
    power = np.abs(np.fft.rfft(centered, axis=0))[1:] ** 2
    concentration = np.max(power, axis=0) / np.maximum(
        np.sum(power, axis=0), 1e-12)
    segment_var = np.var(z.reshape(4, 20, 38), axis=1)
    burstiness = np.max(segment_var, axis=0) / np.maximum(
        np.mean(segment_var, axis=0), 1e-12)
    extra = np.array([
        np.median(concentration), np.percentile(concentration, 25),
        np.percentile(concentration, 75), np.std(concentration),
        np.median(burstiness), np.percentile(burstiness, 25),
        np.percentile(burstiness, 75), np.std(burstiness),
    ])
    return np.concatenate((base, extra)).astype(np.float32)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--max-frames", type=int, default=4000,
                        help="0 reads every valid frame")
    parser.add_argument("--max-logs", type=int, default=0)
    parser.add_argument("--feature-count", type=int, choices=(120, 128),
                        default=120)
    parser.add_argument("--output", type=Path,
                        default=BASE / "results/baseline/teacher_extended/features120.npz")
    parser.add_argument("--reference-cache", type=Path, default=None,
                        help="verify first 41 columns and window order")
    args = parser.parse_args()
    logs = discover_logs(args.dataset)
    if args.max_logs:
        logs = logs[:args.max_logs]
    x_parts, y_parts, group_parts, file_parts = [], [], [], []
    for i, path in enumerate(logs, 1):
        dp = DataPreprocess(38, 40, 80)
        features = []
        frames = 0
        try:
            with path.open("r", encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    parsed = parse_csi_line(line)
                    if parsed is None:
                        continue
                    if args.max_frames and frames >= args.max_frames:
                        break
                    frames += 1
                    with contextlib.redirect_stdout(io.StringIO()):
                        teacher = dp.data_preprocess(parsed[0].tolist())
                    if len(teacher) == 0:
                        continue
                    window = np.asarray(dp.sw.history, dtype=np.float64)
                    features.append(extended_features(
                        np.asarray(teacher, dtype=np.float64), window,
                        args.feature_count))
        finally:
            dp.filted_ampl_fd.close()
        if features:
            x_parts.append(np.stack(features))
            y_parts.append(np.full(len(features), infer_label(path), dtype=np.int8))
            group_parts.append(np.full(len(features), recording_group(path),
                                       dtype=object))
            file_parts.append(np.full(len(features), str(path), dtype=object))
        print(f"[{i:02d}/{len(logs):02d}] {path.name}: "
              f"{frames} frames -> {len(features)} windows", flush=True)
    if not x_parts:
        raise RuntimeError("no usable windows")
    x = np.vstack(x_parts)
    y = np.concatenate(y_parts)
    groups = np.concatenate(group_parts)
    files = np.concatenate(file_parts)
    if x.shape[1] != args.feature_count:
        raise AssertionError(f"unexpected feature shape {x.shape}")
    if args.reference_cache:
        with np.load(args.reference_cache, allow_pickle=True) as ref:
            ref_dim = int(ref["x"].shape[1])
            if (ref_dim >= args.feature_count
                    or ref["x"].shape[0] != len(x)
                    or not np.array_equal(ref["y"], y)
                    or not np.array_equal(ref["groups"], groups)
                    or not np.array_equal(ref["files"], files)
                    or not np.allclose(ref["x"], x[:, :ref_dim],
                                       rtol=0, atol=1e-6)):
                raise AssertionError("extended cache does not match teacher 41-D cache")
        print(f"verified: first {ref_dim} columns and window order match reference cache",
              flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, x=x, y=y, groups=groups, files=files)
    meta = {
        "dataset": str(args.dataset.resolve()),
        "logs": len(logs), "max_frames": args.max_frames,
        "windows": len(y), "features": args.feature_count,
        "layout": "teacher41 + temporal_diff38 + robust_span38 + summaries3"
                  + (" + periodicity/burstiness summaries8"
                     if args.feature_count == 128 else ""),
        "reference_cache": str(args.reference_cache) if args.reference_cache else None,
    }
    args.output.with_suffix(".json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
