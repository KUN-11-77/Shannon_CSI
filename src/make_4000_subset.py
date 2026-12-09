#!/usr/bin/env python3
"""Build the 4000-frame 128-D subset from the full-frame cache.

The full extraction walks each log in time order, so the first N windows of a
log are exactly the windows produced by the 4000-frame experiment (N is taken
from the existing 120-D 4000-frame cache).  The first 41 columns are verified
against the teacher cache.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", type=Path,
                        default=BASE / "results/features128_all.npz")
    parser.add_argument("--reference", type=Path,
                        default=BASE / "results/baseline/teacher_extended/features120_4000.npz")
    parser.add_argument("--teacher", type=Path,
                        default=BASE / "results/baseline/teacher_baseline/teacher41.npz")
    parser.add_argument("--output", type=Path,
                        default=BASE / "results/features128_4000.npz")
    args = parser.parse_args()

    with np.load(args.reference, allow_pickle=True) as ref:
        ref_files = ref["files"].astype(str)
        ref_x = ref["x"]
        ref_y = ref["y"]
        counts = {f: int(np.sum(ref_files == f)) for f in np.unique(ref_files)}
    with np.load(args.full, allow_pickle=True) as full:
        full_files = full["files"].astype(str)
        x_parts, y_parts, g_parts = [], [], []
        for name, count in counts.items():
            idx = np.flatnonzero(full_files == name)
            if len(idx) < count:
                raise ValueError(f"full cache has fewer windows than reference for {name}")
            x_parts.append(full["x"][idx[:count]])
            y_parts.append(full["y"][idx[:count]])
            g_parts.append(full["groups"][idx[:count]])
        x = np.vstack(x_parts).astype(np.float32)
        y = np.concatenate(y_parts)
        groups = np.concatenate(g_parts)
    if not np.array_equal(y, ref_y):
        raise AssertionError("label order mismatch")
    if not np.allclose(x[:, :41], ref_x[:, :41], rtol=0, atol=1e-5):
        raise AssertionError("first 41 columns differ from 4000-frame reference")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, x=x, y=y, groups=groups, files=ref_files)
    meta = {"windows": int(len(y)), "features": int(x.shape[1]),
            "files": len(counts), "source": str(args.full),
            "reference": str(args.reference)}
    args.output.with_suffix(".json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
