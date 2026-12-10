#!/usr/bin/env python3
"""Event-level evaluation of the teacher SVM with temporal presence fusion.

Fast path: the teacher's own hysteresis state.
Slow path: 90th percentile of the teacher value over the last 10 s; it latches
presence and is cleared after 3 s of teacher value < 20.

The cache is replayed per file in recording order, so the slow path sees a
causal sequence.  This is an event-level check, not a window-accuracy claim.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import joblib
import numpy as np

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "src"))
from src.robust_model import value_of  # noqa: E402


def fuse(values, fast_states, qwin=500, qthr=50.0, low=20.0, timeout=150):
    q = np.empty(len(values), dtype=np.float64)
    for i in range(len(values)):
        lo = max(0, i - qwin + 1)
        q[i] = np.quantile(values[lo:i + 1], 0.9)
    slow = False
    lowc = 0
    out = np.zeros(len(values), dtype=np.int8)
    for i, (v, qq, ts) in enumerate(zip(values, q, fast_states)):
        if qq >= qthr:
            slow = True
        if v < low:
            lowc += 1
        else:
            lowc = 0
        if lowc >= timeout:
            slow = False
        out[i] = 1 if (ts or slow) else 0
    return out, q


def hysteresis(values, enter, exit_, ec, xc):
    above = below = state = 0
    out = np.zeros(len(values), dtype=np.int8)
    for i, v in enumerate(values):
        if v >= enter:
            above += 1
            below = 0
        elif v <= exit_:
            below += 1
            above = 0
        else:
            above = below = 0
        if state == 0 and above >= ec:
            state = 1
        elif state == 1 and below >= xc:
            state = 0
        out[i] = state
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teacher", type=Path,
                   default=BASE / "results/final/teacher41_72k.joblib")
    p.add_argument("--cache", type=Path,
                   default=BASE / "results/features160_all.npz")
    p.add_argument("--windows-per-file", type=int, default=2000)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    bundle = joblib.load(args.teacher)
    model = bundle["model"]
    cal = bundle["calibration"]
    th = bundle["thresholds"]
    hy = bundle["hysteresis"]
    with np.load(args.cache, mmap_mode="r", allow_pickle=True) as data:
        y = data["y"].astype(np.int8)
        files = data["files"].astype(str)
        x = data["x"]
    rows = []
    for name in np.unique(files):
        idx = np.flatnonzero(files == name)
        if len(idx) > args.windows_per_file:
            idx = idx[:args.windows_per_file]
        F = np.asarray(x[idx][:, :41], dtype=np.float32)
        raw = np.asarray(model.decision_function(F), dtype=np.float64)
        v = value_of(raw, cal["center"], cal["scale"])
        fast = hysteresis(v, th["enter"], th["exit"],
                          hy["enter_count"], hy["exit_count"])
        fused, q = fuse(v, fast)
        hours = len(idx) / 50.0 / 3600.0
        label = int(y[idx][0])
        rows.append({
            "file": Path(name).name, "label": label, "windows": int(len(idx)),
            "hours": round(hours, 5),
            "teacher_positive": float(fast.mean()),
            "fused_positive": float(fused.mean()),
            "teacher_rises": int(np.sum(np.diff(fast) == 1)),
            "fused_rises": int(np.sum(np.diff(fused) == 1)),
            "teacher_rises_per_hour": round(float(np.sum(np.diff(fast) == 1)) / max(hours, 1e-9), 2),
            "fused_rises_per_hour": round(float(np.sum(np.diff(fused) == 1)) / max(hours, 1e-9), 2),
            "median_value": round(float(np.median(v)), 2),
            "q90_max": round(float(q.max()), 2),
        })
    empty = [r for r in rows if r["label"] == 0]
    person = [r for r in rows if r["label"] == 1]
    summary = {
        "empty_hours": round(sum(r["hours"] for r in empty), 4),
        "empty_files": len(empty),
        "empty_teacher_rises_per_hour": round(sum(r["teacher_rises"] for r in empty) /
                                               max(sum(r["hours"] for r in empty), 1e-9), 2),
        "empty_fused_rises_per_hour": round(sum(r["fused_rises"] for r in empty) /
                                             max(sum(r["hours"] for r in empty), 1e-9), 2),
        "empty_teacher_positive": round(float(np.mean([r["teacher_positive"] for r in empty])), 4),
        "empty_fused_positive": round(float(np.mean([r["fused_positive"] for r in empty])), 4),
        "person_files": len(person),
        "person_teacher_positive": round(float(np.mean([r["teacher_positive"] for r in person])), 4),
        "person_fused_positive": round(float(np.mean([r["fused_positive"] for r in person])), 4),
        "person_files_detected_teacher": int(sum(r["teacher_positive"] > 0.5 for r in person)),
        "person_files_detected_fused": int(sum(r["fused_positive"] > 0.5 for r in person)),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"summary": summary, "files": rows},
                                      ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
