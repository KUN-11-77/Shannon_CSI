#!/usr/bin/env python3
"""Timed live blind test for the teacher and robust SVM on one CSI stream.

The operator follows prompts (empty / walk / sit / empty).  Every predicted
window is tagged with the current phase label, so the CSV can be scored later
without trusting memory.  No thresholds are changed during the test.

Example:
    python src/live_blind_test.py --port /dev/cu.usbmodem11101 \
        --teacher results/final/teacher41_72k.joblib \
        --aux results/final/model_varspan_linear.joblib \
        --output results/live_20261210/blind_test.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "src"))
from src.live_compare import FrozenModel, MultiDetector  # noqa: E402
from src.live_fusion import SlowPresence  # noqa: E402
from stage1_teacher_baseline import parse_csi_line  # noqa: E402


def parse_phases(spec: str):
    phases = []
    for part in spec.split(","):
        name, _, seconds = part.partition(":")
        if not name or not seconds:
            raise ValueError("phase format must be name:seconds")
        phases.append((name, float(seconds)))
    return phases


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", default=None)
    p.add_argument("--log", type=Path, default=None)
    p.add_argument("--baudrate", type=int, default=921600)
    p.add_argument("--teacher", type=Path,
                   default=BASE / "results/final/teacher41_72k.joblib")
    p.add_argument("--aux", type=Path,
                   default=BASE / "results/final/model_varspan_linear.joblib")
    p.add_argument("--phases", default="empty:60,walk:60,sit:60,empty:60",
                   help="comma-separated name:seconds; label empty for empty phases")
    p.add_argument("--countdown", type=float, default=5.0)
    p.add_argument("--settle", type=float, default=3.0,
                   help="seconds between phases; frames are fed to the pipeline but not scored")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--no-fusion", action="store_true",
                   help="do not compute the 10 s temporal fusion state")
    args = p.parse_args()
    if args.port is None and args.log is None:
        p.error("give --port or --log")
    phases = parse_phases(args.phases)
    teacher = FrozenModel("teacher", args.teacher)
    aux = FrozenModel("aux", args.aux)
    detector = MultiDetector([teacher, aux], gate=False)
    slow = SlowPresence()
    if args.log is not None:
        source = args.log.open("r", encoding="utf-8", errors="replace")
        is_serial = False
    else:
        import serial
        source = serial.Serial(args.port, args.baudrate, timeout=0.5,
                               dsrdtr=False, rtscts=False)
        is_serial = True
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out = args.output.open("w", newline="", encoding="utf-8")
    writer = csv.writer(out)
    writer.writerow(["phase", "label", "frame", "elapsed_s",
                     "teacher_value", "teacher_state",
                     "aux_value", "aux_state",
                     "fusion_state", "slow_q90"])
    print("盲测协议：", ", ".join(f"{n}:{s:.0f}s" for n, s in phases), flush=True)
    print("空房阶段请所有人离开；walk 阶段请正常走动；sit 阶段请坐下保持轻微活动。",
          flush=True)
    records = []
    started = time.monotonic()
    try:
        for phase, seconds in phases:
            label = 0 if phase.lower().startswith("empty") else 1
            print(f"\n=== {phase} ({seconds:.0f}s, label={label}) ===", flush=True)
            for remaining in range(int(args.countdown), 0, -1):
                print(f"  {remaining}...", flush=True)
                time.sleep(1.0)
            phase_start = time.monotonic()
            phase_end = phase_start + seconds
            while time.monotonic() < phase_end:
                line = source.readline()
                if not line:
                    if not is_serial:
                        break
                    continue
                if isinstance(line, bytes):
                    line = line.decode("utf-8", errors="replace")
                parsed = parse_csi_line(line)
                if parsed is None:
                    continue
                result = detector.push_frame(parsed[0], parsed[1])
                if result is None:
                    continue
                elapsed = time.monotonic() - phase_start
                vals = {name: (val, state) for name, raw, val, state in result}
                t_val, t_state = vals["teacher"]
                a_val, a_state = vals["aux"]
                s_state, q90 = slow.update(t_val)
                fusion = 1 if (t_state or s_state) else 0
                writer.writerow([phase, label, detector.frames,
                                 f"{elapsed:.3f}", f"{t_val:.3f}", t_state,
                                 f"{a_val:.3f}", a_state, fusion, f"{q90:.2f}"])
                records.append((phase, label, elapsed, t_val, t_state,
                                a_val, a_state, fusion, q90))
            print(f"  {phase} 完成，累计 {len(records)} 个窗口", flush=True)
            if args.settle > 0 and (phase, seconds) != phases[-1]:
                print(f"  过渡 {args.settle:.0f}s（不记分，让状态回落）", flush=True)
                settle_end = time.monotonic() + args.settle
                while time.monotonic() < settle_end:
                    line = source.readline()
                    if not line:
                        if not is_serial:
                            break
                        continue
                    if isinstance(line, bytes):
                        line = line.decode("utf-8", errors="replace")
                    parsed = parse_csi_line(line)
                    if parsed is not None:
                        detector.push_frame(parsed[0], parsed[1])
    except KeyboardInterrupt:
        print("\n中断，保存已完成部分", flush=True)
    finally:
        try:
            source.close()
        except Exception:
            pass
        detector.close()
        out.close()

    # Score: empty phases -> false-positive fraction / rises per hour;
    # person phases -> detection fraction.
    print("\n=== 盲测结果 ===", flush=True)
    groups = defaultdict(list)
    for rec in records:
        groups[rec[0]].append(rec)
    for phase, rows in groups.items():
        label = rows[0][1]
        hours = max(rows[-1][2], 1e-9) / 3600.0
        for model, vi, si in (("teacher", 3, 4), ("aux", 5, 6), ("fusion", 7, 7)):
            states = np.asarray([r[si] for r in rows], dtype=int)
            if model == "fusion":
                values = np.asarray([r[3] for r in rows], dtype=float)
            else:
                values = np.asarray([r[vi] for r in rows], dtype=float)
            rises = int(np.sum(np.diff(states) == 1))
            if label == 0:
                print(f"{phase:8s} {model:7s} 空房误报窗口 {states.mean()*100:5.1f}% "
                      f"状态上升 {rises:2d} ({rises/max(hours,1e-9):6.1f}/h) "
                      f"value中位 {np.median(values):5.1f}", flush=True)
            else:
                print(f"{phase:8s} {model:7s} 有人检出窗口 {states.mean()*100:5.1f}% "
                      f"value中位 {np.median(values):5.1f}", flush=True)
    print(f"\nCSV: {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
