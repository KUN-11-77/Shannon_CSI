#!/usr/bin/env python3
"""Teacher SVM + temporal presence fusion (no calibration, no new features).

Fast path: the teacher 41-D RBF SVM's own hysteresis state.
Slow path: the 90th percentile of the teacher's 0-100 value over the last
10 seconds.  It latches presence for stationary/low-activity people, and is
cleared after 3 seconds of teacher value < 20 so that leaving stays fast.

Why this is safe: it only re-uses the already-deployed teacher model; it adds
no spectral/quality features and no field calibration.  On the live empty
segments the slow path stayed below its threshold.

Example:
    python src/live_fusion.py --port /dev/cu.usbmodem11101 \
        --bundle results/final/teacher41_72k.joblib \
        --output results/live_20261210/fusion.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "src"))
from src.live_compare import FrozenModel, MultiDetector  # noqa: E402
from stage1_teacher_baseline import parse_csi_line  # noqa: E402


class SlowPresence:
    def __init__(self, qwin: int = 500, qthr: float = 50.0,
                 low: float = 20.0, timeout: int = 150):
        self.values = deque(maxlen=qwin)
        self.qthr = qthr
        self.low = low
        self.timeout = timeout
        self.low_count = 0
        self.on = False

    def update(self, value: float) -> tuple[int, float]:
        self.values.append(float(value))
        q90 = float(np.quantile(np.asarray(self.values), 0.9)) if self.values else 0.0
        if q90 >= self.qthr:
            self.on = True
        if value < self.low:
            self.low_count += 1
        else:
            self.low_count = 0
        if self.low_count >= self.timeout:
            self.on = False
        return int(self.on), q90


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", default=None)
    p.add_argument("--log", type=Path, default=None)
    p.add_argument("--baudrate", type=int, default=921600)
    p.add_argument("--bundle", type=Path,
                   default=BASE / "results/final/teacher41_72k.joblib")
    p.add_argument("--qwin", type=int, default=500,
                   help="slow-path window in windows (500 = 10 s at 50 Hz)")
    p.add_argument("--qthr", type=float, default=50.0)
    p.add_argument("--low", type=float, default=20.0)
    p.add_argument("--timeout", type=int, default=150,
                   help="clear slow presence after this many windows below low")
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--max-seconds", type=float, default=0.0)
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--print-every", type=int, default=25)
    args = p.parse_args()
    if args.port is None and args.log is None:
        p.error("give --port or --log")
    teacher = FrozenModel("teacher", args.bundle)
    detector = MultiDetector([teacher], gate=False)
    slow = SlowPresence(args.qwin, args.qthr, args.low, args.timeout)
    if args.log is not None:
        source = args.log.open("r", encoding="utf-8", errors="replace")
        is_serial = False
    else:
        import serial
        source = serial.Serial(args.port, args.baudrate, timeout=0.5,
                               dsrdtr=False, rtscts=False)
        is_serial = True
    out = None
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        out = args.output.open("w", newline="", encoding="utf-8")
        csv.writer(out).writerow(["frame", "timestamp", "value",
                                  "teacher_state", "slow_state", "final_state",
                                  "slow_q90"])
    started = time.monotonic()
    windows = 0
    try:
        while not args.max_seconds or time.monotonic() - started < args.max_seconds:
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
            _, _, val, t_state = result[0]
            s_state, q90 = slow.update(val)
            final = 1 if (t_state or s_state) else 0
            windows += 1
            if out:
                csv.writer(out).writerow([detector.frames, f"{parsed[1]:.1f}",
                                          f"{val:.3f}", t_state, s_state,
                                          final, f"{q90:.2f}"])
            if not args.quiet and windows % max(1, args.print_every) == 0:
                print(f"{time.strftime('%H:%M:%S')} value {val:5.1f} "
                      f"q90 {q90:5.1f} fast {'P' if t_state else '.'} "
                      f"slow {'P' if s_state else '.'} FINAL "
                      f"{'PERSON' if final else ' empty'}", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            source.close()
        except Exception:
            pass
        detector.close()
        if out:
            out.close()
    print(f"frames={detector.frames} windows={windows} "
          f"elapsed={time.monotonic()-started:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
