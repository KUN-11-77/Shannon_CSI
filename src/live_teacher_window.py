#!/usr/bin/env python3
"""Teacher-style green high/low window, driven by the current fusion model.

This reproduces the teacher's `paint_csi_SVM.csi_feature_figure` look:
a thick green line at 0.8 for PERSON and 0.2 for EMPTY, Chinese labels and
the original title.  The classifier behind it is the deployed teacher 41-D
SVM + temporal fusion, not the mismatched 59-D packaged model.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "src"))
sys.path.insert(0, str(BASE / "course_tools/baseline"))
from src.live_compare import FrozenModel, MultiDetector  # noqa: E402
from src.live_fusion import SlowPresence  # noqa: E402
from stage1_teacher_baseline import parse_csi_line  # noqa: E402
from paint_csi_SVM import csi_feature_figure  # noqa: E402
import matplotlib
matplotlib.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", required=True)
    p.add_argument("--baudrate", type=int, default=921600)
    p.add_argument("--bundle", type=Path,
                   default=BASE / "results/final/teacher41_72k.joblib")
    p.add_argument("--no-fusion", action="store_true",
                   help="use the bundle's own state only (no temporal fusion)")
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--max-seconds", type=float, default=0.0)
    args = p.parse_args()
    teacher = FrozenModel("model", args.bundle)
    detector = MultiDetector([teacher], gate=False)
    slow = None if args.no_fusion else SlowPresence()
    out = None
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        out = args.output.open("w", encoding="utf-8")
        out.write("frame,timestamp,value,fast_state,final_state,q90\n")
    import serial
    source = serial.Serial(args.port, args.baudrate, timeout=0.5,
                           dsrdtr=False, rtscts=False)
    fig = csi_feature_figure(x_scale=150, y_scale=1.1)
    started = time.monotonic()
    frames = 0
    last_draw = 0.0
    try:
        while not args.max_seconds or time.monotonic() - started < args.max_seconds:
            line = source.readline()
            if not line:
                continue
            parsed = parse_csi_line(line.decode("utf-8", errors="replace"))
            if parsed is None:
                continue
            result = detector.push_frame(parsed[0], parsed[1])
            if result is None:
                continue
            _, _, value, fast = result[0]
            if slow is not None:
                _, q90 = slow.update(value)
                final = 1 if (fast or slow.on) else 0
            else:
                q90 = 0.0
                final = fast
            frames += 1
            if out:
                out.write(f"{frames},{parsed[1]:.1f},{value:.3f},{fast},{final},{q90:.2f}\n")
            # 25 Hz drawing is enough for the 3 s green trace.
            if time.monotonic() - last_draw >= 0.04:
                fig.reflash_figure(0.8 if final else 0.2)
                last_draw = time.monotonic()
    except KeyboardInterrupt:
        pass
    finally:
        source.close()
        detector.close()
        if out:
            out.close()
        fig.finish_flash()
    print(f"frames={frames}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
