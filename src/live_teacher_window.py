#!/usr/bin/env python3
"""Teacher-style green high/low CSI presence window.

A thick green line at 0.8 for PERSON and 0.2 for EMPTY, with the same Chinese
labels and title as the course display.  The model is selected with --bundle;
the default is the 124-D low-latency deployment model.  Pass --gate to apply the
periodic-interference gate used by the final scheme.  The 128-D and 132-D bundles are kept
as higher-accuracy references; their extra 160/300-frame spectral blocks make
the exit edge slower.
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
                   default=BASE / "results/final/model124.joblib")
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--max-seconds", type=float, default=0.0)
    p.add_argument("--fullscreen", action="store_true")
    p.add_argument("--gate", action="store_true",
                   help="apply the periodic-interference gate")
    p.add_argument("--enter-count", type=int, default=None,
                   help="override the bundle enter confirmation count")
    p.add_argument("--exit-count", type=int, default=None,
                   help="override the bundle exit confirmation count")
    args = p.parse_args()

    model = FrozenModel("model", args.bundle)
    if args.enter_count is not None:
        model.enter_count = max(1, args.enter_count)
    if args.exit_count is not None:
        model.exit_count = max(1, args.exit_count)
    detector = MultiDetector([model], gate=args.gate)
    out = None
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        out = args.output.open("w", encoding="utf-8")
        out.write("frame,timestamp,value,state\n")

    import serial
    source = serial.Serial(args.port, args.baudrate, timeout=0.5,
                           dsrdtr=False, rtscts=False)
    fig = csi_feature_figure(x_scale=150, y_scale=1.1)
    fig.fig.canvas.draw()
    fig.fig.canvas.flush_events()
    fig.fig.show()
    if args.fullscreen:
        try:
            fig.fig.canvas.manager.full_screen_toggle()
        except Exception as exc:
            print(f"fullscreen toggle failed: {exc}")
    print("window ready", flush=True)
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
            _, _, value, state = result[0]
            frames += 1
            if out:
                out.write(f"{frames},{parsed[1]:.1f},{value:.3f},{state}\n")
            if time.monotonic() - last_draw >= 0.20:
                fig.reflash_figure(0.8 if state else 0.2)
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
