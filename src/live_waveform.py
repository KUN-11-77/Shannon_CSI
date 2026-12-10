#!/usr/bin/env python3
"""Live CSI amplitude waveform from an ESP32-C5 serial port.

The plot keeps the last ``--window-seconds`` of valid CSI frames and draws a
few subcarriers.  With ``--bundle`` the same detector used by
``live_presence.py`` runs in parallel, so the title also shows the 0-100
presence value and the hysteresis state.

Examples
--------
python src/live_waveform.py --port /dev/tty.usbserial-XXXX --baudrate 921600
python src/live_waveform.py --port /dev/tty.usbserial-XXXX \
    --bundle results/final/model132.joblib
python src/live_waveform.py --log "../数据集/.../公寓场景/xxx.txt"
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "src"))
from csi_baseline import parse_csi_line  # noqa: E402

DEFAULT_SUBCARRIERS = "1,5,9,13,17,21"
FS = 50.0


def open_source(args):
    if args.log is not None:
        return Path(args.log).open("r", encoding="utf-8", errors="replace")
    import serial
    return serial.Serial(args.port, args.baudrate, timeout=0.5)


def read_line(source, is_serial: bool) -> str:
    if is_serial:
        return source.readline().decode("utf-8", errors="replace")
    line = source.readline()
    if line == "":
        raise EOFError
    return line


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list-ports", action="store_true",
                        help="print serial ports and exit")
    parser.add_argument("--port", default=None)
    parser.add_argument("--log", type=Path, default=None)
    parser.add_argument("--baudrate", type=int, default=921600)
    parser.add_argument("--subcarriers", default=DEFAULT_SUBCARRIERS,
                        help="comma-separated indices in 0..37")
    parser.add_argument("--window-seconds", type=float, default=10.0)
    parser.add_argument("--bundle", type=Path, default=None)
    parser.add_argument("--mode", choices=("balanced", "sensitive"),
                        default="balanced")
    parser.add_argument("--max-seconds", type=float, default=0.0)
    parser.add_argument("--no-gate", action="store_true")
    parser.add_argument("--calibration", type=Path, default=None,
                        help="local calibration JSON from src/calibrate_live.py")
    parser.add_argument("--fusion", action="store_true",
                        help="show teacher+slow temporal fusion state")
    parser.add_argument("--level", action="store_true",
                        help="plot a green high/low state level instead of subcarrier amplitudes")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="log replay speed; 1.0 is real time")
    parser.add_argument("--save", type=Path, default=None,
                        help="save the last plot as PNG/PDF")
    args = parser.parse_args()
    if args.list_ports:
        from serial.tools import list_ports
        for item in list_ports.comports():
            print(f"{item.device}\t{item.description}")
        return 0
    if args.port is None and args.log is None:
        parser.error("give --port or --log")

    indices = [int(x) for x in args.subcarriers.split(",") if x.strip()]
    if any(i < 0 or i > 37 for i in indices):
        parser.error("subcarrier indices must be in 0..37")

    detector = None
    slow = None
    if args.bundle is not None:
        from live_presence import Detector
        detector = Detector(args.bundle, args.mode, gate=not args.no_gate,
                            calibration=args.calibration)
        if args.fusion:
            from live_fusion import SlowPresence
            slow = SlowPresence()

    max_frames = int(args.window_seconds * FS)
    history = deque(maxlen=max_frames)
    times = deque(maxlen=max_frames)
    state_hist = deque(maxlen=max_frames)
    value_hist = deque(maxlen=max_frames)
    started = time.time()
    frames = 0
    value = 0.0
    state = 0
    slow_state = 0
    final_state = 0
    q90 = 0.0

    plt.ion()
    fig, ax = plt.subplots(figsize=(9.0, 4.6))
    lines = []
    level_line = None
    if args.level:
        level_line, = ax.step([], [], where="post", color="#18a558",
                              linewidth=2.4)
        ax.set_ylabel("state")
        ax.set_ylim(-0.2, 1.2)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["EMPTY", "PERSON"])
        ax.set_xlabel("time (s)")
        ax.grid(alpha=0.25)
    else:
        for index in indices:
            line, = ax.plot([], [], linewidth=1.2, label=f"subcarrier {index}")
            lines.append(line)
        ax.set_xlabel("time (s)")
        ax.set_ylabel("CSI amplitude")
        ax.set_ylim(0, 40)
        ax.grid(alpha=0.25)
        ax.legend(loc="upper right", fontsize=8, ncol=2)
    fig.tight_layout()

    source = open_source(args)
    is_serial = args.port is not None
    last_draw = 0.0
    try:
        while True:
            if args.max_seconds and time.time() - started >= args.max_seconds:
                break
            line = read_line(source, is_serial)
            if not line:
                continue
            parsed = parse_csi_line(line)
            if parsed is None:
                continue
            amplitudes, _ = parsed
            frames += 1
            now = frames / FS
            history.append(amplitudes)
            times.append(now)

            if detector is not None:
                result = detector.push_frame(amplitudes, 0.0)
                if result is not None:
                    _, value, state = result
                    if slow is not None:
                        slow_state, q90 = slow.update(value)
                        final_state = 1 if (state or slow_state) else 0
            state_hist.append(final_state if slow is not None else state)
            value_hist.append(value)

            if not is_serial:
                time.sleep(1.0 / FS / max(args.speed, 1e-6))

            if time.time() - last_draw < 0.1:
                continue
            last_draw = time.time()

            data = np.asarray(history)
            x = np.asarray(times)
            if args.level:
                y = np.asarray(state_hist)
                level_line.set_data(x, y)
                ax.set_xlim(max(0.0, x[-1] - args.window_seconds),
                            max(args.window_seconds, x[-1]))
                if detector is None:
                    ax.set_title(f"state, {len(data)} frames")
                else:
                    label = "PERSON" if (final_state if slow is not None else state) else "EMPTY"
                    ax.set_title(
                        f"value={value:.1f}, q90={q90:.1f}, "
                        f"fast={'P' if state else '-'}, state={label}")
            else:
                for line_obj, index in zip(lines, indices):
                    line_obj.set_data(x, data[:, index])
                ax.set_xlim(max(0.0, x[-1] - args.window_seconds), max(args.window_seconds, x[-1]))
                ax.set_ylim(bottom=0.0)
                if detector is None:
                    ax.set_title(f"CSI amplitude, {len(data)} frames")
                else:
                    if slow is None:
                        label = "PERSON" if state else "EMPTY"
                        ax.set_title(f"CSI amplitude, value={value:.1f}, state={label}")
                    else:
                        label = "PERSON" if final_state else "EMPTY"
                        ax.set_title(
                            f"CSI amplitude, value={value:.1f}, q90={q90:.1f}, "
                            f"fast={'P' if state else '-'}, fusion={label}")
            fig.canvas.draw_idle()
            plt.pause(0.001)
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        try:
            source.close()
        except Exception:
            pass
        if detector is not None:
            detector.close()
        plt.ioff()
        if args.save is not None:
            args.save.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(args.save, dpi=160)
            print(f"saved {args.save}")
        print(f"frames={frames}, elapsed={time.time() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
