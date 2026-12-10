#!/usr/bin/env python3
"""Calibrate the 0-100 mapping and dual thresholds on a local room.

The model weights are fixed.  This script only re-estimates the score center,
scale, enter threshold and exit threshold from a short empty/person recording,
which is usually enough when a trained model meets a new room or a new board.

Typical use
-----------
python src/calibrate_live.py --bundle results/final/model128.joblib \
    --port COM15 --empty-seconds 60 --person-seconds 60 \
    --output results/final/calibration_local.json

Then:
python src/live_presence.py --bundle results/final/model128.joblib \
    --calibration results/final/calibration_local.json --port COM15
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "src"))
from stage1_teacher_baseline import parse_csi_line  # noqa: E402
from src.live_presence import Detector  # noqa: E402


def read_serial(port: str, baud: int):
    import serial
    return serial.Serial(port, baud, timeout=0.5)


def collect(source, detector: Detector, seconds: float, is_serial: bool) -> tuple[list, list]:
    raw, values = [], []
    started = time.time()
    while time.time() - started < seconds:
        line = source.readline()
        if is_serial:
            line = line.decode("utf-8", errors="replace")
        if not line:
            continue
        parsed = parse_csi_line(line)
        if parsed is None:
            continue
        amplitudes, rssi = parsed
        result = detector.push_frame(amplitudes, rssi)
        if result is None:
            continue
        score, value, _ = result
        raw.append(float(score))
        values.append(float(value))
    return raw, values


def collect_log(path: Path, detector: Detector) -> tuple[list, list]:
    raw, values = [], []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            parsed = parse_csi_line(line)
            if parsed is None:
                continue
            amplitudes, rssi = parsed
            result = detector.push_frame(amplitudes, rssi)
            if result is None:
                continue
            score, value, _ = result
            raw.append(float(score))
            values.append(float(value))
    return raw, values


def value_of(raw: np.ndarray, center: float, scale: float) -> np.ndarray:
    z = np.clip((raw - center) / max(scale, 1e-9), -40.0, 40.0)
    return 100.0 / (1.0 + np.exp(-z))


def choose_thresholds(empty: np.ndarray, person: np.ndarray) -> tuple[float, float, bool]:
    e_hi = float(np.quantile(empty, 0.99))
    p_lo = float(np.quantile(person, 0.01))
    separated = p_lo > e_hi
    if separated:
        exit_thr = e_hi + 0.25 * (p_lo - e_hi)
        enter_thr = e_hi + 0.75 * (p_lo - e_hi)
    else:
        # Distributions overlap: fall back to the midpoint of the two medians.
        exit_thr = float(np.quantile(empty, 0.90))
        enter_thr = float(np.quantile(person, 0.10))
        if enter_thr <= exit_thr:
            enter_thr = exit_thr + 5.0
    return float(exit_thr), float(enter_thr), separated


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path,
                        default=BASE / "results/final/calibration_local.json")
    parser.add_argument("--port", default=None)
    parser.add_argument("--baudrate", type=int, default=921600)
    parser.add_argument("--empty-log", type=Path, default=None)
    parser.add_argument("--person-log", type=Path, default=None)
    parser.add_argument("--empty-seconds", type=float, default=60.0)
    parser.add_argument("--person-seconds", type=float, default=60.0)
    parser.add_argument("--enter-count", type=int, default=8)
    parser.add_argument("--exit-count", type=int, default=15)
    args = parser.parse_args()

    if args.port is None and (args.empty_log is None or args.person_log is None):
        parser.error("give --port, or both --empty-log and --person-log")

    detector = Detector(args.bundle, mode="balanced", gate=False)
    detector.stride = 1

    if args.empty_log is not None:
        print(f"reading empty log: {args.empty_log}")
        empty_raw, _ = collect_log(args.empty_log, detector)
        # Each recording starts with an independent 80-frame window.  Carrying
        # the empty-room history into the person log contaminates both labels.
        detector.close()
        detector.reset()
        print(f"reading person log: {args.person_log}")
        person_raw, _ = collect_log(args.person_log, detector)
    else:
        source = read_serial(args.port, args.baudrate)
        is_serial = True
        try:
            print(f"请离开房间，保持安静。{args.empty_seconds:.0f} 秒空房采集开始……")
            empty_raw, _ = collect(source, detector, args.empty_seconds, is_serial)
            print(f"空房采集完成，共 {len(empty_raw)} 个窗口。")
            print(f"请进入房间并保持轻微活动。{args.person_seconds:.0f} 秒有人采集开始……")
            person_raw, _ = collect(source, detector, args.person_seconds, is_serial)
            print(f"有人采集完成，共 {len(person_raw)} 个窗口。")
        finally:
            source.close()

    empty_raw = np.asarray(empty_raw, dtype=np.float64)
    person_raw = np.asarray(person_raw, dtype=np.float64)
    if len(empty_raw) < 20 or len(person_raw) < 20:
        raise SystemExit("有效窗口太少：空房/有人各至少需要 20 个窗口")

    m0 = float(np.median(empty_raw))
    m1 = float(np.median(person_raw))
    center = 0.5 * (m0 + m1)
    scale = max((m1 - m0) / 4.0, 1e-6)
    empty_values = value_of(empty_raw, center, scale)
    person_values = value_of(person_raw, center, scale)
    exit_thr, enter_thr, separated = choose_thresholds(empty_values, person_values)

    result = {
        "bundle": str(args.bundle.resolve()),
        "center": center,
        "scale": scale,
        "thresholds": {"enter": enter_thr, "exit": exit_thr},
        "hysteresis": {"enter_count": args.enter_count,
                       "exit_count": args.exit_count},
        "empty": {
            "windows": int(len(empty_raw)),
            "raw_median": m0,
            "value_p50": float(np.median(empty_values)),
            "value_p99": float(np.quantile(empty_values, 0.99)),
        },
        "person": {
            "windows": int(len(person_raw)),
            "raw_median": m1,
            "value_p01": float(np.quantile(person_values, 0.01)),
            "value_p50": float(np.median(person_values)),
        },
        "separated": bool(separated),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=1),
                           encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=1))
    if not separated:
        print("警告：空房和有人分数有重叠，阈值只能折中；建议补采数据或重训模型。")
    else:
        print(f"校准完成：enter={enter_thr:.1f}, exit={exit_thr:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
