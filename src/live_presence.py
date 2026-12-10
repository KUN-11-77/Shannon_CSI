#!/usr/bin/env python3
"""Offline replay and serial live demo for the presence detector.

Both modes call exactly the same pipeline as training:

    parse CSI -> course DataPreprocess (Hampel + jump + 80-frame window)
    -> extended features -> StandardScaler + classifier
    -> calibration to 0-100 -> dual-threshold hysteresis

The bundle is a joblib dict produced by ``src/train_final.py``.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from build_teacher_extended_features import DataPreprocess, extended_features  # noqa: E402
from stage1_teacher_baseline import parse_csi_line  # noqa: E402
from src.extract_extra import e1_features, e2a_features, e2b_features  # noqa: E402
from src.periodic_gate import gate_features, is_periodic_interference  # noqa: E402


class Detector:
    def __init__(self, bundle_path: Path, mode: str = "balanced", gate: bool = True,
                 calibration: Path | None = None):
        import joblib
        self.bundle = joblib.load(bundle_path)
        mode_cfg = self.bundle.get("modes", {}).get(mode)
        if mode_cfg:
            self.bundle["thresholds"] = mode_cfg["thresholds"]
            self.bundle["hysteresis"] = mode_cfg["hysteresis"]
        self.model = self.bundle["model"]
        self.feature_count = int(self.bundle.get("feature_count", 120))
        layout = self.bundle.get("feature_layout")
        self.columns = None
        if layout:
            self.columns = [tuple(int(v) for v in part.split(":"))
                            for part in layout.split(",")]
        self.window_size = int(self.bundle.get("window_size", 80))
        self.gate_enabled = bool(gate and self.columns)
        cal = self.bundle.get("calibration", {})
        self.center = float(cal.get("center", 0.0))
        self.scale = float(cal.get("scale", 1.0))
        th = self.bundle.get("thresholds", {})
        self.enter_thr = float(th.get("enter", 60.0))
        self.exit_thr = float(th.get("exit", 40.0))
        hy = self.bundle.get("hysteresis", {})
        self.enter_count = int(hy.get("enter_count", 3))
        self.exit_count = int(hy.get("exit_count", 5))
        if calibration is not None:
            local = json.loads(Path(calibration).read_text(encoding="utf-8"))
            self.center = float(local["center"])
            self.scale = max(float(local["scale"]), 1e-9)
            th = local.get("thresholds", {})
            self.enter_thr = float(th.get("enter", self.enter_thr))
            self.exit_thr = float(th.get("exit", self.exit_thr))
            hy = local.get("hysteresis", {})
            self.enter_count = int(hy.get("enter_count", self.enter_count))
            self.exit_count = int(hy.get("exit_count", self.exit_count))
        self.stride = 1
        self.reset()

    def reset(self):
        self.dp = DataPreprocess(38, 40, self.window_size)
        # The course preprocessor opens a debug CSV on every construction.
        # Live inference must not fill the working directory with CSI dumps.
        self.dp.filted_ampl_fd.close()
        self.dp.filted_ampl_fd = open(os.devnull, "w")
        self.frames = 0
        self.above = 0
        self.below = 0
        self.state = 0
        self.rssi_hist = deque(maxlen=80)
        self.long_hist = None
        self.last_feature = None
        self.window_count = 0
        self.gate_flags = deque(maxlen=30)
        self.gate_on = False

    def close(self):
        self.dp.filted_ampl_fd.close()

    def value(self, score: float) -> float:
        z = (float(score) - self.center) / max(self.scale, 1e-9)
        z = max(-40.0, min(40.0, z))
        return float(100.0 / (1.0 + math.exp(-z)))

    def push_frame(self, amplitudes, rssi: float = 0.0) -> tuple[float, float, int] | None:
        """Feed one valid 38-dim amplitude frame; return (raw, value, state)."""
        self.frames += 1
        self.rssi_hist.append(float(rssi))
        teacher = self.dp.data_preprocess(np.asarray(amplitudes, dtype=np.float64).tolist())
        window = np.asarray(self.dp.sw.history, dtype=np.float64)
        if len(window) == self.window_size:
            if self.long_hist is None:
                self.long_hist = deque((row.copy() for row in window), maxlen=1200)
            else:
                self.long_hist.append(window[-1].copy())
        if len(teacher) == 0:
            return None
        self.window_count += 1
        # Match the offline gate protocol: update once every 10 *detection*
        # windows, so 30 flags cover 300 windows at any replay stride.
        gate_period = 10 * max(1, self.stride)
        if (self.gate_enabled and self.long_hist is not None
                and len(self.long_hist) >= 1200
                and self.window_count % gate_period == 0):
            feats = gate_features(np.asarray(self.long_hist, dtype=np.float64))
            self.gate_flags.append(1.0 if is_periodic_interference(feats) else 0.0)
            self.gate_on = (sum(self.gate_flags) / len(self.gate_flags)) > 0.5
        if self.frames % max(1, self.stride) != 0:
            return None
        base_count = 128 if self.columns else self.feature_count
        try:
            feat = extended_features(np.asarray(teacher, dtype=np.float64), window,
                                     base_count).astype(np.float32)
            if self.columns:
                extra = np.array(
                    e1_features(window, np.asarray(self.rssi_hist, dtype=np.float64))
                    + e2a_features(window)
                    + e2b_features(np.asarray(self.long_hist, dtype=np.float64)),
                    dtype=np.float32)
                full = np.concatenate((feat, extra))
                feat = np.concatenate([full[a:b] for a, b in self.columns])
        except (ValueError, FloatingPointError):
            # NLOS / weak frames can make a subcarrier mean nonpositive.
            return None
        self.last_feature = feat
        raw = float(self.model.decision_function(feat.reshape(1, -1))[0])
        val = self.value(raw)
        if self.gate_on:
            val = 0.0
        if val >= self.enter_thr:
            self.above += 1
            self.below = 0
        elif val <= self.exit_thr:
            self.below += 1
            self.above = 0
        else:
            self.above = 0
            self.below = 0
        if self.state == 0 and self.above >= self.enter_count:
            self.state = 1
        elif self.state == 1 and self.below >= self.exit_count:
            self.state = 0
        return raw, val, self.state


def replay(args) -> int:
    detector = Detector(args.bundle, args.mode, gate=not args.no_gate,
                            calibration=args.calibration)
    detector.stride = max(1, args.stride)
    rows = []
    started = time.perf_counter()
    path = Path(args.log)
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            parsed = parse_csi_line(line)
            if parsed is None:
                continue
            result = detector.push_frame(parsed[0], parsed[1])
            if result is None:
                continue
            raw, val, state = result
            rows.append((detector.frames, parsed[1], raw, val, state))
            if args.max_seconds and detector.frames >= args.max_seconds * 50:
                break
            if not args.quiet and len(rows) % 50 == 0:
                print(f"frame={detector.frames:6d} raw={raw:+.3f} value={val:5.1f} "
                      f"state={state}", flush=True)
    elapsed = time.perf_counter() - started
    detector.close()
    arr = np.asarray([(r[2], r[3], r[4]) for r in rows], dtype=np.float64)
    hours = len(rows) * max(1, args.stride) / 50.0 / 3600.0
    transitions = int(np.sum(np.diff(arr[:, 2]) == 1)) if len(arr) else 0
    summary = {
        "log": str(path), "windows": len(rows), "hours": round(hours, 5),
        "positive_fraction": float(np.mean(arr[:, 2])) if len(arr) else None,
        "state_rises": transitions,
        "state_rises_per_hour": round(transitions / hours, 3) if hours > 0 else None,
        "mean_value": float(np.mean(arr[:, 1])) if len(arr) else None,
        "elapsed_seconds": round(elapsed, 2),
        "windows_per_second": round(len(rows) / elapsed, 1) if elapsed > 0 else None,
        "label": args.label,
        "max_seconds": args.max_seconds,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as fh:
            fh.write("frame,timestamp,raw,value,state\n")
            for r in rows:
                fh.write(f"{r[0]},{r[1]:.6f},{r[2]:.6f},{r[3]:.3f},{r[4]}\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def serial_live(args) -> int:
    import serial
    detector = Detector(args.bundle, args.mode, gate=not args.no_gate,
                            calibration=args.calibration)
    port = serial.Serial(args.port, args.baudrate, timeout=0.5)
    print(f"listening on {args.port} @ {args.baudrate}; Ctrl-C to stop", flush=True)
    started = time.time()
    try:
        while True:
            if args.max_seconds and time.time() - started >= args.max_seconds:
                break
            try:
                line = port.readline().decode("utf-8", errors="replace")
            except (serial.SerialException, OSError) as exc:
                print(f"serial read stopped: {exc}", flush=True)
                break
            parsed = parse_csi_line(line)
            if parsed is None:
                continue
            result = detector.push_frame(parsed[0], parsed[1])
            if result is None:
                continue
            raw, val, state = result
            label = "PERSON" if state else "  --  "
            print(f"{time.strftime('%H:%M:%S')} raw={raw:+7.3f} value={val:6.1f} "
                  f"[{label}] {'#' * int(val / 5)}", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        port.close()
        detector.close()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path,
                        default=BASE / "results/final/model128.joblib")
    parser.add_argument("--log", type=Path, default=None, help="replay this log")
    parser.add_argument("--port", default=None, help="serial port for live mode")
    parser.add_argument("--baudrate", type=int, default=921600)
    parser.add_argument("--stride", type=int, default=1,
                        help="infer every N valid frames (replay only)")
    parser.add_argument("--max-seconds", type=float, default=0.0)
    parser.add_argument("--label", choices=["empty", "person"], default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--mode", choices=("balanced", "sensitive"), default="balanced")
    parser.add_argument("--no-gate", action="store_true",
                        help="disable the periodic-interference gate")
    parser.add_argument("--calibration", type=Path, default=None,
                        help="local calibration JSON from src/calibrate_live.py")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    if args.log is None and args.port is None:
        parser.error("give --log for replay or --port for live serial")
    if args.log is not None:
        return replay(args)
    return serial_live(args)


if __name__ == "__main__":
    raise SystemExit(main())
