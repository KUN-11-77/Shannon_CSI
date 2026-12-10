#!/usr/bin/env python3
"""Run several frozen presence models on exactly the same CSI stream.

The preprocessing is the same as training:

    parse CSI -> course DataPreprocess (Hampel + jump + 80-frame window)
    -> 128 extended features + 10 quality + 10 correlation + 12 spectral
    -> column selection declared by each bundle
    -> decision_function -> fixed 0-100 map -> fixed hysteresis

No on-site calibration is performed.  The teacher 41-D model and the optimized
model can be compared side by side on one serial port or one raw log.

Examples:
    python src/live_compare.py --port /dev/cu.usbmodem11101 \
        --model teacher=results/final/teacher41_72k.joblib \
        --model final=results/final/model128.joblib \
        --output results/compare.csv

    python src/live_compare.py --log "../数据集/发出给高校学生/公寓场景/<日志>.txt" \
        --model teacher=... --model candidate=...
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from collections import deque
from pathlib import Path

import joblib
import numpy as np

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
from build_teacher_extended_features import DataPreprocess, extended_features  # noqa: E402
from stage1_teacher_baseline import parse_csi_line  # noqa: E402
from src.extract_extra import e1_features, e2a_features, e2b_features  # noqa: E402
from src.periodic_gate import gate_features, is_periodic_interference  # noqa: E402


def parse_layout(spec: str | None) -> list[tuple[int, int]] | None:
    if not spec:
        return None
    return [tuple(int(v) for v in part.split(":")) for part in spec.split(",")]


class FrozenModel:
    def __init__(self, name: str, path: Path):
        self.name = name
        self.path = path
        self.bundle = joblib.load(path)
        self.model = self.bundle["model"]
        self.indices = self.bundle.get("feature_indices")
        self.block_zscore = self.bundle.get("block_zscore")
        self.columns = parse_layout(self.bundle.get("feature_layout"))
        if self.indices is None and self.columns is None:
            self.columns = [(0, int(self.bundle.get("feature_count", 41)))]
        cal = self.bundle.get("calibration", {})
        self.center = float(cal.get("center", 0.0))
        self.scale = max(float(cal.get("scale", 1.0)), 1e-9)
        th = self.bundle.get("thresholds", {})
        self.enter = float(th.get("enter", 60.0))
        self.exit = float(th.get("exit", 40.0))
        hy = self.bundle.get("hysteresis", {})
        self.enter_count = int(hy.get("enter_count", 5))
        self.exit_count = int(hy.get("exit_count", 8))
        self.above = self.below = self.state = 0
        self.last_raw = 0.0
        self.last_value = 0.0

    def value(self, raw: float) -> float:
        z = (float(raw) - self.center) / self.scale
        z = max(-40.0, min(40.0, z))
        return float(100.0 / (1.0 + math.exp(-z)))

    def push(self, full: np.ndarray) -> tuple[float, float, int]:
        if self.block_zscore:
            full = np.asarray(full, dtype=np.float32).copy()
            for a, b in self.block_zscore:
                seg = full[a:b]
                full[a:b] = (seg - seg.mean()) / (seg.std() + 1e-6)
        if self.indices is not None:
            feat = np.asarray(full, dtype=np.float32)[self.indices].reshape(1, -1)
        else:
            feat = np.concatenate([full[a:b] for a, b in self.columns]).reshape(1, -1)
        raw = float(self.model.decision_function(feat)[0])
        val = self.value(raw)
        if val >= self.enter:
            self.above += 1
            self.below = 0
        elif val <= self.exit:
            self.below += 1
            self.above = 0
        else:
            self.above = self.below = 0
        if self.state == 0 and self.above >= self.enter_count:
            self.state = 1
        elif self.state == 1 and self.below >= self.exit_count:
            self.state = 0
        self.last_raw, self.last_value = raw, val
        return raw, val, self.state

    def force_empty(self):
        self.above = self.below = 0
        self.state = 0
        self.last_value = 0.0


class MultiDetector:
    def __init__(self, models: list[FrozenModel], gate: bool = True,
                 stride: int = 1):
        self.models = models
        self.gate_enabled = bool(gate)
        self.stride = max(1, stride)
        self.reset()

    def reset(self):
        self.dp = DataPreprocess(38, 40, 80)
        self.dp.filted_ampl_fd.close()
        self.dp.filted_ampl_fd = open(os.devnull, "w")
        self.frames = 0
        self.window_count = 0
        self.rssi_hist = deque(maxlen=80)
        self.long_hist = None
        self.gate_flags = deque(maxlen=30)
        self.gate_on = False
        self.gate_last = 0.0

    def close(self):
        self.dp.filted_ampl_fd.close()

    def push_frame(self, amplitudes, rssi: float):
        self.frames += 1
        self.rssi_hist.append(float(rssi))
        teacher = self.dp.data_preprocess(np.asarray(amplitudes, dtype=np.float64).tolist())
        window = np.asarray(self.dp.sw.history, dtype=np.float64)
        if len(window) == 80:
            if self.long_hist is None:
                self.long_hist = deque((row.copy() for row in window), maxlen=1200)
            else:
                self.long_hist.append(window[-1].copy())
        if len(teacher) == 0:
            return None
        self.window_count += 1
        gate_period = 10 * self.stride
        if (self.gate_enabled and self.long_hist is not None
                and len(self.long_hist) >= 1200
                and self.window_count % gate_period == 0):
            feats = gate_features(np.asarray(self.long_hist, dtype=np.float64))
            self.gate_flags.append(1.0 if is_periodic_interference(feats) else 0.0)
            self.gate_on = (sum(self.gate_flags) / len(self.gate_flags)) > 0.5
            self.gate_last = float(self.gate_on)
        if self.frames % self.stride:
            return None
        try:
            base = extended_features(np.asarray(teacher, dtype=np.float64), window, 128)
            extra = np.asarray(
                e1_features(window, np.asarray(self.rssi_hist, dtype=np.float64))
                + e2a_features(window)
                + e2b_features(np.asarray(self.long_hist, dtype=np.float64)),
                dtype=np.float32)
        except (ValueError, FloatingPointError):
            # Weak/NLOS or transient bad frames can make a subcarrier mean
            # nonpositive. Skip this window instead of killing the live loop.
            return None
        full = np.concatenate((base.astype(np.float32), extra))
        out = []
        for model in self.models:
            raw, val, state = model.push(full)
            # Keep the teacher baseline ungated so the two curves remain comparable.
            if self.gate_on and not model.name.startswith("teacher"):
                model.force_empty()
                val, state = 0.0, 0
            out.append((model.name, raw, val, state))
        return out


def open_source(args):
    if args.log is not None:
        return args.log.open("r", encoding="utf-8", errors="replace"), False
    import serial
    return serial.Serial(args.port, args.baudrate, timeout=0.5,
                         dsrdtr=False, rtscts=False), True


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", default=None)
    p.add_argument("--log", type=Path, default=None)
    p.add_argument("--baudrate", type=int, default=921600)
    p.add_argument("--model", action="append", required=True,
                   help="name=path/to/bundle.joblib (repeatable)")
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--max-seconds", type=float, default=0.0)
    p.add_argument("--no-gate", action="store_true")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--print-every", type=int, default=25)
    args = p.parse_args()
    if args.port is None and args.log is None:
        p.error("give --port or --log")
    models = []
    for spec in args.model:
        name, _, path = spec.partition("=")
        if not path:
            p.error("--model must be name=path")
        models.append(FrozenModel(name, Path(path)))
    detector = MultiDetector(models, gate=not args.no_gate, stride=max(1, args.stride))
    source, is_serial = open_source(args)
    out = None
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        out = args.output.open("w", newline="", encoding="utf-8")
        header = ["frame", "timestamp"]
        for m in models:
            header += [f"{m.name}_raw", f"{m.name}_value", f"{m.name}_state"]
        header.append("gate")
        csv.writer(out).writerow(header)
    started = time.monotonic()
    windows = 0
    try:
        while not args.max_seconds or time.monotonic() - started < args.max_seconds:
            try:
                line = source.readline()
            except (OSError, Exception) as exc:  # serial unplug / reconnect
                if args.log is not None:
                    break
                print(f"serial read stopped: {exc}", flush=True)
                break
            if not line:
                if args.log is not None:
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
            windows += 1
            if out:
                row = [detector.frames, f"{parsed[1]:.1f}"]
                for _, raw, val, state in result:
                    row += [f"{raw:.6f}", f"{val:.3f}", state]
                row.append(int(detector.gate_on))
                csv.writer(out).writerow(row)
            if not args.quiet and windows % max(1, args.print_every) == 0:
                pieces = " | ".join(
                    f"{name}: {val:5.1f} {'PERSON' if state else ' empty'}"
                    for name, raw, val, state in result)
                print(f"{time.strftime('%H:%M:%S')} {pieces}", flush=True)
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
