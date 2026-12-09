#!/usr/bin/env python3
"""Deploy the previously validated 120-D SVM with its exact feature layout.

The model bundle is copied from wifi_sensing_baseline's optimized SVM.  Its
features intentionally differ from the 132-D Hampel pipeline; mixing the two
would invalidate the fitted scaler and decision threshold.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import deque
from pathlib import Path

import joblib
import numpy as np

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
from csi_baseline import parse_csi_line  # noqa: E402


def window_features(window: np.ndarray) -> np.ndarray:
    """Exact 120-column layout used to fit the optimized SVM bundle."""
    window = np.asarray(window, dtype=np.float32)
    z = window / np.maximum(np.mean(window, axis=0), np.float32(1e-6))
    var = np.var(z, axis=0)
    diff = np.mean(np.abs(np.diff(z, axis=0)), axis=0)
    span = np.percentile(z, 90, axis=0) - np.percentile(z, 10, axis=0)
    summary = np.asarray([var.mean(), var.std(), diff.mean(), diff.std(),
                          span.mean(), span.std()], dtype=np.float32)
    return np.concatenate((var, diff, span, summary)).astype(np.float32)


class SVMDetector:
    def __init__(self, path: Path, enter_threshold: float | None = None,
                 exit_threshold: float | None = None, enter_count: int = 2,
                 exit_count: int = 3):
        b = joblib.load(path)
        if b.get("model_type") != "optimized_svm" or b.get("feature_layout") != "var(38) + diff(38) + span(38) + summary(6)":
            raise ValueError("incompatible optimized SVM bundle")
        self.columns = np.asarray(b["columns"], dtype=int)
        self.mean = np.asarray(b["scaler_mean"], dtype=np.float64)
        self.scale = np.asarray(b["scaler_scale"], dtype=np.float64)
        self.weights = tuple(b["weights"][:3])
        self.k = int(np.asarray(b["mask"], dtype=bool).sum())
        self.svc = b["svc"]
        self.enter_threshold = float(b["threshold"] if enter_threshold is None else enter_threshold)
        self.exit_threshold = float(self.enter_threshold if exit_threshold is None else exit_threshold)
        if self.exit_threshold > self.enter_threshold or enter_count < 1 or exit_count < 1:
            raise ValueError("require exit_threshold <= enter_threshold and positive counts")
        self.enter_count, self.exit_count = enter_count, exit_count
        self.state = self.above = self.below = 0
        self.history = deque(maxlen=80)

    def push(self, amplitude: np.ndarray) -> tuple[float, int] | None:
        self.history.append(amplitude)
        if len(self.history) < 80:
            return None
        features = window_features(np.asarray(self.history))
        z = (features[self.columns].astype(np.float64) - self.mean) / self.scale
        z[:self.k] *= self.weights[0]
        z[self.k:2*self.k] *= self.weights[1]
        z[2*self.k:3*self.k] *= self.weights[2]
        score = float(self.svc.decision_function(z.reshape(1, -1))[0])
        if score >= self.enter_threshold:
            self.above += 1
            self.below = 0
        elif score < self.exit_threshold:
            self.below += 1
            self.above = 0
        else:
            self.above = self.below = 0
        if self.state == 0 and self.above >= self.enter_count:
            self.state = 1
        elif self.state == 1 and self.below >= self.exit_count:
            self.state = 0
        return score, self.state


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, default=BASE / "results/final/deploy_svm.joblib")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--log", type=Path)
    source.add_argument("--port")
    p.add_argument("--baudrate", type=int, default=921600)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--enter-threshold", type=float)
    p.add_argument("--exit-threshold", type=float)
    p.add_argument("--enter-count", type=int, default=2)
    p.add_argument("--exit-count", type=int, default=3)
    p.add_argument("--output", type=Path)
    p.add_argument("--raw-log", type=Path,
                   help="save the same CSI_DATA stream for other model replays")
    p.add_argument("--max-seconds", type=float, default=0.0)
    args = p.parse_args()
    if args.stride < 1:
        p.error("stride must be positive")
    detector = SVMDetector(args.bundle, args.enter_threshold, args.exit_threshold,
                           args.enter_count, args.exit_count)
    if args.log:
        handle = args.log.open("r", encoding="utf-8", errors="replace")
    else:
        import serial
        handle = serial.Serial(args.port, args.baudrate, timeout=0.5)
    out = None
    raw_out = None
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        out = args.output.open("w", newline="", encoding="utf-8")
        csv.writer(out).writerow(["frame", "score", "state"])
    if args.raw_log:
        args.raw_log.parent.mkdir(parents=True, exist_ok=True)
        raw_out = args.raw_log.open("w", encoding="utf-8")
    frames = windows = 0
    start = time.monotonic()
    try:
        while not args.max_seconds or time.monotonic() - start < args.max_seconds:
            line = handle.readline()
            if not line:
                if args.log:
                    break
                continue
            if isinstance(line, bytes):
                line = line.decode("utf-8", errors="replace")
            parsed = parse_csi_line(line)
            if parsed is None:
                continue
            if raw_out:
                raw_out.write(line)
            frames += 1
            if frames % args.stride:
                # Still update the 80-frame history on every accepted frame.
                detector.history.append(parsed[0])
                continue
            result = detector.push(parsed[0])
            if result is None:
                continue
            score, state = result
            windows += 1
            if out:
                csv.writer(out).writerow([frames, f"{score:.6f}", state])
            elif windows % 10 == 0:
                print(f"frame={frames} score={score:+.3f} state={'PERSON' if state else 'EMPTY'}", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        handle.close()
        if out:
            out.close()
        if raw_out:
            raw_out.close()
    print(f"frames={frames} predictions={windows} elapsed={time.monotonic()-start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
