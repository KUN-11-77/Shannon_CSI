#!/usr/bin/env python3
"""ESP32-C5 Wi-Fi CSI personnel-presence baseline.

The script intentionally keeps the offline path independent from the serial
collector.  It parses the supplied 2.4 GHz / 228-int logs, creates windowed
features, performs grouped cross-validation, and saves a model for tomorrow's
hardware captures.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


# The reference implementation uses these stable STBC subcarriers.  Values are
# indices into the 114 complex values reconstructed from the 228 integers.
SUBCARRIER_INDICES = np.asarray(
    [
        1, 3, 7, 9, 13, 15, 19, 21, 25, 27, 31, 33, 37, 39, 43, 45,
        49, 51, 55, 57, 59, 61, 65, 67, 71, 73, 77, 79, 83, 87, 89,
        91, 95, 97, 101, 103, 107, 109,
    ],
    dtype=np.intp,
)

POSITIVE_MARKERS = ("exist", "活动人员")
NEGATIVE_MARKERS = ("none", "无人")


@dataclass
class ParseStats:
    total_lines: int = 0
    csi_lines: int = 0
    valid_frames: int = 0
    bad_format: int = 0
    wrong_length: int = 0
    wrong_rx_state: int = 0


def infer_label(path: Path) -> int | None:
    """Infer 1=person present and 0=empty from supplied/new log names."""
    name = path.stem.lower()
    if any(marker in name for marker in POSITIVE_MARKERS):
        return 1
    if any(marker in name for marker in NEGATIVE_MARKERS):
        return 0
    return None


def recording_group(path: Path) -> str:
    """Group board-1/board-2 recordings of the same condition together."""
    stem = re.sub(r"_?开发板[12]#.*$", "", path.stem, flags=re.IGNORECASE)
    stem = re.sub(r"__+", "_", stem).strip("_")
    return f"{path.parent.name}/{stem}"


def discover_logs(dataset_root: Path) -> list[Path]:
    return sorted(
        p for p in dataset_root.rglob("*.txt")
        if p.name.lower() != "readme.md" and infer_label(p) is not None
    )


def parse_csi_line(line: str) -> tuple[np.ndarray, float] | None:
    """Parse one CSI_DATA line and return selected amplitudes plus RSSI.

    Splitting at the quoted array is substantially faster than invoking a CSV
    parser for every line in the multi-gigabyte dataset.
    """
    start = line.find("CSI_DATA,")
    if start < 0:
        return None
    line = line[start:]
    try:
        header, payload = line.split(',"[', 1)
        fields = header.split(",")
        if len(fields) < 14:
            return None
        rx_state = int(fields[-3])
        declared_length = int(fields[-2])
        if rx_state != 2 or declared_length != 228:
            return None
        payload = payload.split(']"', 1)[0]
        raw = np.fromstring(payload, sep=",", dtype=np.float32)
        if raw.size != declared_length:
            return None
        amplitudes = np.hypot(raw[0::2], raw[1::2]) / 10.0
        return amplitudes[SUBCARRIER_INDICES], float(fields[3])
    except (ValueError, IndexError):
        return None


def load_recording(path: Path, scan_limit: int | None = None) -> tuple[np.ndarray, np.ndarray, ParseStats]:
    frames: list[np.ndarray] = []
    rssi: list[float] = []
    stats = ParseStats()
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            stats.total_lines += 1
            if "CSI_DATA," not in line:
                continue
            stats.csi_lines += 1
            parsed = parse_csi_line(line)
            if parsed is None:
                try:
                    header = line[line.find("CSI_DATA,") :].split(',"[', 1)[0]
                    fields = header.split(",")
                    if int(fields[-3]) != 2:
                        stats.wrong_rx_state += 1
                    elif int(fields[-2]) != 228:
                        stats.wrong_length += 1
                    else:
                        stats.bad_format += 1
                except (ValueError, IndexError):
                    stats.bad_format += 1
                continue
            amplitude, frame_rssi = parsed
            frames.append(amplitude)
            rssi.append(frame_rssi)
            stats.valid_frames += 1
            if scan_limit is not None and stats.valid_frames >= scan_limit:
                break
    if frames:
        return np.asarray(frames, dtype=np.float32), np.asarray(rssi, dtype=np.float32), stats
    return (
        np.empty((0, SUBCARRIER_INDICES.size), dtype=np.float32),
        np.empty(0, dtype=np.float32),
        stats,
    )


def window_features(window: np.ndarray) -> np.ndarray:
    """Extract environment-normalized motion features from one CSI window."""
    eps = np.float32(1e-6)
    scale = np.maximum(np.mean(window, axis=0), eps)
    normalized = window / scale
    variance = np.var(normalized, axis=0)
    temporal_diff = np.mean(np.abs(np.diff(normalized, axis=0)), axis=0)
    robust_span = np.percentile(normalized, 90, axis=0) - np.percentile(normalized, 10, axis=0)
    per_carrier = np.concatenate((variance, temporal_diff, robust_span)).astype(np.float32)
    summary = np.asarray(
        [
            np.mean(variance), np.std(variance),
            np.mean(temporal_diff), np.std(temporal_diff),
            np.mean(robust_span), np.std(robust_span),
        ],
        dtype=np.float32,
    )
    return np.concatenate((per_carrier, summary))


def recording_features(
    frames: np.ndarray,
    window_size: int,
    max_windows: int,
) -> np.ndarray:
    if len(frames) < window_size:
        return np.empty((0, SUBCARRIER_INDICES.size * 3 + 6), dtype=np.float32)
    candidate_count = len(frames) - window_size + 1
    take = min(max_windows, candidate_count)
    starts = np.unique(np.linspace(0, candidate_count - 1, num=take, dtype=np.int64))
    return np.asarray(
        [window_features(frames[start : start + window_size]) for start in starts],
        dtype=np.float32,
    )


def build_dataset(
    logs: list[Path],
    window_size: int,
    max_windows_per_file: int,
    scan_limit: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    all_x: list[np.ndarray] = []
    all_y: list[np.ndarray] = []
    all_groups: list[np.ndarray] = []
    all_files: list[np.ndarray] = []
    manifest: list[dict] = []
    for index, path in enumerate(logs, start=1):
        started = time.perf_counter()
        frames, _, stats = load_recording(path, scan_limit=scan_limit)
        features = recording_features(frames, window_size, max_windows_per_file)
        label = infer_label(path)
        group = recording_group(path)
        elapsed = time.perf_counter() - started
        status = {
            "file": str(path),
            "label": label,
            "group": group,
            "frames": int(len(frames)),
            "windows": int(len(features)),
            "parse": asdict(stats),
            "seconds": round(elapsed, 3),
        }
        manifest.append(status)
        print(
            f"[{index:02d}/{len(logs):02d}] {path.parent.name}/{path.name}: "
            f"{len(frames)} frames -> {len(features)} windows ({elapsed:.1f}s)",
            flush=True,
        )
        if label is None or len(features) == 0:
            continue
        all_x.append(features)
        all_y.append(np.full(len(features), label, dtype=np.int8))
        all_groups.append(np.full(len(features), group, dtype=object))
        all_files.append(np.full(len(features), str(path), dtype=object))
    if not all_x:
        raise RuntimeError("No usable windows were extracted from the selected dataset.")
    return (
        np.vstack(all_x),
        np.concatenate(all_y),
        np.concatenate(all_groups),
        np.concatenate(all_files),
        manifest,
    )


def make_model(c: float = 4.0) -> CalibratedClassifierCV:
    base_model = Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "svm",
                SVC(
                    C=c,
                    kernel="rbf",
                    gamma="scale",
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )
    return CalibratedClassifierCV(base_model, method="sigmoid", cv=3, ensemble=False)


def grouped_evaluation(x: np.ndarray, y: np.ndarray, groups: np.ndarray, folds: int) -> dict:
    unique_groups = np.unique(groups)
    positive_groups = len(np.unique(groups[y == 1]))
    negative_groups = len(np.unique(groups[y == 0]))
    usable_folds = min(folds, positive_groups, negative_groups)
    if usable_folds < 2:
        raise RuntimeError("At least two positive and two negative recording groups are required.")
    splitter = StratifiedGroupKFold(n_splits=usable_folds, shuffle=True, random_state=42)
    fold_reports: list[dict] = []
    all_truth: list[int] = []
    all_pred: list[int] = []
    all_group_truth: list[int] = []
    all_group_pred: list[int] = []
    for fold, (train_index, test_index) in enumerate(splitter.split(x, y, groups), start=1):
        model = make_model()
        model.fit(x[train_index], y[train_index])
        prediction = model.predict(x[test_index])
        truth = y[test_index]
        report = {
            "fold": fold,
            "train_windows": int(len(train_index)),
            "test_windows": int(len(test_index)),
            "test_groups": int(len(np.unique(groups[test_index]))),
            "accuracy": float(accuracy_score(truth, prediction)),
            "balanced_accuracy": float(balanced_accuracy_score(truth, prediction)),
            "f1": float(f1_score(truth, prediction, zero_division=0)),
            "confusion_matrix": confusion_matrix(truth, prediction, labels=[0, 1]).tolist(),
        }
        fold_reports.append(report)
        all_truth.extend(truth.tolist())
        all_pred.extend(prediction.tolist())
        for group_name in np.unique(groups[test_index]):
            group_mask = groups[test_index] == group_name
            all_group_truth.append(int(np.mean(truth[group_mask]) >= 0.5))
            all_group_pred.append(int(np.mean(prediction[group_mask]) >= 0.5))
        print(
            f"fold {fold}: balanced_accuracy={report['balanced_accuracy']:.3f}, "
            f"f1={report['f1']:.3f}, groups={report['test_groups']}",
            flush=True,
        )
    truth_array = np.asarray(all_truth)
    pred_array = np.asarray(all_pred)
    group_truth_array = np.asarray(all_group_truth)
    group_pred_array = np.asarray(all_group_pred)
    return {
        "folds": usable_folds,
        "recording_groups": int(len(unique_groups)),
        "per_fold": fold_reports,
        "overall": {
            "accuracy": float(accuracy_score(truth_array, pred_array)),
            "balanced_accuracy": float(balanced_accuracy_score(truth_array, pred_array)),
            "f1": float(f1_score(truth_array, pred_array, zero_division=0)),
            "confusion_matrix": confusion_matrix(truth_array, pred_array, labels=[0, 1]).tolist(),
        },
        "recording_level": {
            "accuracy": float(accuracy_score(group_truth_array, group_pred_array)),
            "balanced_accuracy": float(balanced_accuracy_score(group_truth_array, group_pred_array)),
            "f1": float(f1_score(group_truth_array, group_pred_array, zero_division=0)),
            "confusion_matrix": confusion_matrix(
                group_truth_array, group_pred_array, labels=[0, 1]
            ).tolist(),
        },
    }


def command_inventory(args: argparse.Namespace) -> int:
    logs = discover_logs(args.dataset)
    label_counts = Counter(infer_label(path) for path in logs)
    scene_counts = Counter(path.parent.name for path in logs)
    groups = {recording_group(path) for path in logs}
    result = {
        "dataset": str(args.dataset.resolve()),
        "logs": len(logs),
        "positive_logs": label_counts[1],
        "negative_logs": label_counts[0],
        "recording_groups": len(groups),
        "scenes": dict(scene_counts),
        "size_gib": round(sum(path.stat().st_size for path in logs) / (1024**3), 3),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def command_train(args: argparse.Namespace) -> int:
    args.output.mkdir(parents=True, exist_ok=True)
    logs = discover_logs(args.dataset)
    if not logs:
        raise RuntimeError(f"No labeled .txt CSI logs found below: {args.dataset}")
    x, y, groups, files, manifest = build_dataset(
        logs,
        window_size=args.window_size,
        max_windows_per_file=args.max_windows_per_file,
        scan_limit=args.scan_limit,
    )
    cache_path = args.output / "features.npz"
    np.savez_compressed(cache_path, x=x, y=y, groups=groups, files=files)
    evaluation = grouped_evaluation(x, y, groups, args.folds)
    final_model = make_model()
    final_model.fit(x, y)
    metadata = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "window_size": args.window_size,
        "max_windows_per_file": args.max_windows_per_file,
        "scan_limit": args.scan_limit,
        "subcarrier_indices": SUBCARRIER_INDICES.tolist(),
        "feature_count": int(x.shape[1]),
        "classes": {"0": "无人", "1": "有人活动"},
        "training_windows": int(len(y)),
        "positive_windows": int(np.sum(y == 1)),
        "negative_windows": int(np.sum(y == 0)),
        "recording_groups": int(len(np.unique(groups))),
        "evaluation": evaluation,
    }
    model_path = args.output / "presence_svm.joblib"
    joblib.dump({"model": final_model, "metadata": metadata}, model_path)
    report_path = args.output / "report.json"
    report_path.write_text(
        json.dumps({"metadata": metadata, "manifest": manifest}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "window_level": evaluation["overall"],
                "recording_level": evaluation["recording_level"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print(f"model: {model_path.resolve()}")
    print(f"report: {report_path.resolve()}")
    return 0


def command_predict(args: argparse.Namespace) -> int:
    bundle = joblib.load(args.model)
    window_size = int(bundle["metadata"]["window_size"])
    frames, rssi, stats = load_recording(args.log, scan_limit=args.scan_limit)
    x = recording_features(frames, window_size, args.max_windows)
    if not len(x):
        raise RuntimeError(f"Not enough valid frames in {args.log}; need at least {window_size}.")
    probabilities = bundle["model"].predict_proba(x)[:, 1]
    threshold = args.threshold
    positive_ratio = float(np.mean(probabilities >= threshold))
    result = {
        "log": str(args.log.resolve()),
        "valid_frames": int(len(frames)),
        "windows": int(len(x)),
        "mean_rssi": float(np.mean(rssi)) if len(rssi) else None,
        "mean_presence_probability": float(np.mean(probabilities)),
        "positive_window_ratio": positive_ratio,
        "decision": "有人活动" if positive_ratio >= 0.5 else "无人",
        "parse": asdict(stats),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def command_ports(_: argparse.Namespace) -> int:
    try:
        from serial.tools import list_ports
    except ImportError as exc:
        raise RuntimeError("pyserial is not installed; install requirements.txt first.") from exc
    ports = list(list_ports.comports())
    if not ports:
        print("No serial ports detected. This is expected before the ESP32-C5 is connected.")
        return 0
    for port in ports:
        print(f"{port.device}\t{port.description}\tVID:PID={port.vid}:{port.pid}")
    return 0


def command_serial_check(args: argparse.Namespace) -> int:
    try:
        import serial
    except ImportError as exc:
        raise RuntimeError("pyserial is not installed; install requirements.txt first.") from exc
    stats = ParseStats()
    started = time.monotonic()
    try:
        with serial.Serial(args.port, args.baudrate, timeout=0.5) as connection:
            while time.monotonic() - started < args.seconds:
                raw_line = connection.readline()
                if not raw_line:
                    continue
                stats.total_lines += 1
                line = raw_line.decode("utf-8", errors="replace")
                if "CSI_DATA," not in line:
                    continue
                stats.csi_lines += 1
                if parse_csi_line(line) is not None:
                    stats.valid_frames += 1
                else:
                    stats.bad_format += 1
    except serial.SerialException as exc:
        raise RuntimeError(f"Could not open/read {args.port}: {exc}") from exc
    elapsed = max(time.monotonic() - started, 1e-6)
    result = {
        "port": args.port,
        "baudrate": args.baudrate,
        "seconds": round(elapsed, 2),
        "lines": stats.total_lines,
        "csi_lines": stats.csi_lines,
        "valid_228_frames": stats.valid_frames,
        "valid_frames_per_second": round(stats.valid_frames / elapsed, 2),
        "status": "PASS" if stats.valid_frames > 0 else "FAIL",
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if stats.valid_frames > 0 else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Wi-Fi CSI personnel-presence baseline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    inventory = subparsers.add_parser("inventory", help="summarize labeled CSI logs")
    inventory.add_argument("dataset", type=Path)
    inventory.set_defaults(func=command_inventory)

    train = subparsers.add_parser("train", help="extract features, evaluate, and save a model")
    train.add_argument("dataset", type=Path)
    train.add_argument("--output", type=Path, default=Path("results/baseline/artifacts"))
    train.add_argument("--window-size", type=int, default=80)
    train.add_argument("--max-windows-per-file", type=int, default=160)
    train.add_argument("--scan-limit", type=int, default=None, help="valid frames read per file; smoke tests only")
    train.add_argument("--folds", type=int, default=5)
    train.set_defaults(func=command_train)

    predict = subparsers.add_parser("predict-log", help="classify a saved CSI log")
    predict.add_argument("model", type=Path)
    predict.add_argument("log", type=Path)
    predict.add_argument("--max-windows", type=int, default=200)
    predict.add_argument("--scan-limit", type=int, default=None)
    predict.add_argument("--threshold", type=float, default=0.5)
    predict.set_defaults(func=command_predict)

    ports = subparsers.add_parser("ports", help="list serial ports before hardware capture")
    ports.set_defaults(func=command_ports)

    serial_check = subparsers.add_parser("serial-check", help="verify live 228-int CSI frames")
    serial_check.add_argument("port", help="serial port, for example COM15")
    serial_check.add_argument("--seconds", type=float, default=10.0)
    serial_check.add_argument("--baudrate", type=int, default=921600)
    serial_check.set_defaults(func=command_serial_check)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        return int(args.func(args))
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

