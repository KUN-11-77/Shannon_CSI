#!/usr/bin/env python3
"""Measure exit latency on a controlled empty -> person -> empty stream.

The live stopwatch test measures the complete system, but it is hard to repeat
with the same walking speed.  This script builds a repeatable stream by taking
steady-state frames from one empty log and one person log, then concatenating

    empty segment | person segment | empty segment

and feeding the result through the same preprocessing and model bundles used
by ``src/live_compare.py``.  The splice is not a physical door crossing, so the
absolute entry delay is not meaningful; the exit delay is useful for comparing
models because all models see exactly the same stream.

Example:
    python src/latency_replay.py \
      --empty-log "../数据集/发出给高校学生/小会议室场景/<empty>.txt" \
      --person-log "../数据集/发出给高校学生/小会议室场景/<person>.txt" \
      --model m124=results/final/model124.joblib \
      --model m128=results/final/model128.joblib \
      --model m132=results/final/model132.joblib \
      --output results/reference/latency_replay.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "src"))
from src.live_compare import FrozenModel, MultiDetector  # noqa: E402
from stage1_teacher_baseline import parse_csi_line  # noqa: E402


def read_segment(path: Path, start: int, count: int) -> list[str]:
    """Return ``count`` valid CSI lines starting at valid-frame ``start``."""
    out: list[str] = []
    seen = 0
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if parse_csi_line(line) is None:
                continue
            if seen >= start and len(out) < count:
                out.append(line)
            seen += 1
            if len(out) >= count:
                break
    if len(out) < count:
        raise SystemExit(f"{path} has only {len(out)} usable frames from {start}")
    return out


def first_edge(frames: list[int], states: list[int], after: int,
               old: int, new: int) -> int | None:
    for i in range(1, len(states)):
        if frames[i] >= after and states[i - 1] == old and states[i] == new:
            return frames[i]
    return None


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--empty-log", type=Path, required=True)
    p.add_argument("--person-log", type=Path, required=True)
    p.add_argument("--start", type=int, default=1000,
                   help="first valid frame used from each log")
    p.add_argument("--frames", type=int, default=1500,
                   help="valid frames per segment")
    p.add_argument("--model", action="append", required=True,
                   help="name=path/to/bundle.joblib (repeatable)")
    p.add_argument("--output", type=Path,
                   default=BASE / "results/reference/latency_replay.csv")
    args = p.parse_args()

    empty = read_segment(args.empty_log, args.start, args.frames)
    person = read_segment(args.person_log, args.start, args.frames)
    stream = empty + person + empty
    person_start = len(empty)
    empty_start = len(empty) + len(person)

    models = []
    for spec in args.model:
        name, _, path = spec.partition("=")
        if not path:
            p.error("--model must be name=path")
        models.append(FrozenModel(name, Path(path)))
    detector = MultiDetector(models, gate=False)

    rows = []
    for line in stream:
        parsed = parse_csi_line(line)
        if parsed is None:
            continue
        result = detector.push_frame(parsed[0], parsed[1])
        if result is None:
            continue
        row = {"frame": detector.frames}
        for name, raw, value, state in result:
            row[f"{name}_raw"] = raw
            row[f"{name}_value"] = value
            row[f"{name}_state"] = state
        rows.append(row)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    frames = [int(r["frame"]) for r in rows]
    summary = {
        "empty_log": str(args.empty_log),
        "person_log": str(args.person_log),
        "segment_frames": len(empty),
        "person_start_frame": person_start,
        "empty_start_frame": empty_start,
        "sampling_hz": 50,
        "note": "splice replay; use exit delay for model comparison, not absolute entry delay",
        "models": {},
    }
    for model in models:
        states = [int(r[f"{model.name}_state"]) for r in rows]
        exit_frame = first_edge(frames, states, empty_start, 1, 0)
        summary["models"][model.name] = {
            "exit_frame": exit_frame,
            "exit_delay_seconds": (round((exit_frame - empty_start) / 50.0, 2)
                                   if exit_frame is not None else None),
        }
    summary_path = args.output.with_suffix(".json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                            encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
