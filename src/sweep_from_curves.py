#!/usr/bin/env python3
"""Sweep enter/exit thresholds and hysteresis counts on replayed 0-100 curves.

The curves in ``results/curves`` were produced by the final model with
a fixed inference stride; this script re-applies the state machine only, so the
sweep is cheap.  Metrics are event-level: state rises per empty hour and the
fraction of person windows in the positive state.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent.parent


def replay(values: np.ndarray, enter: float, exit_: float,
           enter_count: int, exit_count: int) -> tuple[np.ndarray, int]:
    state = 0
    above = below = 0
    rises = 0
    out = np.zeros(len(values), dtype=np.int8)
    for i, v in enumerate(values):
        if v >= enter:
            above += 1
            below = 0
        elif v <= exit_:
            below += 1
            above = 0
        else:
            above = 0
            below = 0
        if state == 0 and above >= enter_count:
            state = 1
            rises += 1
        elif state == 1 and below >= exit_count:
            state = 0
        out[i] = state
    return out, rises


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path,
                        default=BASE / "results/event_replay_final.json")
    parser.add_argument("--output", type=Path,
                        default=BASE / "results/operating_sweep.json")
    args = parser.parse_args()
    data = json.loads(args.replay.read_text(encoding="utf-8"))
    rows = []
    for rec in data["logs"]:
        csv_path = data["csv"].get(rec["file"])
        if csv_path is None:
            continue
        arr = np.loadtxt(csv_path, delimiter=",", skiprows=1)
        rows.append({"file": rec["file"], "group": rec["group"],
                     "label": rec["label"], "hours": rec["hours"],
                     "values": arr[:, 1]})
    print(f"loaded {len(rows)} curves", flush=True)

    grid = []
    for enter in (20, 25, 30, 35, 40, 50):
        for gap in (4, 8):
            for enter_count, exit_count in ((3, 5), (5, 10), (8, 15)):
                grid.append((enter, enter - gap, enter_count, exit_count))

    results = []
    for enter, exit_, enter_count, exit_count in grid:
        empty_events = 0.0
        empty_hours = 0.0
        person_pos = []
        worst_empty = (0.0, "")
        for row in rows:
            state, rises = replay(row["values"], enter, exit_, enter_count, exit_count)
            if row["label"] == 0:
                empty_events += rises
                empty_hours += row["hours"]
                rate = rises / max(row["hours"], 1e-9)
                if rate > worst_empty[0]:
                    worst_empty = (rate, row["group"])
            else:
                person_pos.append(float(np.mean(state)))
        results.append({
            "enter": enter, "exit": exit_,
            "enter_count": enter_count, "exit_count": exit_count,
            "empty_events_per_hour": round(empty_events / max(empty_hours, 1e-9), 3),
            "person_positive_fraction": float(np.mean(person_pos)),
            "person_groups_detected": int(sum(1 for v in person_pos if v > 0.5)),
            "person_groups_total": len(person_pos),
            "worst_empty_group_rate": round(worst_empty[0], 2),
            "worst_empty_group": worst_empty[1],
        })
        print(f"enter={enter:2d} exit={exit_:2d} c={enter_count}/{exit_count}: "
              f"empty={results[-1]['empty_events_per_hour']:7.2f}/h "
              f"person={results[-1]['person_positive_fraction']:.3f}", flush=True)

    feasible = [r for r in results if r["empty_events_per_hour"] <= 1.0
                and r["person_positive_fraction"] >= 0.7]
    if feasible:
        chosen = max(feasible, key=lambda r: r["person_positive_fraction"])
    else:
        chosen = min(results, key=lambda r: (r["empty_events_per_hour"],
                                             -r["person_positive_fraction"]))
    result = {"source": str(args.replay), "grid": results, "chosen": chosen,
              "note": "in-sample on logs used for the final fit; out-of-fold "
                      "reference is fold_event_eval_full.json"}
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    print(json.dumps(chosen, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
