#!/usr/bin/env python3
"""Formal 5-fold evaluation of the periodic-interference gate.

For every group-wise fold, train the same 152-D logistic regression as the
strict event protocol (50k windows, group calibration, q99.9/q99, 8/15)
and compare main vs gated predictions on all test groups.

Gate: long-window rule (1200-frame dominant frequency 0.20-1.5 Hz,
segment-frequency std < 0.26, kurtosis < -0.1), smoothed over 300 windows
and applied as value 0 while active.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
from optimize_teacher_stage1 import group_splits, metrics  # noqa: E402
from src.train_final import (  # noqa: E402
    balanced_groups, make_model, value_of)
from src.learning_curve import nested_sample  # noqa: E402
from src.event_replay import replay_one  # noqa: E402

FEATURES = BASE / "results/features160_all.npz"
LONG = BASE / "results/longwindow_all.npz"
I_DOM, I_SEG, I_KUR, I_AC, I_PERM = 13, 15, 20, 11, 18


def main() -> int:
    with np.load(FEATURES, allow_pickle=True) as d:
        x_all = np.asarray(d["x"], dtype=np.float32)
        y = d["y"].astype(np.int8)
        groups = d["groups"].astype(str)
        files = d["files"].astype(str)
    with np.load(LONG, allow_pickle=True) as p:
        xl = p["x"].astype(np.float64)
        pg = p["groups"].astype(str)
        pf = p["files"].astype(str)
        wi = p["window_idx"].astype(np.int64)
    offsets = {f: int(np.flatnonzero(files == f)[0]) for f in np.unique(pf)}
    gi = np.array([offsets[f] + w for f, w in zip(pf, wi)], dtype=np.int64)
    rule = ((xl[:, I_DOM] > 0.20) & (xl[:, I_DOM] < 1.5)
            & (xl[:, I_SEG] < 0.26) & (xl[:, I_KUR] < -0.1)
            & (xl[:, I_AC] < 0.8) & (xl[:, I_PERM] > 0.99))

    x = np.concatenate([x_all[:, :120], x_all[:, 128:160]], axis=1)
    folds = group_splits(y, groups, 5, 42)
    rows = []
    for fold, (train, test) in enumerate(folds, 1):
        sampled = nested_sample(train, groups, min(50_000, len(train)), 42)
        xs, ys, gs = x[sampled], y[sampled], groups[sampled]
        calib_groups, fit_groups = balanced_groups(gs, ys, 0.2, 42 + fold)
        calib = np.isin(gs, calib_groups)
        fit = np.isin(gs, fit_groups)
        cal_model = make_model("logreg", 0.01, 0.001)
        cal_model.fit(xs[fit], ys[fit])
        scores = cal_model.decision_function(xs[calib])
        empty = scores[ys[calib] == 0]
        person = scores[ys[calib] == 1]
        center = 0.5 * (float(np.median(empty)) + float(np.median(person)))
        scale = max((float(np.median(person)) - float(np.median(empty))) / 4.0, 1e-6)
        enter_raw = float(np.quantile(empty, 0.999))
        exit_raw = float(np.quantile(empty, 0.99))
        if exit_raw >= enter_raw:
            exit_raw = float(np.quantile(empty, 0.98))
        enter_thr = float(value_of(np.array([enter_raw]), center, scale)[0])
        exit_thr = float(value_of(np.array([exit_raw]), center, scale)[0])
        model = make_model("logreg", 0.01, 0.001)
        model.fit(xs, ys)
        print(f"fold {fold}: enter={enter_thr:.1f} exit={exit_thr:.1f}")

        for g in sorted(set(groups[test])):
            idx = np.flatnonzero(groups == g)
            vals = value_of(model.decision_function(x[idx]), center, scale)
            pred = model.predict(x[idx])

            flags = np.zeros(len(idx), dtype=bool)
            sel = pg == g
            for i, r in zip(gi[sel], rule[sel]):
                pos = int(np.searchsorted(idx, i))
                if pos < len(idx):
                    flags[pos:pos + 10] = r
            idx_flags = np.arange(len(flags))
            cs = np.concatenate(([0.0], np.cumsum(flags.astype(np.float64))))
            start = np.maximum(0, idx_flags + 1 - 300)
            smooth = (cs[idx_flags + 1] - cs[start]) / (idx_flags + 1 - start)
            gate_on = smooth > 0.5

            gated_vals = vals.copy()
            gated_vals[gate_on] = 0.0
            gated_pred = pred.copy()
            gated_pred[gate_on] = 0
            main_res = replay_one(vals, enter_thr, exit_thr, 8, 15, 3, 80)
            gate_res = replay_one(gated_vals, enter_thr, exit_thr, 8, 15, 3, 80)
            hours = len(idx) / 50.0 / 3600.0
            rows.append({
                "fold": fold, "group": g, "label": int(y[idx][0]),
                "hours": hours, "windows": int(len(idx)),
                "rule_flag": float(np.mean(flags)),
                "gate_on": float(np.mean(gate_on)),
                "main_events_per_hour": len(main_res["rises"]) / max(hours, 1e-9),
                "gated_events_per_hour": len(gate_res["rises"]) / max(hours, 1e-9),
                "main_positive": float(np.mean(main_res["state"])),
                "gated_positive": float(np.mean(gate_res["state"])),
                "main_window_acc": float(np.mean(pred == y[idx])),
                "gated_window_acc": float(np.mean(gated_pred == y[idx])),
                "windows_gated": int(gate_on.sum()),
            })

    def kind(r):
        if "金属" in r["group"] or "绿植" in r["group"]:
            return "artifact"
        return "person" if r["label"] == 1 else "static"

    agg = {}
    for k in ("person", "artifact", "static"):
        sel = [r for r in rows if kind(r) == k]
        if sel:
            agg[k] = {
                "groups": len(sel),
                "main_events_per_hour": float(np.mean([r["main_events_per_hour"] for r in sel])),
                "gated_events_per_hour": float(np.mean([r["gated_events_per_hour"] for r in sel])),
                "main_positive": float(np.mean([r["main_positive"] for r in sel])),
                "gated_positive": float(np.mean([r["gated_positive"] for r in sel])),
                "main_window_acc": float(np.mean([r["main_window_acc"] for r in sel])),
                "gated_window_acc": float(np.mean([r["gated_window_acc"] for r in sel])),
            }
    metal = [r for r in rows if "金属" in r["group"]]
    out = {"rule": {"dom": [0.20, 1.5], "seg_std": 0.26, "kurtosis": -0.1,
                    "smooth_windows": 300},
           "per_group": rows, "aggregate": agg, "metal": metal}
    path = BASE / "results/hardcase/periodic_gate_all.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\naggregate:", json.dumps(agg, ensure_ascii=False))
    for m in metal:
        red = 1 - m["gated_events_per_hour"] / max(m["main_events_per_hour"], 1e-9)
        print(f"metal fold={m['fold']} events {m['main_events_per_hour']:.1f}->"
              f"{m['gated_events_per_hour']:.1f} ({100*red:.1f}%) "
              f"positive {m['main_positive']:.3f}->{m['gated_positive']:.3f}")
    print("saved", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
