#!/usr/bin/env python3
"""Leave-one-domain-out event-level evaluation for frozen-model candidates.

For each acquisition domain, train on a balanced sample of the other domains,
then replay *all* windows of the held-out domain through the state machine.
This measures false alarms and detection on unseen rooms, not just window BA.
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
from src.robust_features import build, load_metadata, sample_per_group  # noqa: E402
from src.robust_model import (ClipStandardScaler, make_model,  # noqa: E402
                              choose_thresholds, value_of)


def replay(scores, enter, exit_, enter_count, exit_count, stride=3, warmup=80):
    above = below = state = rises = 0
    positives = 0
    for i in range(0, len(scores), stride):
        if i < warmup:
            continue
        v = scores[i]
        if v >= enter:
            above += 1
            below = 0
        elif v <= exit_:
            below += 1
            above = 0
        else:
            above = below = 0
        if state == 0 and above >= enter_count:
            state = 1
            rises += 1
        elif state == 1 and below >= exit_count:
            state = 0
        positives += state
    n = max(1, (len(scores) - warmup + stride - 1) // stride)
    return rises, positives / n, n


def fit_bundle(view, model_kind, c, gamma, scaler, x, y, groups, train_idx):
    F = build(view, x[train_idx].astype(np.float32))
    Y = y[train_idx]
    est = make_model(model_kind, c, gamma, scaler)
    est.fit(F, Y)
    s = est.decision_function(F)
    empty, person = s[Y == 0], s[Y == 1]
    center = 0.5 * (float(np.median(empty)) + float(np.median(person)))
    scale = max((float(np.median(person)) - float(np.median(empty))) / 4.0, 1e-6)
    enter_raw, exit_raw, tpr, fpr = choose_thresholds(empty, person, 0.005)
    enter = float(value_of(np.array([enter_raw]), center, scale)[0])
    exit_ = float(value_of(np.array([exit_raw]), center, scale)[0])
    return est, center, scale, enter, exit_, tpr, fpr


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--view", default="spec120_all")
    p.add_argument("--model", default="linear", choices=("linear", "rbf"))
    p.add_argument("--C", type=float, default=0.01)
    p.add_argument("--gamma", type=float, default=0.001)
    p.add_argument("--scaler", default="clip", choices=("clip", "standard", "none"))
    p.add_argument("--per-group", type=int, default=800)
    p.add_argument("--stride", type=int, default=3)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    x, y, groups, files, domains, n = load_metadata()
    rows = []
    for dom in sorted(np.unique(domains)):
        t0 = time.time()
        test = np.flatnonzero(domains == dom)
        train_pool = np.flatnonzero(domains != dom)
        # balanced sample inside each training group
        chosen = []
        for name in np.unique(groups[train_pool]):
            idx = train_pool[groups[train_pool] == name]
            take = min(args.per_group, len(idx))
            chosen.append(idx[np.linspace(0, len(idx) - 1, take, dtype=np.int64)])
        train_idx = np.sort(np.concatenate(chosen))
        est, center, scale, enter, exit_, tpr, fpr = fit_bundle(
            args.view, args.model, args.C, args.gamma, args.scaler,
            x, y, groups, train_idx)
        F = build(args.view, x[test].astype(np.float32))
        s = est.decision_function(F)
        v = value_of(s, center, scale)
        rises, pos, windows = replay(v, enter, exit_, 5, 8, args.stride)
        hours = windows * args.stride / 50.0 / 3600.0
        labels = y[test]
        rec = {
            "domain": str(dom), "windows": int(len(test)), "hours": round(hours, 4),
            "empty_windows": int(np.sum(labels == 0)),
            "person_windows": int(np.sum(labels == 1)),
            "state_rises": int(rises),
            "state_rises_per_hour": round(rises / max(hours, 1e-9), 3),
            "positive_fraction": round(float(pos), 4),
            "empty_positive_fraction": round(float(np.mean(v[labels == 0] >= enter)), 4)
            if np.any(labels == 0) else None,
            "person_positive_fraction": round(float(np.mean(v[labels == 1] >= exit_)), 4)
            if np.any(labels == 1) else None,
            "median_value_empty": round(float(np.median(v[labels == 0])), 2)
            if np.any(labels == 0) else None,
            "median_value_person": round(float(np.median(v[labels == 1])), 2)
            if np.any(labels == 1) else None,
            "seconds": round(time.time() - t0, 1),
        }
        rows.append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "view": args.view, "model": args.model, "C": args.C,
        "gamma": args.gamma if args.model == "rbf" else None,
        "scaler": args.scaler, "per_group": args.per_group,
        "stride": args.stride, "rows": rows}, ensure_ascii=False, indent=1),
        encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
