#!/usr/bin/env python3
"""Train a frozen, no-on-site-calibration presence model.

The default feature view (``spec120``) keeps the 120-D amplitude/temporal
features and adds only the four 80-frame spectral aggregates.  It deliberately
drops the eight 160/300-frame spectral aggregates that made the 132-D model
sensitive to room geometry.

Examples:
    python src/train_robust_svm.py --view spec120 --model rbf \
        --C 1 --gamma 0.001 --per-group 1500 \
        --output results/final/model_spec120_rbf.joblib
    python src/train_robust_svm.py --view spec120 --model linear \
        --C 0.01 --per-group 2500 \
        --output results/final/model_spec120_linear.joblib
"""
from __future__ import annotations

import argparse
import io
import json
import platform
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
from src.robust_features import build, load_metadata, sample_per_group  # noqa: E402
from src.robust_model import make_model, choose_thresholds, value_of  # noqa: E402

# Live-side column spans.  These must reproduce ``build(view, x)`` exactly for
# views that are simple column selections.  Derived views (block stats) are
# not deployable with this simple span layout.
LAYOUTS = {
    "varspan": "0:41,79:120",
    "spec120": "0:120,148:152",
    "spec8": "0:41,152:160",
    "spec120_periodic": "0:120,120:128,148:152",
    "spec120_quality": "0:120,128:138,148:152",
    "spec120_corr": "0:120,138:148,148:152",
    "spec120_all": "0:160",
    "spec8_periodic": "0:41,120:128,152:160",
    "spec8_corr": "0:41,138:148,152:160",
    "spec8_all": "0:41,120:160",
    "spec8_quality": "0:41,128:138,152:160",
    "41": "0:41",
}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--view", choices=sorted(LAYOUTS), default="spec120")
    p.add_argument("--model", choices=("rbf", "linear", "logreg"), default="rbf")
    p.add_argument("--scaler", choices=("clip", "standard", "none"), default="clip")
    p.add_argument("--C", type=float, default=1.0)
    p.add_argument("--gamma", type=float, default=0.001)
    p.add_argument("--per-group", type=int, default=1500)
    p.add_argument("--output", type=Path,
                   default=BASE / "results/final/model_robust.joblib")
    p.add_argument("--target-fpr", type=float, default=0.005,
                   help="maximum empty-window FPR used when picking the enter threshold")
    p.add_argument("--enter-count", type=int, default=5)
    p.add_argument("--exit-count", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    started = time.time()
    x, y, groups, files, domains, n = load_metadata()
    idx = sample_per_group(groups, args.per_group, args.seed)
    X = x[idx].astype(np.float32)
    Y = y[idx].astype(np.int8)
    F = build(args.view, X)
    model = make_model(args.model, args.C, args.gamma, args.scaler)
    model.fit(F, Y)

    scores = np.asarray(model.decision_function(F), dtype=np.float64)
    empty = scores[Y == 0]
    person = scores[Y == 1]
    center = 0.5 * (float(np.median(empty)) + float(np.median(person)))
    scale = max((float(np.median(person)) - float(np.median(empty))) / 4.0, 1e-6)
    enter_raw, exit_raw, tpr, fpr = choose_thresholds(empty, person, args.target_fpr)
    enter_val = float(value_of(np.array([enter_raw]), center, scale)[0])
    exit_val = float(value_of(np.array([exit_raw]), center, scale)[0])

    stream = io.BytesIO()
    joblib.dump(model, stream)
    model_bytes = stream.tell()
    bundle = {
        "model": model,
        "bundle_version": 1,
        "model_type": f"robust_{args.model}",
        "view": args.view,
        "feature_layout": LAYOUTS[args.view],
        "feature_count": int(F.shape[1]),
        "source_feature_count": 160,
        "window_size": 80,
        "C": args.C,
        "gamma": args.gamma if args.model == "rbf" else None,
        "scaler": args.scaler,
        "calibration": {"center": center, "scale": scale,
                        "median_empty": float(np.median(empty)),
                        "median_person": float(np.median(person))},
        "thresholds": {"enter": enter_val, "exit": exit_val,
                       "enter_raw": enter_raw, "exit_raw": exit_raw},
        "hysteresis": {"enter_count": args.enter_count,
                       "exit_count": args.exit_count},
        "training": {
            "cache": str((BASE / "results/features160_all.npz").resolve()),
            "windows": int(len(Y)),
            "per_group": args.per_group,
            "groups": int(len(np.unique(groups[idx]))),
            "domains": int(len(np.unique(domains[idx]))),
            "train_balanced_accuracy_at_zero": float(
                np.mean((scores >= 0) == Y)),
            "train_tpr_at_enter": float(tpr),
            "train_fpr_at_enter": float(fpr),
            "fit_seconds": round(time.time() - started, 2),
            "model_bytes": int(model_bytes),
            "seed": args.seed,
        },
        "environment": {"python": platform.python_version(),
                        "numpy": np.__version__,
                        "scikit_learn": sklearn.__version__},
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.output)
    meta = {k: v for k, v in bundle.items() if k != "model"}
    args.output.with_suffix(".json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({
        "view": args.view, "model": args.model, "C": args.C,
        "gamma": args.gamma if args.model == "rbf" else None,
        "features": int(F.shape[1]), "windows": int(len(Y)),
        "model_bytes": int(model_bytes),
        "calibration": bundle["calibration"],
        "thresholds": bundle["thresholds"],
        "train_tpr_at_enter": round(tpr, 4),
        "train_fpr_at_enter": round(fpr, 4),
        "elapsed_s": round(time.time() - started, 1),
    }, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
