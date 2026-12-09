#!/usr/bin/env python3
"""P0 diagnostic: do long-window temporal features separate metal from people?

Processes a handful of logs (metal, middle room, several person logs, one
static empty log), keeps up to 1200 filtered amplitude frames, and computes
per-window features at 600/1200-frame scales:

  AR(4) residual ratio, autocorrelation peak/lag, dominant frequency,
  across-segment frequency stability, spectral entropy, permutation
  entropy, jump rate, kurtosis/skew.

Features are emitted every ``--every`` accepted windows.  The output is a
small npz for the AUC diagnostic, not a full cache.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import os
import shutil
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
FS = 50.0
EPS = 1e-12


def _ar_ratio(x: np.ndarray, order: int = 4) -> np.ndarray:
    """Per-column AR(order) residual variance ratio (1 - R^2)."""
    out = np.empty(x.shape[1], dtype=np.float64)
    for k in range(x.shape[1]):
        s = x[:, k]
        y = s[order:]
        X = np.column_stack([s[order - 1 - i:-1 - i] for i in range(order)])
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta
        out[k] = np.var(resid) / max(np.var(y), EPS)
    return out


_PATTERN_INDEX = {(0, 1, 2): 0, (0, 2, 1): 1, (1, 0, 2): 2,
                  (1, 2, 0): 3, (2, 0, 1): 4, (2, 1, 0): 5}


def _perm_entropy(series: np.ndarray, order: int = 3) -> float:
    n = len(series)
    if n <= order:
        return 0.0
    counts = np.zeros(6, dtype=np.float64)
    for i in range(n - order + 1):
        pattern = tuple(np.argsort(series[i:i + order], kind="stable"))
        counts[_PATTERN_INDEX[pattern]] += 1
    p = counts / counts.sum()
    return float(-np.sum(p * np.log(p + EPS)) / np.log(6))


def long_features(hist: np.ndarray) -> np.ndarray:
    """Features from the trailing 1200 filtered amplitude frames."""
    feats: list[float] = []
    for L in (600, 1200):
        part = hist[-L:] if len(hist) >= L else hist
        z = part / np.maximum(part.mean(axis=0), EPS)
        zc = z - z.mean(axis=0)
        ar = _ar_ratio(zc)
        power = np.abs(np.fft.rfft(zc, axis=0)) ** 2
        freqs = np.fft.rfftfreq(len(part), d=1.0 / FS)
        p = power[1:] / (power[1:].sum(axis=0) + EPS)
        ent = -np.sum(p * np.log(p + EPS), axis=0) / np.log(p.shape[0])
        dom = freqs[1:][np.argmax(power[1:], axis=0)]

        ac = np.fft.irfft(power, n=len(part), axis=0)
        ac = ac / np.maximum(ac[0], EPS)
        half = max(2, len(part) // 2)
        peak = ac[1:half].max(axis=0)
        lag = ac[1:half].argmax(axis=0) + 1

        seg = np.array_split(zc, 4)
        seg_dom = []
        for s in seg:
            pw = np.abs(np.fft.rfft(s, axis=0)) ** 2
            fr = np.fft.rfftfreq(len(s), d=1.0 / FS)[1:]
            seg_dom.append(fr[np.argmax(pw[1:], axis=0)])
        seg_std = np.std(np.stack(seg_dom), axis=0)

        feats += [
            float(ar.mean()), float(ar.std()),
            float(peak.mean()), float(lag.mean() / half),
            float(dom.mean()), float(dom.std()),
            float(seg_std.mean()),
            float(ent.mean()), float(ent.std()),
        ]
    mean_series = hist[-1200:].mean(axis=1)
    dz = np.abs(np.diff(hist[-1200:] / np.maximum(hist[-1200:].mean(axis=0), EPS),
                        axis=0))
    feats += [
        _perm_entropy(mean_series),
        float(np.mean(dz > 0.2)),
        float(np.mean((mean_series - mean_series.mean()) ** 4)
              / max(mean_series.var() ** 2, EPS) - 3.0),
        float(np.mean((mean_series - mean_series.mean()) ** 3)
              / max(mean_series.std() ** 3, EPS)),
    ]
    return np.array(feats, dtype=np.float64)


def _process(job):
    idx, path_str, max_frames, every = job
    from build_teacher_extended_features import DataPreprocess
    from stage1_teacher_baseline import infer_label, parse_csi_line, recording_group
    from src.diag_longwindow import long_features

    path = Path(path_str)
    tmp = Path("/tmp") / f"longdiag_{idx:02d}"
    tmp.mkdir(parents=True, exist_ok=True)
    cwd = os.getcwd()
    os.chdir(tmp)
    try:
        dp = DataPreprocess(38, 40, 80)
        long_hist = None
        feats = []
        idx_list = []
        frames = window_idx = 0
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                parsed = parse_csi_line(line)
                if parsed is None:
                    continue
                if max_frames and frames >= max_frames:
                    break
                frames += 1
                with contextlib.redirect_stdout(io.StringIO()):
                    teacher = dp.data_preprocess(parsed[0].tolist())
                window = np.asarray(dp.sw.history, dtype=np.float64)
                if len(window) == 80:
                    if long_hist is None:
                        long_hist = deque((row.copy() for row in window), maxlen=1200)
                    else:
                        long_hist.append(window[-1].copy())
                if len(teacher) == 0:
                    continue
                window_idx += 1
                if long_hist is None or len(long_hist) < 1200:
                    continue
                if window_idx % every:
                    continue
                feats.append(long_features(np.asarray(long_hist)))
                idx_list.append(window_idx - 1)
        dp.filted_ampl_fd.close()
    finally:
        os.chdir(cwd)
        shutil.rmtree(tmp, ignore_errors=True)
    x = np.stack(feats).astype(np.float32) if feats else np.empty((0, 22), np.float32)
    return (idx, str(path), x, infer_label(path), recording_group(path),
            frames, window_idx, np.asarray(idx_list, dtype=np.int64))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-frames", type=int, default=20000)
    parser.add_argument("--every", type=int, default=10)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--all-logs", action="store_true")
    parser.add_argument("--output", type=Path,
                        default=BASE / "results/longwindow_pilot.npz")
    args = parser.parse_args()

    from stage1_teacher_baseline import DATASET, discover_logs
    logs = discover_logs(DATASET)
    wanted = list(logs) if args.all_logs else []
    for p in ([] if args.all_logs else logs):
        n = p.name
        if ("金属" in n or "中间房间" in n
                or ("活动人员1靠近STA" in n and "开发板1#" in n)
                or ("活动人员2靠近AP" in n and "开发板1#" in n)
                or ("间距一堵墙_活动人员_在STA侧活动" in n and "开发板1#" in n)
                or ("未加干扰" in n and "开发板1#" in n)
                or ("绿植" in n and "开发板1#" in n)):
            wanted.append(p)
    print(f"selected {len(wanted)} logs")
    jobs = [(i + 1, str(p), args.max_frames, args.every)
            for i, p in enumerate(wanted)]
    xs, ys, gs, fs, wis = [], [], [], [], []
    started = time.time()
    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
        futures = {pool.submit(_process, job): job for job in jobs}
        for fut in as_completed(futures):
            idx, path, x, label, group, frames, accepted, wi = fut.result()
            print(f"[{idx:02d}/{len(jobs)}] {Path(path).name[:48]}: "
                  f"{frames} frames, {accepted} windows, {len(x)} samples", flush=True)
            if len(x):
                xs.append(x); ys.append(np.full(len(x), label, np.int8))
                gs.append(np.full(len(x), group, object))
                fs.append(np.full(len(x), str(path), object))
                wis.append(wi)
    x = np.vstack(xs); y = np.concatenate(ys); g = np.concatenate(gs)
    f = np.concatenate(fs); wi = np.concatenate(wis)
    np.savez_compressed(args.output, x=x, y=y, groups=g, files=f, window_idx=wi)
    print(f"saved {args.output}: {x.shape} in {time.time()-started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
