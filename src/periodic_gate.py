#!/usr/bin/env python3
"""Causal periodic-interference gate for the 152-D presence model.

The gate looks at the trailing 1200 filtered amplitude frames.  A window is
flagged as mechanical interference when all of the following hold:

  dominant frequency (1200 frames)      0.20 - 1.5 Hz
  segment-frequency std (4 segments)    < 0.26
  kurtosis of the mean amplitude series < -0.1
  autocorrelation peak                   < 0.8
  permutation entropy (order 3)          > 0.99

Flags are sampled every 10 accepted windows; the gate turns on when the
trailing 30-sample mean exceeds 0.5.  While on, the caller forces the
presence state to 0 and resets the hysteresis counters.
"""
from __future__ import annotations

import numpy as np

FS = 50.0
EPS = 1e-12
_PATTERN_INDEX = {(0, 1, 2): 0, (0, 2, 1): 1, (1, 0, 2): 2,
                  (1, 2, 0): 3, (2, 0, 1): 4, (2, 1, 0): 5}


def _perm_entropy(series: np.ndarray, order: int = 3) -> float:
    n = len(series)
    if n <= order:
        return 0.0
    counts = np.zeros(6, dtype=np.float64)
    for i in range(n - order + 1):
        counts[_PATTERN_INDEX[tuple(np.argsort(series[i:i + order], kind="stable"))]] += 1
    p = counts / counts.sum()
    return float(-np.sum(p * np.log(p + EPS)) / np.log(6))


def gate_features(hist: np.ndarray) -> dict:
    """Five features from the trailing history (>= 1200 x 38 preferred)."""
    z = hist / np.maximum(hist.mean(axis=0), EPS)
    zc = z - z.mean(axis=0)
    power = np.abs(np.fft.rfft(zc, axis=0)) ** 2
    freqs = np.fft.rfftfreq(len(hist), d=1.0 / FS)
    dom = freqs[1:][np.argmax(power[1:], axis=0)]
    ac = np.fft.irfft(power, n=len(hist), axis=0)
    ac = ac / np.maximum(ac[0], EPS)
    ac_peak = ac[1:max(2, len(hist) // 2)].max(axis=0).mean()
    seg_dom = []
    for seg in np.array_split(zc, 4):
        pw = np.abs(np.fft.rfft(seg, axis=0)) ** 2
        fr = np.fft.rfftfreq(len(seg), d=1.0 / FS)[1:]
        seg_dom.append(fr[np.argmax(pw[1:], axis=0)])
    seg_std = np.std(np.stack(seg_dom), axis=0).mean()
    mean_series = hist.mean(axis=1)
    kurt = float(np.mean((mean_series - mean_series.mean()) ** 4)
                 / max(mean_series.var() ** 2, EPS) - 3.0)
    return {"dom": float(dom.mean()), "seg_std": float(seg_std),
            "kurtosis": kurt, "ac_peak": float(ac_peak),
            "perm_entropy": _perm_entropy(mean_series)}


def is_periodic_interference(feats: dict) -> bool:
    return (0.20 < feats["dom"] < 1.5
            and feats["seg_std"] < 0.26
            and feats["kurtosis"] < -0.1
            and feats["ac_peak"] < 0.8
            and feats["perm_entropy"] > 0.99)
