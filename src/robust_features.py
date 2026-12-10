#!/usr/bin/env python3
"""Data helpers for training the 41-D original baseline.

The 160-column cache from ``src/extract_extra.py`` starts with the course
41-D features: 38 per-subcarrier variances plus mean, std and max.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent.parent
CACHE = BASE / "results/features160_all.npz"


def domain_of(group: str) -> str:
    cond = group.split("/")[-1]
    if cond.startswith("公寓场景"):
        if "视距无遮挡" in cond:
            key = "LOS"
        elif "一堵墙" in cond:
            key = "wall1"
        elif "二堵墙" in cond:
            key = "wall2"
        elif "木柜" in cond:
            key = "cabinet"
        else:
            key = "other"
        return "公寓/" + key
    if cond.startswith("小会议室"):
        if "金属" in cond:
            key = "metal"
        elif "绿植" in cond:
            key = "plant"
        else:
            key = "clean"
        return "会议/" + key
    if "厚墙" in cond:
        return "穿墙/thick"
    if "穿门" in cond:
        return "穿墙/door"
    if "薄墙" in cond:
        return "穿墙/thin"
    return "其他"


def load_metadata(cache: Path = CACHE):
    with np.load(cache, mmap_mode="r", allow_pickle=True) as data:
        groups = data["groups"].astype(str)
        y = data["y"].astype(np.int8)
        files = data["files"].astype(str)
        n = len(y)
        x = data["x"]
    domains = np.asarray([domain_of(g) for g in groups])
    return x, y, groups, files, domains, n


def sample_per_group(groups: np.ndarray, per_group: int, seed: int = 42):
    """Evenly spaced windows inside every acquisition group."""
    rng = np.random.default_rng(seed)
    chosen = []
    for name in np.unique(groups):
        idx = np.flatnonzero(groups == name)
        take = min(per_group, len(idx))
        pos = np.linspace(0, len(idx) - 1, take, dtype=np.int64)
        chosen.append(idx[pos])
    out = np.sort(np.concatenate(chosen))
    if len(out) > per_group * len(np.unique(groups)):
        out = np.sort(rng.choice(out, size=per_group * len(np.unique(groups)),
                                 replace=False))
    return out


def build(view: str, x: np.ndarray) -> np.ndarray:
    if view != "41":
        raise ValueError("only the 41-D original baseline is supported")
    return np.asarray(x[:, :41], dtype=np.float32)
