#!/usr/bin/env python3
"""Feature builders and domain metadata for the robustness study.

The 160-column cache from ``src/extract_extra.py`` has this layout:

    0:41    teacher 41-D features: 38 per-subcarrier variances + 3 stats
    41:79   38 per-subcarrier mean absolute differences
    79:117  38 per-subcarrier robust 90-10 spans
    117:120 3 global summaries
    120:128 8 periodicity / burstiness summaries
    128:138 10 signal-quality features
    138:148 10 cross-subcarrier correlation features
    148:160 12 multiscale spectral features

This module adds *identity-free* and *block-summary* views that do not depend
on which physical subcarrier happens to be faded in a new room.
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
    """Evenly spaced windows inside every acquisition group (deterministic)."""
    rng = np.random.default_rng(seed)
    chosen = []
    for name in np.unique(groups):
        idx = np.flatnonzero(groups == name)
        take = min(per_group, len(idx))
        # evenly spaced keeps the whole recording represented
        pos = np.linspace(0, len(idx) - 1, take, dtype=np.int64)
        chosen.append(idx[pos])
    out = np.sort(np.concatenate(chosen))
    if len(out) > per_group * len(np.unique(groups)):
        out = np.sort(rng.choice(out, size=per_group * len(np.unique(groups)),
                                 replace=False))
    return out


def block_stats(a: np.ndarray) -> np.ndarray:
    """Distribution summaries of a (n, 38) per-subcarrier feature block."""
    q = np.percentile(a, [0, 10, 25, 50, 75, 90, 100], axis=1)
    med = q[3]
    mad = np.median(np.abs(a - med[:, None]), axis=1)
    mean = a.mean(axis=1)
    std = a.std(axis=1)
    return np.column_stack([
        mean, std, med,
        q[1], q[2], q[4], q[5], q[6],
        q[6] - q[0], q[4] - q[2], mad,
        mean / (std + 1e-6),
        np.full(len(a), np.sqrt(np.mean((mean - med) ** 2))),
    ]).astype(np.float32)


def sorted_block(a: np.ndarray, count: int = 38) -> np.ndarray:
    """Order statistics of a per-subcarrier block.

    Sorting removes the physical subcarrier identity, so a new room with a
    different faded band still produces a similar distribution shape.
    """
    if count == 38:
        return np.sort(a, axis=1).astype(np.float32)
    qs = np.linspace(0, 100, count)
    return np.percentile(a, qs, axis=1).T.astype(np.float32)


def rank_block(a: np.ndarray) -> np.ndarray:
    """Within-window percentile rank of each subcarrier."""
    order = np.argsort(np.argsort(a, axis=1), axis=1).astype(np.float32)
    return order / max(1, a.shape[1] - 1)


def _concat(parts):
    return np.concatenate([p for p in parts if p is not None], axis=1).astype(np.float32)


def build(name: str, x: np.ndarray) -> np.ndarray:
    """Return one feature matrix for a named view."""
    var = x[:, 0:38]
    diff = x[:, 41:79]
    span = x[:, 79:117]
    teacher = x[:, 0:41]
    if name == "41":
        return teacher
    if name == "120":
        return x[:, 0:120]
    if name == "132":
        return _concat([x[:, 0:120], x[:, 148:160]])
    if name == "41corr":
        return _concat([teacher, x[:, 138:148]])
    if name == "41spec":
        return _concat([teacher, x[:, 148:160]])
    if name == "41qual":
        return _concat([teacher, x[:, 128:138]])
    if name == "41blocks":
        return _concat([teacher, block_stats(diff), block_stats(span)])
    if name == "allblocks":
        return _concat([block_stats(var), block_stats(diff), block_stats(span),
                        x[:, 120:128], x[:, 138:160]])
    if name == "sorted41":
        return _concat([sorted_block(var), teacher[:, 38:41]])
    if name == "sorted120":
        return _concat([sorted_block(var), sorted_block(diff), sorted_block(span),
                        x[:, 117:120]])
    if name == "sortedrobust":
        return _concat([sorted_block(var, 12), sorted_block(diff, 12),
                        sorted_block(span, 12), teacher[:, 38:41],
                        block_stats(var), block_stats(diff), block_stats(span),
                        x[:, 138:148]])
    if name == "robust":
        return _concat([block_stats(var), block_stats(diff), block_stats(span),
                        teacher[:, 38:41], x[:, 128:160]])
    if name == "robust_corr":
        return _concat([block_stats(var), block_stats(diff), block_stats(span),
                        teacher[:, 38:41], x[:, 128:138], x[:, 138:148]])
    if name == "robust_nospec":
        return _concat([block_stats(var), block_stats(diff), block_stats(span),
                        teacher[:, 38:41], x[:, 128:138], x[:, 138:148],
                        x[:, 120:128]])
    if name == "rank_robust":
        return _concat([rank_block(var), rank_block(diff), rank_block(span),
                        block_stats(var), block_stats(diff), block_stats(span),
                        teacher[:, 38:41], x[:, 138:148]])
    if name == "sorted_all":
        return _concat([sorted_block(var), sorted_block(diff), sorted_block(span),
                        block_stats(var), block_stats(diff), block_stats(span),
                        teacher[:, 38:41], x[:, 120:160]])
    if name == "spec120":
        # 120-D plus only the four aggregate spectral features most likely to
        # survive a room change; used for the 132-D ablation.
        return _concat([x[:, 0:120], x[:, 148:152]])
    if name == "varspan":
        return _concat([x[:, 0:41], x[:, 79:120]])
    if name == "vs_diff":
        return _concat([x[:, 0:41], x[:, 41:79], x[:, 79:120]])
    if name == "vs_quality":
        return _concat([x[:, 0:41], x[:, 79:120], x[:, 128:138]])
    if name == "vs_periodic":
        return _concat([x[:, 0:41], x[:, 79:120], x[:, 120:128]])
    if name == "vs_corr":
        return _concat([x[:, 0:41], x[:, 79:120], x[:, 138:148]])
    if name == "spec120_periodic":
        return _concat([x[:, 0:120], x[:, 120:128], x[:, 148:152]])
    if name == "spec120_quality":
        return _concat([x[:, 0:120], x[:, 128:138], x[:, 148:152]])
    if name == "spec120_corr":
        return _concat([x[:, 0:120], x[:, 138:148], x[:, 148:152]])
    if name == "spec120_all":
        return x[:, 0:160]
    if name == "spec8_periodic":
        return _concat([x[:, 0:41], x[:, 120:128], x[:, 152:160]])
    if name == "spec8_corr":
        return _concat([x[:, 0:41], x[:, 138:148], x[:, 152:160]])
    if name == "spec8_all":
        return _concat([x[:, 0:41], x[:, 120:160]])
    if name == "spec8_quality":
        return _concat([x[:, 0:41], x[:, 128:138], x[:, 152:160]])
    if name == "spec4":
        return _concat([teacher, x[:, 148:152]])
    if name == "spec8":
        return _concat([teacher, x[:, 152:160]])
    raise ValueError(f"unknown feature view: {name}")


VIEWS = [
    "41", "41corr", "41spec", "41qual", "41blocks",
    "120", "132", "allblocks", "sorted41", "sorted120",
    "sortedrobust", "robust", "robust_corr", "robust_nospec",
    "rank_robust", "sorted_all", "spec120", "spec4", "spec8",
]
