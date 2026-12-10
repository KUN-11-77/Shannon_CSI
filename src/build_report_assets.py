#!/usr/bin/env python3
"""Build every figure and LaTeX table used by the report.

Outputs vector PDF and 300-dpi PNG under ``report/figures`` and booktabs
snippets under ``report/tables``.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / "report"
FIG = OUT / "figures"
TAB = OUT / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.sans-serif": ["Heiti TC", "STHeiti", "DejaVu Sans"],
                     "axes.unicode_minus": False,
                     "font.size": 9, "axes.grid": True, "grid.alpha": 0.25,
                     "figure.dpi": 120, "savefig.bbox": "tight"})



def short_group(name: str) -> str:
    full = name
    s = name.split("/")[-1]
    scene = "公寓" if "公寓" in full else "小会议" if "小会议" in full else "穿墙" if "穿墙" in full else "?"
    cond = "?"
    for token, label in (("金属", "金属"), ("绿植", "绿植"),
                         ("中间房间", "中间房"), ("二堵墙", "二堵墙"),
                         ("一堵墙", "一堵墙"), ("木柜", "木柜"),
                         ("视距", "视距"), ("穿门", "穿门"),
                         ("薄墙", "薄墙"), ("厚墙", "厚墙"), ("2米", "2米"),
                         ("未加干扰", "无干扰")):
        if token in s:
            cond = label
            break
    role = "无人" if ("无人" in s or "none" in s) else "有人"
    pos = ""
    for token, label in (("靠近AP", "近接入点"),
                         ("靠近STA", "近终端"), ("室内STA", "室内终端"),
                         ("室外AP", "室外接入点"), ("AP侧", "接入点侧"),
                         ("STA侧", "终端侧"), ("1.5米", "1.5米")):
        if token in s:
            pos = label
            break
    return f"{scene} {cond} {role} {pos}".strip()

def save(fig, name: str) -> None:
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=300)
    plt.close(fig)
    print("wrote", name)


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def per_fold_from_log(path: Path, models=("rbf", "linear", "logreg")):
    out = {m: {} for m in models}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"fold (\d+) (\w+):.*outer_group=([0-9.]+)", line)
        if m and m.group(2) in out:
            out[m.group(2)][int(m.group(1))] = float(m.group(3))
    return out



def fig_svm():
    from matplotlib.lines import Line2D
    from sklearn.datasets import make_moons
    from sklearn.svm import SVC

    x, y = make_moons(n_samples=160, noise=0.18, random_state=7)
    clf = SVC(kernel="rbf", C=1.0, gamma=0.8, class_weight="balanced").fit(x, y)
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    xx, yy = np.meshgrid(
        np.linspace(x[:, 0].min() - 0.4, x[:, 0].max() + 0.4, 400),
        np.linspace(x[:, 1].min() - 0.4, x[:, 1].max() + 0.4, 400))
    zz = clf.decision_function(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contour(xx, yy, zz, levels=[0], colors=["#222222"], linewidths=1.8)
    ax.scatter(x[y == 0, 0], x[y == 0, 1], s=26, color="#7570b3",
               label="无人（负类）", zorder=3)
    ax.scatter(x[y == 1, 0], x[y == 1, 1], s=26, color="#d95f02",
               label="有人（正类）", zorder=3)
    sv = clf.support_vectors_
    ax.scatter(sv[:, 0], sv[:, 1], s=90, facecolors="none",
               edgecolors="#222222", linewidths=1.0, label="支持向量", zorder=4)
    handles = [
        Line2D([0], [0], marker="o", ls="", ms=6, mfc="#7570b3", mec="none",
               label="无人（负类）"),
        Line2D([0], [0], marker="o", ls="", ms=6, mfc="#d95f02", mec="none",
               label="有人（正类）"),
        Line2D([0], [0], marker="o", ls="", ms=8, mfc="none", mec="#222222",
               label="支持向量"),
        Line2D([0], [0], color="#222222", lw=1.8, label="决策边界"),
    ]
    ax.legend(handles=handles, frameon=False, fontsize=7.5,
              loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4)
    ax.set_xlabel("特征 1")
    ax.set_ylabel("特征 2")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("径向基核支持向量机示意", fontsize=10)
    save(fig, "fig_svm")


def fig_logreg():
    from sklearn.datasets import make_blobs
    from sklearn.linear_model import LogisticRegression

    x, y = make_blobs(n_samples=120, centers=[[-1.4, -0.9], [1.4, 0.9]],
                      cluster_std=0.75, random_state=3)
    clf = LogisticRegression(C=1.0).fit(x, y)
    w, b = clf.coef_[0], clf.intercept_[0]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.4))
    ax1.scatter(x[y == 0, 0], x[y == 0, 1], s=24, color="#7570b3",
                label="无人（负类）")
    ax1.scatter(x[y == 1, 0], x[y == 1, 1], s=24, color="#d95f02",
                label="有人（正类）")
    xmin, xmax = x[:, 0].min() - 0.3, x[:, 0].max() + 0.3
    xs = np.linspace(xmin, xmax, 100)
    ax1.plot(xs, -(w[0] * xs + b) / w[1], color="#222222", lw=1.6,
             label="决策边界 $p=0.5$")
    ax1.set_xlim(xmin, xmax)
    ax1.set_xlabel("特征 1")
    ax1.set_ylabel("特征 2")
    ax1.set_title("(a) 二维特征空间", fontsize=9)
    ax1.legend(frameon=False, fontsize=7, loc="upper center",
               bbox_to_anchor=(0.5, -0.18), ncol=3)
    ax1.set_xticks([])
    ax1.set_yticks([])

    z = np.linspace(-6, 6, 400)
    p = 1.0 / (1.0 + np.exp(-z))
    ax2.plot(z, p, color="#1b9e77", lw=1.8)
    ax2.axhline(0.5, color="#999999", ls="--", lw=0.8)
    ax2.axvline(0, color="#999999", ls="--", lw=0.8)
    ax2.text(0.25, 0.55, "$p=0.5$", fontsize=8, color="#444444")
    ax2.set_xlabel("决策分数 $s$")
    ax2.set_ylabel("存在概率 $p$")
    ax2.set_title("(b) S 型映射", fontsize=9)
    ax2.set_ylim(-0.02, 1.02)
    fig.tight_layout(w_pad=2.0)
    save(fig, "fig_logreg")


def fig_csi_example():
    import sys
    sys.path.insert(0, str(BASE))
    from csi_baseline import load_recording

    root = Path(os.environ.get(
        "CSI_DATASET", str(BASE.parent / "数据集/发出给高校学生"))) / "小会议室场景"
    empty = root / "小会议室_APSTA间距2米_无人_未加干扰_24G频段_开发板2#_0720_122456.txt"
    person = root / "小会议室_APSTA间距2米_活动人员1靠近AP_24G频段_开发板2#_0720_094623.txt"

    def hampel_col(x, w=41, n=2.5):
        half = w // 2
        out = np.empty_like(x)
        for i in range(len(x)):
            lo, hi = max(0, i - half), min(len(x), i + half + 1)
            seg = x[lo:hi]
            med = np.median(seg)
            mad = np.median(np.abs(seg - med))
            sigma = 1.4826 * mad
            out[i] = med if (sigma > 0 and abs(x[i] - med) > n * sigma) else x[i]
        return out

    def rolling_var(x, w=80):
        c = np.concatenate([[0], np.cumsum(x)])
        c2 = np.concatenate([[0], np.cumsum(x * x)])
        n = np.arange(w, len(x) + 1)
        s, s2 = c[n] - c[n - w], c2[n] - c2[n - w]
        return s2 / w - (s / w) ** 2

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5), sharey=True)
    idxs = [13, 27, 33]
    colors = ["#1b9e77", "#d95f02", "#7570b3"]
    for ax, title, path in ((axes[0], "(a) 无人日志", empty),
                            (axes[1], "(b) 有人日志", person)):
        amp, _, _ = load_recording(path, scan_limit=1200)
        amp = np.stack([hampel_col(amp[:, j]) for j in range(amp.shape[1])],
                       axis=1)
        seg = amp[200:1200]
        norm = seg / seg.mean(axis=0, keepdims=True)
        for j, color in zip(idxs, colors):
            var = rolling_var(norm[:, j])
            t = (np.arange(len(var)) + 80) / 50.0
            ax.plot(t, var, color=color, lw=1.0, label=f"子载波 {j + 1}")
        median_var = float(np.median([rolling_var(norm[:, j]) for j in idxs]))
        ax.set_title(f"{title}（中位方差 {median_var:.4f}）", fontsize=8.5)
        ax.set_xlabel("时间（秒）")
        ax.set_xlim(0, t[-1])
        ax.set_yscale("log")
        ax.set_ylim(3e-4, 3e-2)
    axes[0].set_ylabel("80 帧窗口方差（对数刻度）")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3,
               frameon=False, fontsize=8)
    fig.suptitle("同一场景、同一开发板的 80 帧窗口方差（2 米间距，20 秒）",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    save(fig, "fig_csi_example")


def fig_csi_preprocess():
    import sys
    sys.path.insert(0, str(BASE))
    from csi_baseline import load_recording

    root = Path(os.environ.get(
        "CSI_DATASET", str(BASE.parent / "数据集/发出给高校学生"))) / "小会议室场景"
    empty = root / "小会议室_APSTA间距2米_无人_未加干扰_24G频段_开发板2#_0720_122456.txt"
    person = root / "小会议室_APSTA间距2米_活动人员1靠近AP_24G频段_开发板2#_0720_094623.txt"

    def hampel_col(x, w=41, n=2.5):
        half = w // 2
        out = np.empty_like(x)
        for i in range(len(x)):
            lo, hi = max(0, i - half), min(len(x), i + half + 1)
            seg = x[lo:hi]
            med = np.median(seg)
            mad = np.median(np.abs(seg - med))
            sigma = 1.4826 * mad
            out[i] = med if (sigma > 0 and abs(x[i] - med) > n * sigma) else x[i]
        return out

    amp, _, _ = load_recording(empty, scan_limit=3000)
    raw = amp[:, 0]
    filt = hampel_col(raw)
    lo, hi = 2700, 2900
    t = (np.arange(lo, hi) - lo) / 50.0

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.2))
    ax = axes[0]
    ax.plot(t, raw[lo:hi], color="#999999", lw=0.9, label="原始幅度")
    ax.plot(t, filt[lo:hi], color="#1b9e77", lw=1.2, label="Hampel 滤波后")
    peak = int(np.argmax(np.abs(raw[lo:hi] - filt[lo:hi])))
    ax.annotate("孤立异常值", xy=(t[peak], raw[lo + peak]),
                xytext=(t[peak] + 0.35, raw[lo + peak] + 1.5),
                fontsize=8, color="#b34700",
                arrowprops=dict(arrowstyle="->", color="#b34700", lw=0.9))
    ax.set_xlabel("时间（秒）")
    ax.set_ylabel("CSI 幅度")
    ax.set_title("(a) 原始幅度与 Hampel 滤波", fontsize=9)
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    ax.grid(alpha=0.25)

    amp2, _, _ = load_recording(person, scan_limit=700)
    window = amp2[500:580, :]
    norm = window / window.mean(axis=0, keepdims=True)
    ax = axes[1]
    im = ax.imshow(norm.T, aspect="auto", cmap="RdBu_r", vmin=0.75, vmax=1.25,
                   origin="lower")
    ax.set_xlabel("窗口内帧序号")
    ax.set_ylabel("子载波序号")
    ax.set_title("(b) 逐子载波归一化后的 80×38 窗口", fontsize=9)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("归一化幅度", fontsize=8)
    fig.tight_layout(w_pad=2.0)
    save(fig, "fig_csi_preprocess")


def fig_event_threshold():
    labels = ["训练内\n平衡模式", "按组留出\n默认阈值", "按组留出\n99.9% 分位"]
    fa = np.array([1.28, 51.20, 6.42])
    pos = np.array([93.3, 85.4, 80.7])
    colors = ["#8da0cb", "#4a6fa5", "#b8c4dd"]
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 5.0), sharex=True)
    ax = axes[0]
    bars = ax.bar(labels, fa, color=colors, width=0.55, edgecolor="white")
    ax.set_yscale("log")
    ax.set_ylabel("无人误报事件率\n（次/小时，对数刻度）")
    ax.set_title("(a) 无人环境：误报事件率越低越好", fontsize=9)
    for bar, v in zip(bars, fa):
        ax.text(bar.get_x() + bar.get_width() / 2, v * 1.15,
                f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0.8, 120)
    ax.grid(axis="y", alpha=0.25)
    ax = axes[1]
    bars = ax.bar(labels, pos, color=colors, width=0.55, edgecolor="white")
    ax.set_ylim(0, 105)
    ax.set_ylabel("有人正状态比例（%）")
    ax.set_title("(b) 有人环境：正状态比例越高越好", fontsize=9)
    for bar, v in zip(bars, pos):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5,
                f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout(h_pad=1.6)
    save(fig, "fig_event_threshold")


def fig_failure_timeseries():
    import sys
    sys.path.insert(0, str(BASE))
    from csi_baseline import load_recording

    root = Path(os.environ.get(
        "CSI_DATASET", str(BASE.parent / "数据集/发出给高校学生")))
    metal = (root / "小会议室场景" /
             "小会议室_APSTA间距2米_无人_加金属设备在LOS径附近转动_24G频段_开发板1#_0720_113423.txt")
    middle = (root / "公寓场景" /
              "公寓场景_APSTA间距二堵墙_活动人员_在中间房间活动_24G频段_开发板1#_0723_212244.txt")

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.3), sharey=True)
    idxs = [13, 27, 33]
    colors = ["#1b9e77", "#d95f02", "#7570b3"]
    for ax, title, path in ((axes[0], "(a) 小会议室：无人，金属设备转动", metal),
                            (axes[1], "(b) 公寓：二堵墙中间房间有人", middle)):
        amp, _, _ = load_recording(path, scan_limit=800)
        seg = amp[150:650]
        t = np.arange(seg.shape[0]) / 50.0
        for j, color in zip(idxs, colors):
            ax.plot(t, seg[:, j], color=color, lw=0.9, label=f"子载波 {j + 1}")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("时间（秒）")
        ax.set_xlim(0, t[-1])
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("CSI 幅度")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3,
               frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "fig_failure_timeseries")


def fig_feature_upgrade():
    labels = ["120 维", "132 维", "152 维"]
    values = np.array([91.80, 93.36, 93.55])
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    bars = ax.bar(labels, values, color=["#8da0cb", "#6f8fbd", "#4a6fa5"],
                  width=0.52, edgecolor="white")
    ax.set_ylim(90.5, 94.2)
    ax.set_ylabel("按组平衡准确率（%）")
    ax.set_title("不同特征组合的按组五折结果", fontsize=9)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.05,
                f"{v:.2f}%", ha="center", va="bottom", fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save(fig, "fig_feature_upgrade")


def fig_gate_spectrum():
    import sys
    sys.path.insert(0, str(BASE))
    from csi_baseline import load_recording
    from scipy.signal import welch

    root = Path(os.environ.get(
        "CSI_DATASET", str(BASE.parent / "数据集/发出给高校学生")))
    paths = {
        "金属转动": (root / "小会议室场景" /
                 "小会议室_APSTA间距2米_无人_加金属设备在LOS径附近转动_24G频段_开发板1#_0720_113423.txt"),
        "人体活动": (root / "小会议室场景" /
                 "小会议室_APSTA间距2米_活动人员1靠近AP_24G频段_开发板2#_0720_094623.txt"),
        "静态空房": (root / "小会议室场景" /
                 "小会议室_APSTA间距2米_无人_未加干扰_24G频段_开发板2#_0720_122456.txt"),
    }
    colors = {"金属转动": "#d95f02", "人体活动": "#1b9e77", "静态空房": "#7570b3"}
    fig, ax = plt.subplots(figsize=(6.8, 3.5))
    ax.axvspan(0.2, 1.5, color="#999999", alpha=0.10, lw=0)
    for name, path in paths.items():
        amp, _, _ = load_recording(path, scan_limit=1500)
        seg = amp[100:1300]
        x = seg.mean(axis=1)
        x = x - x.mean()
        freqs, power = welch(x, fs=50.0, nperseg=300, noverlap=150)
        mask = (freqs >= 0.05) & (freqs <= 3.0)
        ax.semilogy(freqs[mask], power[mask] + 1e-9, color=colors[name],
                    lw=1.2, label=name)
    ax.set_xlabel("频率（Hz）")
    ax.set_ylabel("功率谱密度（对数刻度）")
    ax.set_title("1200 帧窗口的幅度均值频谱，Welch 估计", fontsize=9)
    ax.set_xlim(0, 3)
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    save(fig, "fig_gate_spectrum")


def fig_gate_effect():
    labels = ["全部空房", "金属转动", "静态空房"]
    before = np.array([9.15, 60.4, 1.00])
    after = np.array([1.61, 7.8, 1.00])
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    ax.bar(x - 0.18, before, width=0.34, color="#8da0cb",
           edgecolor="white", label="门控前")
    ax.bar(x + 0.18, after, width=0.34, color="#4a6fa5",
           edgecolor="white", label="门控后")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("事件率（次/小时，对数刻度）")
    ax.set_title("周期门控前后的空房事件率", fontsize=9)
    for xi, b, a in zip(x, before, after):
        ax.text(xi - 0.18, b * 1.15, f"{b:.2f}", ha="center", va="bottom",
                fontsize=7.5)
        ax.text(xi + 0.18, a * 1.15, f"{a:.2f}", ha="center", va="bottom",
                fontsize=7.5)
    ax.legend(fontsize=8, frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save(fig, "fig_gate_effect")


def fig_failure_full():
    labels = ["公寓 中间房 有人", "小会议 金属 无人", "穿墙 薄墙 无人",
              "公寓 木柜 有人", "小会议 有人1近STA", "小会议 有人2近AP"]
    vals = np.array([57.3, 33.0, 93.7, 100.0, 100.0, 100.0])
    labels = labels[::-1]; vals = vals[::-1]
    colors = ["#d95f02" if "有人" in s else "#7570b3" for s in labels]
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    bars = ax.barh(labels, vals, color=colors, height=0.55, edgecolor="white")
    ax.set_xlim(0, 108)
    ax.set_xlabel("逐组正确率（%）")
    ax.set_title("第 4 折各测试组正确率，幅度统计模型，全量窗口", fontsize=9)
    for bar, v in zip(bars, vals):
        ax.text(v + 1.0, bar.get_y() + bar.get_height() / 2,
                f"{v:.1f}", va="center", fontsize=8)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    save(fig, "fig_failure_full")


def fig_feature_upgrade_full():
    labels = ["幅度统计", "频谱增强", "全特征"]
    values = np.array([91.50, 93.79, 92.07])
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    bars = ax.bar(labels, values, color=["#8da0cb", "#4a6fa5", "#b8c4dd"],
                  width=0.52, edgecolor="white")
    ax.set_ylim(90.5, 94.5)
    ax.set_ylabel("按组平衡准确率（%）")
    ax.set_title("全量按组五折：三种特征方案", fontsize=9)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.05,
                f"{v:.2f}%", ha="center", va="bottom", fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save(fig, "fig_feature_upgrade_full")


def fig_csi_principle():
    from matplotlib.patches import (Arc, Circle, FancyArrowPatch,
                                    FancyBboxPatch)
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)
    ax.axis("off")

    # Room walls
    wall_top, wall_bot = 4.55, 0.45
    x0, x1 = 0.35, 9.65
    ax.plot([x0, x1], [wall_top, wall_top], color="#222222", lw=2.2)
    ax.plot([x0, x1], [wall_bot, wall_bot], color="#222222", lw=2.2)
    for x in np.arange(x0 + 0.25, x1, 0.42):
        ax.plot([x, x + 0.16], [wall_top, wall_top + 0.18],
                color="#222222", lw=1.0)
        ax.plot([x, x + 0.16], [wall_bot, wall_bot - 0.18],
                color="#222222", lw=1.0)

    # AP (right) with Wi-Fi arcs
    ap = (8.85, 2.5)
    ax.add_patch(Circle(ap, 0.11, fc="#222222", ec="#222222"))
    ax.plot([ap[0], ap[0]], [ap[1] - 0.45, ap[1] - 0.11],
            color="#222222", lw=2.0, solid_capstyle="round")
    ax.plot([ap[0] - 0.22, ap[0] + 0.22], [ap[1] - 0.48, ap[1] - 0.48],
            color="#222222", lw=2.0, solid_capstyle="round")
    for r in (0.32, 0.52, 0.72):
        ax.add_patch(Arc(ap, 2 * r, 2 * r, theta1=-55, theta2=55,
                         color="#222222", lw=1.4))
    ax.text(ap[0], ap[1] - 0.85, "AP", ha="center", va="top", fontsize=10)

    # ESP32-C5 (left) as a small board
    dev = (1.15, 2.5)
    ax.add_patch(FancyBboxPatch((dev[0] - 0.34, dev[1] - 0.24), 0.68, 0.48,
                                boxstyle="round,pad=0.03", fc="#eef3f8",
                                ec="#4a6fa5", lw=1.2))
    ax.text(dev[0], dev[1] + 0.05, "ESP32", ha="center", va="center",
            fontsize=7, color="#2d4f7c")
    ax.text(dev[0], dev[1] - 0.14, "C5", ha="center", va="center",
            fontsize=7, color="#2d4f7c")
    ax.text(dev[0], dev[1] - 0.55, "ESP32-C5", ha="center", va="top",
            fontsize=10)

    # Person (center)
    px, py = 5.0, 2.15
    ax.add_patch(Circle((px, py + 0.95), 0.22, fc="#999999", ec="#777777"))
    ax.plot([px, px], [py + 0.72, py + 0.05], color="#999999", lw=8,
            solid_capstyle="round")
    ax.plot([px - 0.28, px + 0.30], [py + 0.50, py + 0.62], color="#999999",
            lw=6, solid_capstyle="round")
    ax.plot([px, px - 0.28], [py + 0.05, py - 0.45], color="#999999", lw=6,
            solid_capstyle="round")
    ax.plot([px, px + 0.28], [py + 0.05, py - 0.45], color="#999999", lw=6,
            solid_capstyle="round")
    ax.text(px, py + 1.35, "人体", ha="center", va="bottom", fontsize=10)

    # Direct path
    ax.add_patch(FancyArrowPatch((dev[0] + 0.40, 2.50), (ap[0] - 0.20, 2.50),
                                 arrowstyle="-|>", mutation_scale=10,
                                 color="#222222", lw=1.6))
    ax.text(4.1, 2.62, "直射路径", ha="center", va="bottom", fontsize=9,
            color="#222222")

    # Reflected paths (wall / floor)
    dashed = dict(arrowstyle="-|>", mutation_scale=8, color="#888888",
                  lw=1.0, linestyle="--")
    paths = [
        [(dev[0] + 0.30, 2.72), (2.60, wall_top - 0.02), (ap[0] - 0.25, 2.72)],
        [(dev[0] + 0.30, 2.28), (3.10, wall_bot + 0.02), (ap[0] - 0.25, 2.28)],
        [(ap[0] - 0.20, 2.70), (7.20, wall_top - 0.02), (dev[0] + 0.40, 2.30)],
        [(ap[0] - 0.20, 2.30), (6.80, wall_bot + 0.02), (dev[0] + 0.40, 2.70)],
    ]
    for pts in paths:
        for a, b in zip(pts[:-1], pts[1:]):
            ax.add_patch(FancyArrowPatch(a, b, **dashed))
    ax.text(2.75, wall_top - 0.28, "墙面反射", ha="left", va="top",
            fontsize=9, color="#666666")
    ax.text(6.95, wall_bot + 0.28, "地面/家具反射", ha="right", va="bottom",
            fontsize=9, color="#666666")

    # Human scattering path
    human = dict(arrowstyle="-|>", mutation_scale=8, color="#d95f02",
                 lw=1.2, linestyle="-.")
    ax.add_patch(FancyArrowPatch((dev[0] + 0.40, 2.35), (px - 0.30, 2.30),
                                 **human))
    ax.add_patch(FancyArrowPatch((px + 0.30, 2.30), (ap[0] - 0.20, 2.35),
                                 **human))
    ax.text(px - 0.55, 1.72, "人体散射/遮挡", ha="right", va="top",
            fontsize=9, color="#b34700")

    ax.text(5.0, 0.05, "接收端观测到多条路径的叠加；人体改变其中部分路径的幅度与相位",
            ha="center", va="bottom", fontsize=9, color="#444444")
    fig.tight_layout()
    save(fig, "fig_csi_principle")


def fig_pipeline():
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig, ax = plt.subplots(figsize=(8.2, 3.0))
    ax.set_xlim(0, 8.0)
    ax.set_ylim(0, 3.0)
    ax.axis("off")
    w, h = 1.55, 0.8
    top = [(1.0, 2.15, "信道状态信息\n228 个整数"),
           (3.0, 2.15, "38 个幅度\n子载波"),
           (5.0, 2.15, "Hampel 滤波\n+ 跳变剔除\n80 帧窗口"),
           (7.0, 2.15, "132 维特征\n时序/频谱")]
    bottom = [(7.0, 0.75, "标准化 +\n逻辑回归"),
              (5.0, 0.75, "0～100 校准\n→ 周期门控\n→ 双阈值"),
              (3.0, 0.75, "迟滞\n计数器"),
              (1.0, 0.75, "状态\n（有人/无人）")]
    for i, (x, y, _) in enumerate(top, 1):
        ax.text(x, y + h / 2 + 0.09, f"第 {i} 步", ha="center", va="bottom",
                fontsize=7, color="#777777")
    for i, (x, y, _) in enumerate(bottom, 5):
        ax.text(x, y - h / 2 - 0.09, f"第 {i} 步", ha="center", va="top",
                fontsize=7, color="#777777")
    for x, y, text in top + bottom:
        ax.add_patch(FancyBboxPatch((x - w/2, y - h/2), w, h,
                                    boxstyle="round,pad=0.03",
                                    fc="#eef3f8", ec="#4a6fa5", lw=1.0))
        ax.text(x, y, text, ha="center", va="center", fontsize=8)
    for x1, x2 in ((1.78, 2.22), (3.78, 4.22), (5.78, 6.22)):
        ax.add_patch(FancyArrowPatch((x1, 2.15), (x2, 2.15), arrowstyle="-|>",
                                     mutation_scale=10, color="#4a6fa5", lw=1.0))
    ax.add_patch(FancyArrowPatch((7.0, 1.75), (7.0, 1.15), arrowstyle="-|>",
                                 mutation_scale=10, color="#4a6fa5", lw=1.0))
    for x1, x2 in ((6.22, 5.78), (4.22, 3.78), (2.22, 1.78)):
        ax.add_patch(FancyArrowPatch((x1, 0.75), (x2, 0.75), arrowstyle="-|>",
                                     mutation_scale=10, color="#4a6fa5", lw=1.0))
    ax.text(0.05, 2.85, "训练、离线回放与串口推理共用同一套流程",
            fontsize=8, color="#444444")
    save(fig, "fig0_pipeline")

def fig_dataset():
    inv = load(BASE / "results/baseline/inventory.json")
    scenes = inv["scenes"]
    names = list(scenes)
    pos = [scenes[s]["positive"] for s in names]
    neg = [scenes[s]["negative"] for s in names]
    hours = [scenes[s]["seconds"] / 3600 for s in names]
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    x = np.arange(len(names))
    ax.bar(x, pos, 0.6, label="有人", color="#d95f02")
    ax.bar(x, neg, 0.6, bottom=pos, label="无人", color="#7570b3")
    for i, h in enumerate(hours):
        ax.text(i, pos[i] / 2, f"{pos[i]} 份", ha="center", va="center",
                fontsize=8, color="white")
        ax.text(i, pos[i] + neg[i] / 2, f"{neg[i]} 份", ha="center", va="center",
                fontsize=8, color="white")
        ax.text(i, pos[i] + neg[i] + 0.8,
                f"共 {pos[i] + neg[i]} 份 / {h:.1f} 小时", ha="center", fontsize=8)
    ax.set_xticks(x, names)
    ax.set_ylabel("日志数")
    ax.set_ylim(0, 31)
    ax.set_title("三类场景的日志数量与采集时长", fontsize=10)
    ax.legend(frameon=False, loc="upper right")
    save(fig, "fig1_dataset")


def fig_reproduction():
    r = load(BASE / "results/baseline/teacher_baseline/teacher_baseline_result.json")
    labels = ["随机 8:2", "按组五折"]
    acc = [r["protocol_random_8_2"]["accuracy"] * 100,
           r["protocol_grouped_5fold"]["accuracy"] * 100]
    ba = [r["protocol_random_8_2"]["balanced_accuracy"] * 100,
          r["protocol_grouped_5fold"]["balanced_accuracy"] * 100]
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    x = np.arange(2)
    ax.bar(x - 0.18, acc, 0.36, label="准确率", color="#1b9e77")
    ax.bar(x + 0.18, ba, 0.36, label="平衡准确率", color="#d95f02")
    for i in range(2):
        ax.text(i - 0.18, acc[i] + 1, f"{acc[i]:.1f}", ha="center", fontsize=9)
        ax.text(i + 0.18, ba[i] + 1, f"{ba[i]:.1f}", ha="center", fontsize=9)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 116)
    ax.set_ylabel("准确率（%）")
    ax.set_title("同一套 41 维特征，仅划分方式不同", fontsize=10)
    ax.text(0.5, 108, "准确率相差约 28 个百分点",
            ha="center", fontsize=8, color="#444444")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13),
              ncol=2, fontsize=8)
    save(fig, "fig2_reproduction")


def fig_features():
    scores = {
        "41 维": load(BASE / "results/model_screen_41_logreg.json"),
        "120 维": load(BASE / "results/model_screen_120_logreg.json"),
    }
    fig, ax = plt.subplots(figsize=(5.8, 3.2))
    x = np.arange(1, 6)
    w = 0.36
    stored = []
    for name, data, color, off in (
            ("41 维", scores["41 维"], "#999999", -w / 2),
            ("120 维", scores["120 维"], "#1b9e77", w / 2)):
        vals = [f["models"]["logreg"]["group_macro_balanced_accuracy"] * 100
                for f in sorted(data["folds"], key=lambda f: f["fold"])]
        stored.append((name, vals))
        ax.bar(x + off, vals, w, label=name, color=color)
        for xi, v in zip(x, vals):
            ax.text(xi + off, v + 1.2, f"{v:.1f}", ha="center", fontsize=7)
    ax.set_xticks(x, ["第 1 折", "第 2 折", "第 3 折", "第 4 折", "第 5 折"])
    ax.set_ylim(0, 112)
    ax.set_ylabel("按组平衡准确率（%）")
    ax.set_title("补充时间结构特征后，五折均有提升", fontsize=10)
    ax.text(0.02, 0.97,
            f"均值：41 维 {np.mean(stored[0][1]):.2f}%，"
            f"120 维 {np.mean(stored[1][1]):.2f}%",
            transform=ax.transAxes, va="top", fontsize=8)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13),
              ncol=2, fontsize=8)
    save(fig, "fig3_features")


def fig_models():
    svm = load(BASE / "results/baseline/optimization_stage2/expanded120.json")
    log = load(BASE / "results/model_screen_120_logreg.json")
    svm_vals = [f["tuned"]["group_macro_balanced_accuracy"] * 100 for f in svm["folds"]]
    log_vals = [f["models"]["logreg"]["group_macro_balanced_accuracy"] * 100
                for f in log["folds"]]
    fig, ax = plt.subplots(figsize=(5.8, 3.2))
    x = np.arange(1, 6)
    w = 0.36
    ax.bar(x - w / 2, svm_vals, w, label="改进支持向量机", color="#1b9e77")
    ax.bar(x + w / 2, log_vals, w, label="逻辑回归", color="#d95f02")
    for off, vals in ((-w / 2, svm_vals), (w / 2, log_vals)):
        for xi, v in zip(x, vals):
            ax.text(xi + off, v + 0.6, f"{v:.1f}", ha="center", fontsize=7)
    ax.set_xticks(x, ["第 1 折", "第 2 折", "第 3 折", "第 4 折", "第 5 折"])
    ax.set_ylim(60, 106)
    ax.set_xlabel("外层折")
    ax.set_ylabel("按组平衡准确率（%）")
    ax.set_title("逻辑回归均值略高，第 4 折两者都明显下降", fontsize=10)
    ax.text(0.02, 0.97,
            f"均值：支持向量机 {np.mean(svm_vals):.2f}%，"
            f"逻辑回归 {np.mean(log_vals):.2f}%",
            transform=ax.transAxes, va="top", fontsize=8)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13),
              ncol=2, fontsize=8)
    save(fig, "fig4_models")


def fig_search():
    grid = load(BASE / "results/baseline/optimization_stage2/expanded120.json")
    bayes = load(BASE / "results/baseline/optimization_stage2/bayes120.json")
    trials = [t["inner_group_macro_ba"] for t in grid["folds"][0]["trials"]]
    # average best-so-far over random orderings of the grid
    rng = np.random.default_rng(42)
    curves = []
    for fold in grid["folds"]:
        s = np.asarray([t["inner_group_macro_ba"] for t in fold["trials"]])
        curves.append(np.mean([np.maximum.accumulate(rng.permutation(s))
                               for _ in range(200)], axis=0))
    grid_curve = np.mean(curves, axis=0) * 100
    bayes_curve = np.mean([np.asarray([h["best_so_far"] for h in f["history"]])
                           for f in bayes["folds"]], axis=0) * 100
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    ax.plot(np.arange(1, len(grid_curve) + 1), grid_curve, label="网格（48 点）",
            color="#7570b3", lw=1.7)
    ax.plot(np.arange(1, len(bayes_curve) + 1), bayes_curve,
            label="贝叶斯（48 次）", color="#d95f02", lw=1.7)
    ax.set_xlabel("内层交叉验证评估次数")
    ax.set_ylabel("内层按组平衡准确率均值（%）")
    ax.legend(frameon=False, loc="lower right")
    save(fig, "fig5_search")


def fig_failure():
    data = load(BASE / "results/model_screen_120_logreg.json")
    fold4 = [f for f in data["folds"] if f["fold"] == 4][0]["models"]["logreg"]
    groups = fold4["per_group"]
    order = np.argsort([g["correct_fraction"] for g in groups])[::-1]
    groups = [groups[i] for i in order]
    names = [short_group(g["group"]) for g in groups]
    vals = [g["correct_fraction"] * 100 for g in groups]
    colors = ["#d95f02" if g["label"] == 1 else "#7570b3" for g in groups]
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    ax.barh(range(len(names)), vals, color=colors)
    for i, v in enumerate(vals):
        ax.text(v + 1.5, i, f"{v:.0f}", va="center", fontsize=8)
    ax.set_yticks(range(len(names)), names, fontsize=8)
    ax.set_xlabel("逐组正确率（%）")
    ax.set_xlim(0, 112)
    ax.set_title("第 4 折只有两个测试组的正确率明显偏低", fontsize=10)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#d95f02", label="有人"),
                       Patch(color="#7570b3", label="无人")],
              frameon=False, loc="upper right", fontsize=8)
    save(fig, "fig6_failure")


def fig_learning():
    d = load(BASE / "results/learning_curve_verified.json")
    sizes = [int(k) for k in d["summary"]]
    ba = [d["summary"][str(s)]["group_macro_balanced_accuracy"] * 100 for s in sizes]
    folds = sorted({r["fold"] for r in d["folds"]})
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.2))
    ax.plot(sizes, ba, "o-", color="#1b9e77", lw=1.8, ms=5, label="五折均值")
    for s, v in zip(sizes, ba):
        if s in (2000, 100000, 1600000):
            ax.text(s, v + 0.1, f"{v:.2f}", ha="center", fontsize=7)
    ax.axvline(100000, color="#d95f02", ls="--", lw=1.0)
    ax.text(110000, min(ba) + 0.05, "采用 10 万窗口",
            color="#d95f02", fontsize=8, va="bottom", ha="left")
    ax.set_xscale("log")
    ax.set_xlabel("训练窗口数")
    ax.set_ylabel("按组平衡准确率（%）")
    ax.set_ylim(min(ba) - 0.25, max(ba) + 0.55)
    ax.set_title("(a) 五折均值", fontsize=9)
    ends = []
    for fold in folds:
        by_size = {r["requested_size"]: r["group_macro_balanced_accuracy"] * 100
                   for r in d["folds"] if r["fold"] == fold}
        line, = ax2.plot(sizes, [by_size[s] for s in sizes], "-o", lw=1.0, ms=3,
                         alpha=0.85)
        ends.append((by_size[sizes[-1]], fold, line.get_color()))
    ax2.axvline(100000, color="#d95f02", ls="--", lw=1.0)
    ax2.set_xscale("log")
    ax2.set_xlabel("训练窗口数")
    ax2.set_title("(b) 各折", fontsize=9)
    ends.sort()
    placed = []
    for y, fold, color in ends:
        label_y = max(y, placed[-1] + 1.9) if placed else y
        placed.append(label_y)
        ax2.text(1.85e6, label_y, f"第 {fold} 折", fontsize=7,
                 va="center", ha="left", color=color)
    ax2.set_xlim(1.5e3, 5.0e6)
    fig.tight_layout()
    save(fig, "fig7_learning")


def fig_event():
    d = load(BASE / "results/fold_event_eval_full.json")
    groups = [g for f in d["folds"] for g in f["groups"]]
    empty = [g for g in groups if g["label"] == 0]
    person = [g for g in groups if g["label"] == 1]
    empty = sorted(empty, key=lambda g: -g["state_rises_per_hour"])
    person = sorted(person, key=lambda g: g["positive_fraction"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 4.7))
    fig.suptitle("按组留出的逐组事件结果", fontsize=11)
    empty_vals = [g["state_rises_per_hour"] for g in empty]
    ax1.barh(range(len(empty)), empty_vals, color="#7570b3")
    for i, v in enumerate(empty_vals):
        ax1.text(max(v, 0.02) * 1.3, i, f"{v:.1f}", va="center", fontsize=7)
    ax1.set_yticks(range(len(empty)), [short_group(g["group"]) for g in empty],
                   fontsize=7.5)
    ax1.set_xlabel("每小时状态上升次数（按组留出）")
    ax1.set_xscale("symlog", linthresh=1)
    ax1.set_title("(a) 无人组：上升次数越低越好", fontsize=9)
    ax1.set_xlim(0, max(empty_vals) * 2.2)
    person_vals = [g["positive_fraction"] * 100 for g in person]
    ax2.barh(range(len(person)), person_vals, color="#d95f02")
    for i, v in enumerate(person_vals):
        ax2.text(v + 1.5, i, f"{v:.0f}", va="center", fontsize=7)
    ax2.set_yticks(range(len(person)), [short_group(g["group"]) for g in person],
                   fontsize=7)
    ax2.set_xlabel("正状态比例（%）")
    ax2.set_xlim(0, 112)
    ax2.set_title("(b) 有人组：正状态比例越高越好", fontsize=9)
    fig.tight_layout(w_pad=3.2, rect=(0, 0, 1, 0.94))
    save(fig, "fig8_event")


def fig_curves():
    meta = load(BASE / "results/event_replay_final_balanced.json")
    wanted = {
        "金属转动（无人）": "加金属设备",
        "绿植摆动（无人）": "绿植",
        "二堵墙中间房间（有人）": "中间房间",
        "视距有人（近处）": "视距无遮挡_活动人员_在AP侧",
    }
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 5.6), sharey=True)
    fig.suptitle("四份典型日志的存在值曲线", fontsize=11)
    for ax, (title, key) in zip(axes.ravel(), wanted.items()):
        rec = next((r for r in meta["logs"] if key in r["file"]), None)
        if rec is None:
            ax.set_title(title + "（缺失）")
            continue
        arr = np.loadtxt(meta["csv"][rec["file"]], delimiter=",", skiprows=1)
        t = np.arange(len(arr)) * 3 / 50.0
        keep = t <= 240
        ax.plot(t[keep], arr[keep, 1], color="#1b9e77", lw=0.9)
        ax.fill_between(t[keep], 0, 100, where=arr[keep, 2] > 0,
                        color="#d95f02", alpha=0.15, step="pre")
        ax.axhline(25, color="#d95f02", ls="--", lw=0.8)
        ax.axhline(17, color="#d95f02", ls=":", lw=0.8)
        ax.set_title(title, fontsize=9)
        ax.set_ylim(0, 105)
        ax.set_xlabel("时间（秒）")
        ax.set_ylabel("存在值")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, "fig9_curves")


def fig_operating():
    d = load(BASE / "results/operating_sweep.json")
    rows = d["grid"]
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    x = [r["empty_events_per_hour"] for r in rows]
    y = [r["person_positive_fraction"] * 100 for r in rows]
    ax.scatter(x, y, s=18, color="#4a6fa5", alpha=0.55, zorder=3)
    ax.set_xscale("log")
    ax.set_xlabel("每小时误报次数（训练内）")
    ax.set_ylabel("有人正状态比例（%）")
    ax.set_title("误报越低，检出越低", fontsize=10)
    ax.text(0.02, 0.03, "每个点为一组阈值与迟滞参数", transform=ax.transAxes,
            fontsize=8, color="#555555")
    mode_names = {"balanced": "平衡模式", "sensitive": "高灵敏模式"}
    offsets = {"balanced": (10, -18), "sensitive": (-8, -22)}
    halign = {"balanced": "left", "sensitive": "right"}
    for mode, color in (("balanced", "#d95f02"), ("sensitive", "#7570b3")):
        cfg = load(BASE / "results/final/model.json")["modes"][mode]
        cx = cfg["in_sample"]["empty_events_per_hour"]
        cy = cfg["in_sample"]["person_positive_fraction"] * 100
        ax.scatter([cx], [cy], marker="*", s=180, color=color, zorder=5)
        ax.annotate(mode_names[mode], (cx, cy), textcoords="offset points",
                    xytext=offsets[mode], ha=halign[mode], fontsize=8,
                    color="#333333")
    ax.set_ylim(44, 101)
    save(fig, "fig10_operating")


def table_dataset():
    inv = load(BASE / "results/baseline/inventory.json")
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"场景 & 日志数 & 有人 & 无人 & 时长（小时） \\", r"\midrule"]
    for name, s in inv["scenes"].items():
        lines.append(f"{name} & {s['logs']} & {s['positive']} & {s['negative']} & "
                     f"{s['seconds']/3600:.2f} \\\\")
    lines += [r"\midrule",
              f"合计 & {inv['logs']} & {inv['positive_logs']} & {inv['negative_logs']} & "
              f"{inv['total_hours']:.2f} \\\\", r"\bottomrule", r"\end{tabular}"]
    (TAB / "tab1_dataset.tex").write_text("\n".join(lines), encoding="utf-8")


def table_reproduction():
    r = load(BASE / "results/baseline/teacher_baseline/teacher_baseline_result.json")
    rows = [("随机 8:2", r["protocol_random_8_2"]),
            ("按组五折", r["protocol_grouped_5fold"])]
    lines = [r"\begin{tabular}{lrr}", r"\toprule",
             r"划分方式 & 准确率（\%） & 平衡准确率（\%） \\", r"\midrule"]
    for name, m in rows:
        lines.append(f"{name} & {m['accuracy']*100:.2f} & {m['balanced_accuracy']*100:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "tab2_reproduction.tex").write_text("\n".join(lines), encoding="utf-8")


def table_features():
    specs = [("41 维", BASE / "results/model_screen_41_logreg.json"),
             ("120 维", BASE / "results/model_screen_120_logreg.json")]
    lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r"特征 & 公寓召回 & 公寓误报 & 会议召回 & 会议误报 & 穿墙召回 & 穿墙误报 \\",
             r"\midrule"]
    for name, path in specs:
        d = load(path)["summary"]["logreg"]
        ps = d["per_scene"]
        lines.append(
            f"{name} & "
            f"{ps['公寓场景']['positive_recall']*100:.1f} & "
            f"{ps['公寓场景']['empty_false_alarm_rate']*100:.1f} & "
            f"{ps['小会议室场景']['positive_recall']*100:.1f} & "
            f"{ps['小会议室场景']['empty_false_alarm_rate']*100:.1f} & "
            f"{ps['穿墙场景']['positive_recall']*100:.1f} & "
            f"{ps['穿墙场景']['empty_false_alarm_rate']*100:.1f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "tab3_features.tex").write_text("\n".join(lines), encoding="utf-8")


def table_models():
    svm = load(BASE / "results/baseline/optimization_stage2/expanded120.json")
    log = load(BASE / "results/model_screen_120_logreg.json")
    rows = [
        ("改进支持向量机", [f["tuned"]["group_macro_balanced_accuracy"] * 100
                          for f in svm["folds"]]),
        ("逻辑回归", [f["models"]["logreg"]["group_macro_balanced_accuracy"] * 100
                                 for f in log["folds"]]),
    ]
    lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r"模型 & 第 1 折 & 第 2 折 & 第 3 折 & 第 4 折 & 第 5 折 & 均值 \\", r"\midrule"]
    for name, row in rows:
        cells = " & ".join(f"{v:.1f}" for v in row)
        lines.append(f"{name} & {cells} & {np.mean(row):.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "tab4_models.tex").write_text("\n".join(lines), encoding="utf-8")


def table_search():
    c = load(BASE / "results/baseline/optimization_stage2/search_comparison.json")
    lines = [r"\begin{tabular}{lrrr}", r"\toprule",
             r"方法 & 外层按组平衡准确率 & 内层最优@16 & 预算 \\", r"\midrule",
             f"扩展网格 & {c['grid_outer_mean']*100:.2f} & "
             f"{c['grid_inner_best_at_16']*100:.2f} & 48 \\\\",
             f"贝叶斯（GP-EI） & {c['bayes_outer_mean']*100:.2f} & "
             f"{c['bayes_inner_best_at_16']*100:.2f} & 48 \\\\",
             r"\bottomrule", r"\end{tabular}"]
    (TAB / "tab5_search.tex").write_text("\n".join(lines), encoding="utf-8")


def table_event():
    ins = load(BASE / "results/event_replay_final_balanced.json")["summary"]
    oof = load(BASE / "results/fold_event_eval_full.json")["summary"]
    strict_path = BASE / "results/fold_event_eval_strict.json"
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"设置 & 无人事件/小时 & 有人正状态比例 & 无人时长（小时） & 有人时长（小时） \\",
             r"\midrule",
             f"120 维模型，训练内（平衡模式） & {ins['empty_events_per_hour']:.2f} & "
             f"{ins['person_mean_positive_fraction']*100:.1f}\\% & "
             f"{ins['empty_hours']:.2f} & {ins['person_hours']:.2f} \\\\",
             f"120 维模型，按组留出，默认阈值 & {oof['empty_events_per_hour']:.2f} & "
             f"{oof['person_mean_positive_fraction']*100:.1f}\\% & "
             f"{oof['empty_hours']:.2f} & {oof['person_hours']:.2f} \\\\"]
    if strict_path.exists():
        st = load(strict_path)["summary"]
        lines.append(f"120 维模型，按组留出，99.9\\% 分位阈值 & {st['empty_events_per_hour']:.2f} & "
                     f"{st['person_mean_positive_fraction']*100:.1f}\\% & "
                     f"{st['empty_hours']:.2f} & {st['person_hours']:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "tab6_event.tex").write_text("\n".join(lines), encoding="utf-8")



def table_random():
    teacher = load(BASE / "results/baseline/teacher_baseline/teacher_baseline_result.json")
    r160 = load(BASE / "results/random_split_120_160.json")
    rall = load(BASE / "results/random_split_120_all.json")
    grouped = load(BASE / "results/model_screen_120_logreg.json")["summary"]["logreg"]
    rows = [
        ("41 维课程基线", "随机 8:2", teacher["protocol_random_8_2"]["accuracy"] * 100,
         teacher["protocol_random_8_2"]["balanced_accuracy"] * 100, 228920),
        ("120 维逻辑回归", "随机 8:2", r160["accuracy"] * 100,
         r160["balanced_accuracy"] * 100, r160["windows_total"]),
        ("120 维逻辑回归", "随机 8:2", rall["accuracy"] * 100,
         rall["balanced_accuracy"] * 100, rall["windows_total"]),
        ("120 维逻辑回归", "按组五折", grouped["window_accuracy"] * 100,
         grouped["window_balanced_accuracy"] * 100, 9440),
    ]
    lines = [r"\begin{tabular}{llrrr}", r"\toprule",
             r"设置 & 划分方式 & 窗口数 & 准确率（\%） & 平衡准确率（\%） \\", r"\midrule"]
    for name, split, acc, ba, n in rows:
        lines.append(f"{name} & {split} & {n:,} & {acc:.2f} & {ba:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "tab7_random.tex").write_text("\n".join(lines), encoding="utf-8")



def fig_learning_curve():
    d = load(BASE / "results/reference/learning_curve_verified.json")
    sizes = [int(s) for s in d["sizes"]]
    ba = [d["summary"][str(s)]["group_macro_balanced_accuracy"] * 100 for s in sizes]
    fig, ax = plt.subplots(figsize=(5.8, 3.4))
    ax.semilogx(sizes, ba, marker="o", color="#1b6ca8", lw=1.6, ms=4)
    ax.axvline(100000, color="#d95f02", ls="--", lw=1.0)
    ax.text(100000 * 1.08, min(ba) + 0.15, "10 万", color="#d95f02",
            fontsize=8, va="bottom")
    ax.set_xlabel("训练窗口数")
    ax.set_ylabel("按组平衡准确率（%）")
    ax.set_title("训练规模对按组平衡准确率的影响", fontsize=9)
    ax.set_ylim(min(ba) - 0.3, max(ba) + 0.3)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    save(fig, "fig_learning_curve")

def main() -> int:
    fig_csi_principle()
    fig_csi_preprocess()
    fig_csi_example()
    fig_svm()
    fig_logreg()
    fig_pipeline()
    fig_reproduction()
    fig_failure_full()
    fig_failure_timeseries()
    fig_feature_upgrade_full()
    fig_gate_spectrum()
    fig_learning_curve()
    table_dataset()
    table_reproduction()
    print("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
