#!/usr/bin/env python3
"""Build every figure and LaTeX table used by the report.

Outputs vector PDF and 300-dpi PNG under ``report/figures`` and booktabs
snippets under ``report/tables``.
"""
from __future__ import annotations

import json
import os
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



def save(fig, name: str) -> None:
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)
    print("wrote", name)

def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))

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
    labels = ["幅度统计", "低时延", "时延优化", "频谱增强", "全特征"]
    values = np.array([91.50, 90.99, 92.69, 93.79, 92.07])
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    bars = ax.bar(labels, values,
                  color=["#8da0cb", "#e6a23c", "#5b8c5a", "#4a6fa5", "#b8c4dd"],
                  width=0.52, edgecolor="white")
    ax.set_ylim(90.0, 94.5)
    ax.set_ylabel("按组平衡准确率（%）")
    ax.set_title("全量按组五折：五种特征方案", fontsize=9)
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
           (7.0, 2.15, "124 维特征\n时序/频谱")]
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

def fig_svm_grid():
    """Heatmap of the five-fold mean inner validation score over C/gamma."""
    d = load(BASE / "results/reference/svm_grid_map.json")["dimensions"]["41"]
    matrix = np.asarray(d["mean_grid_group_ba"]) * 100
    cs = d["grid_C"]
    gs = d["grid_gamma"]
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    im = ax.imshow(matrix, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(gs)))
    gamma_labels = [
        f"${g * 1e4:g}\\times10^{{-4}}$" if g < 1e-3
        else f"${g * 1e3:g}\\times10^{{-3}}$" for g in gs]
    ax.set_xticklabels(gamma_labels)
    ax.set_yticks(range(len(cs)))
    ax.set_yticklabels([f"{c:g}" for c in cs])
    ax.set_xlabel(r"$\gamma$")
    ax.set_ylabel(r"$C$")
    for i in range(len(cs)):
        for j in range(len(gs)):
            ax.text(j, i, f"{matrix[i, j]:.1f}", ha="center", va="center",
                    color="white" if matrix[i, j] < matrix.max() - 4 else "#222222",
                    fontsize=7.5)
    best = np.unravel_index(int(np.argmax(matrix)), matrix.shape)
    ax.add_patch(plt.Rectangle((best[1] - 0.5, best[0] - 0.5), 1, 1,
                               fill=False, edgecolor="#d95f02", lw=1.8))
    fig.colorbar(im, ax=ax, label="内层组宏 BA（%）")
    ax.set_title("课程 41 维 SVM 的 $C/\\gamma$ 网格搜索", fontsize=9)
    fig.tight_layout()
    save(fig, "fig_svm_grid")

def table_classifier_compare():
    """LaTeX table for the 120-D RBF-SVM vs logistic-regression comparison."""
    d = load(BASE / "results/reference/svm_tuning.json")["dimensions"]["120"]
    random = load(BASE / "results/reference/svm_tuning_random.json")
    r = random["dimensions"]["120"]["random_8_2"]
    rows = [("RBF-SVM", d["mean_group_macro_balanced_accuracy"],
             d["mean_window_accuracy"], r["window_accuracy"]),
            ("逻辑回归", d["mean_logreg_group_macro_balanced_accuracy"],
             d["mean_logreg_window_accuracy"], r["logreg_window_accuracy"])]
    lines = [r"\begin{tabular}{lccc}", r"\toprule",
             r"分类器 & 按组五折组宏 BA & 按组五折窗口准确率 & 随机 8:2 准确率 \\",
             r"\midrule"]
    for name, ba, acc, rand in rows:
        lines.append(f"{name} & {ba*100:.2f}\\% & {acc*100:.2f}\\% & "
                     f"{rand*100:.2f}\\% \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "tab_classifier_compare.tex").write_text("\n".join(lines) + "\n",
                                                   encoding="utf-8")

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

def table_svm_course():
    """LaTeX table with per-fold C/gamma and the course-dataset scores."""
    d = load(BASE / "results/reference/svm_tuning_course.json")
    folds = d["dimensions"]["41"]["folds"]

    def gamma_tex(g):
        if g >= 1e-3:
            return f"${g * 1e3:g}\\times10^{{-3}}$"
        return f"${g * 1e4:g}\\times10^{{-4}}$"

    lines = [r"\begin{tabular}{ccccc}", r"\toprule",
             r"折 & 最优 $C$ & 最优 $\gamma$ & 组宏 BA & 窗口准确率 \\",
             r"\midrule"]
    for r in folds:
        lines.append(f"{r['fold']} & {r['C']:g} & {gamma_tex(r['gamma'])} & "
                     f"{r['group_macro_balanced_accuracy']*100:.2f}\\% & "
                     f"{r['window_accuracy']*100:.2f}\\% \\\\")
    mean_ba = np.mean([r["group_macro_balanced_accuracy"] for r in folds])
    mean_acc = np.mean([r["window_accuracy"] for r in folds])
    lines += [r"\midrule",
              f"平均 & -- & -- & {mean_ba*100:.2f}\\% & {mean_acc*100:.2f}\\% \\\\",
              r"\bottomrule", r"\end{tabular}"]
    (TAB / "tab_svm_course.tex").write_text("\n".join(lines), encoding="utf-8")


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
    fig_svm_grid()
    table_dataset()
    table_reproduction()
    table_svm_course()
    table_classifier_compare()
    print("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
