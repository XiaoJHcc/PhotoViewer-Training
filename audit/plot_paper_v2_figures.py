"""第二卷论文式主叙事的三张主图。

数据口径全部来自 docs/KNOWLEDGE.md（§1 数据性质、§2 七条设计准则、
§4 候选成绩/可用性与余弦分带神谕）与 STATUS.md 仪表盘；本脚本只做排版与标注，
不重算、不改写任何指标口径。

用法（在 Training 仓根 PowerShell 下执行）：
    $env:PYTHONUTF8=1; ../Tools/.venv/Scripts/python.exe audit/plot_paper_v2_figures.py

输出：
    docs/figures/paper_v2_data_and_tournament.png
    docs/figures/paper_v2_architecture_progression.png
    docs/figures/paper_v2_usability_and_bottleneck.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "docs" / "figures"

# 学术克制的低饱和配色：深蓝为现行终版，青灰为中间代，铜色为对照/风险。
INK = "#1f2a37"
MUTED = "#5d6975"
GRID = "#e2e7ec"
PALE = "#e8edf2"
BASE = "#9aa7b4"
STEEL = "#6d8fae"
BLUE = "#2f5f8a"
DEEP = "#17405f"
COPPER = "#b06a3b"
SAND = "#d9c9b3"
GREEN = "#4f7f6a"
MAUVE = "#8a5a6a"


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Microsoft YaHei", "SimHei"],
            "axes.unicode_minus": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.size": 10,
            "axes.titlesize": 13,
            "axes.labelsize": 9.5,
            "axes.edgecolor": "#46515c",
            "axes.linewidth": 0.8,
            "axes.labelcolor": INK,
            "xtick.color": "#46515c",
            "ytick.color": "#46515c",
            "xtick.labelsize": 8.6,
            "ytick.labelsize": 8.8,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "grid.color": GRID,
            "grid.linewidth": 0.7,
            "grid.linestyle": "-",
            "legend.frameon": False,
            "legend.fontsize": 8.2,
            "lines.solid_capstyle": "round",
        }
    )


def clean_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#46515c")
    ax.spines["bottom"].set_color("#46515c")
    ax.set_axisbelow(True)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.7)


def panel_header(ax: plt.Axes, tag: str, title: str, subtitle: str) -> None:
    ax.set_title(f"{tag}｜{title}", loc="left", fontsize=13, fontweight="bold", color=INK, pad=25)
    ax.annotate(
        subtitle,
        xy=(0.0, 1.0),
        xycoords="axes fraction",
        xytext=(0, 5),
        textcoords="offset points",
        ha="left",
        va="bottom",
        fontsize=8.4,
        color=MUTED,
    )


def save(fig: plt.Figure, name: str) -> Path:
    path = FIG_DIR / name
    fig.savefig(path, dpi=220, bbox_inches="tight", pad_inches=0.28)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 图 1：数据生成结构与标尺性质
# ---------------------------------------------------------------------------

PYRAMID = [
    # 名称, 组数, 占比, HUMAN 预期区间
    ("5★  最高价值", 606, 2.4, None),
    ("≥4★  艺术取舍", 1403, 5.5, (5, 10)),
    ("≥3★  场景代表", 3269, 12.9, (10, 20)),
    ("≥2★  初具美学", 6507, 25.7, (20, 40)),
    ("≥1★  基础筛选", 11696, 46.2, (40, 65)),
    ("全部照片", 25302, 100.0, None),
]

VARIANCE_BLIND = [("场间", 14.7, DEEP), ("段间", 34.1, STEEL), ("段内张间", 51.2, PALE)]
VARIANCE_EVENT = [("段间", 2.2, STEEL), ("段内张间", 97.8, PALE)]

CAUSES = [
    ("双图均清晰\n构图 / 瞬间 / 去重淘汰", 56.4, BLUE, "56.4%"),
    ("其余未细分\n混合成因", 35.1, "#b9c4cf", "35.1%"),
    ("明显手抖差", 8.2, COPPER, "8.2%"),
    ("真清糊 / 失焦差", 0.3, "#d9a273", "0.3%"),
]


def figure_data_and_tournament() -> Path:
    fig = plt.figure(figsize=(16.4, 9.4))
    gs = fig.add_gridspec(
        2,
        2,
        width_ratios=[0.98, 1.34],
        height_ratios=[0.94, 1.06],
        wspace=0.30,
        hspace=0.62,
    )
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 1])

    # ---- A：逐级晋级金字塔 ----
    clean_axes(ax_a, "x")
    colors = ["#cfdbe6", "#b3c7d8", "#8faec7", "#5f88ac", "#35618a", "#17456e"]
    ys = np.arange(len(PYRAMID))[::-1]
    for y, (name, count, pct, expected), color in zip(ys, PYRAMID, colors):
        ax_a.barh(y, pct, height=0.52, color=color, edgecolor="white", linewidth=0.6, zorder=3)
        label = f"{count:,} 组 · {pct:.1f}%"
        if pct >= 99:
            ax_a.text(pct - 1.5, y, label, ha="right", va="center", fontsize=9, color="white", fontweight="bold")
        else:
            text = label
            if "≥3★" in name:
                text = label + "（产品代表分界）"
            ax_a.text(pct + 1.0, y, text, ha="left", va="center", fontsize=8.6, color=INK)
        if expected is not None:
            lo, hi = expected
            ax_a.plot([lo, hi], [y + 0.335, y + 0.335], color=COPPER, lw=1.15, zorder=4)
            for x in (lo, hi):
                ax_a.plot([x, x], [y + 0.295, y + 0.375], color=COPPER, lw=1.05, zorder=4)
            ax_a.text(hi + 1.5, y + 0.335, f"HUMAN {lo}–{hi}%", ha="left", va="center", fontsize=7.2, color="#8f6036")

    ax_a.axvline(12.5, color=COPPER, lw=0.9, ls=(0, (2, 3)), alpha=0.55, zorder=1)
    ax_a.text(
        13.2,
        5.46,
        "理想 1/8 = 12.5%",
        fontsize=7.2,
        color=COPPER,
        va="center",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.82),
    )
    ax_a.set_xlim(0, 102)
    ax_a.set_ylim(-0.72, 5.78)
    ax_a.set_yticks(ys, [p[0] for p in PYRAMID])
    ax_a.set_xlabel("占全库 25,302 组的比例")
    ax_a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax_a.set_xticks([0, 20, 40, 60, 80])
    ax_a.text(
        0.0,
        -0.105,
        "0★ 13,606 组（53.8%）：基础画质淘汰与同机位雷同落败的复合语义，不等于绝对废片。",
        transform=ax_a.transAxes,
        fontsize=7.9,
        color=MUTED,
    )
    panel_header(
        ax_a,
        "A",
        "全库 25,302 组的逐级晋级金字塔",
        "组 = 同一次快门的 RAW/HEIF/JPG 合一；区间线为 HUMAN 标称预期",
    )

    # ---- B：方差分解 ----
    clean_axes(ax_b, "x")
    ax_b.set_xlim(0, 100)
    ax_b.set_ylim(-0.62, 1.62)
    ax_b.set_xticks([])
    bar_h = 0.38
    left = 0.0
    for name, share, color in VARIANCE_BLIND:
        ax_b.barh(1, share, left=left, height=bar_h, color=color, edgecolor="white", linewidth=1.2, zorder=3)
        if share > 9:
            ax_b.text(
                left + share / 2,
                1,
                f"{name}\n{share:.1f}%",
                ha="center",
                va="center",
                fontsize=8.6,
                color="white" if color in (DEEP, STEEL) else INK,
            )
        left += share
    left = 0.0
    for name, share, color in VARIANCE_EVENT:
        ax_b.barh(0, share, left=left, height=bar_h, color=color, edgecolor="white", linewidth=1.2, zorder=3)
        if share > 9:
            ax_b.text(
                left + share / 2,
                0,
                f"{name}\n{share:.1f}%",
                ha="center",
                va="center",
                fontsize=8.6,
                color=INK if color == PALE else "white",
            )
        left += share
    ax_b.annotate(
        "2.2%",
        xy=(2.2, bar_h / 2),
        xytext=(2.2, 0.50),
        ha="center",
        va="center",
        fontsize=8.6,
        color=STEEL,
        arrowprops=dict(arrowstyle="-", color=STEEL, lw=0.8),
    )
    ax_b.text(
        50,
        0.50,
        "段间份额  34.1%  vs  2.2%   （15.5×）",
        ha="center",
        va="center",
        fontsize=9.6,
        color=COPPER,
    )
    ax_b.set_yticks(
        [1, 0],
        ["跨场盲评真实水准\n(abs_set 200 张盲评样本)", "原事件锦标赛星级\n(25,302 组)"],
    )
    ax_b.text(
        0.0,
        -0.24,
        "原星把 97.8% 的差异留在段内：各场景雨露均沾，分数被局部窗口归一化。\n"
        "盲评揭示段间仍有 34.1% 的真实水准差，单靠段内偏移吸收不掉。",
        transform=ax_b.transAxes,
        fontsize=8.2,
        color=MUTED,
        linespacing=1.5,
    )
    panel_header(
        ax_b,
        "B",
        "方差分解：盲评真尺 vs 原星锦标赛",
        "同一批照片，两种真值对\u201c差异来自哪里\u201d的回答完全不同",
    )

    # ---- C：近重淘汰对的真实成因 ----
    clean_axes(ax_c, "x")
    ys_c = np.arange(len(CAUSES))[::-1]
    for y, (name, share, color, label) in zip(ys_c, CAUSES):
        ax_c.barh(y, max(share, 0.35), height=0.50, color=color, edgecolor="white", linewidth=0.6, zorder=3)
        if share > 1.0:
            ax_c.text(max(share, 0.35) + 1.2, y, label, ha="left", va="center", fontsize=8.8, color=INK)
    ax_c.annotate(
        "0.3%（仅约二十对，\n视觉上已接近零宽）",
        xy=(0.35, 0),
        xytext=(4.0, 0.02),
        ha="left",
        va="center",
        fontsize=7.6,
        color="#9a6b3f",
        arrowprops=dict(arrowstyle="->", color="#c08a5e", lw=0.8, shrinkA=0, shrinkB=2),
    )
    ax_c.text(
        58,
        0.92,
        "cos≥0.98 子集（n = 1,010 对）\n"
        "34.4% 为物理全等连拍\n"
        "→ 只能随机平局，不能当模糊标签",
        ha="left",
        va="center",
        fontsize=8.2,
        color="#5a4a36",
        linespacing=1.55,
        bbox=dict(boxstyle="round,pad=0.55", fc="#faf7f1", ec="#d9c9b3", lw=0.9),
    )
    ax_c.set_xlim(0, 100)
    ax_c.set_ylim(-0.62, 3.62)
    ax_c.set_yticks(ys_c, [c[0] for c in CAUSES])
    ax_c.set_xlabel("占 cos≥0.95 近重淘汰对的比例（n = 6,841 对）")
    ax_c.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax_c.set_xticks([0, 20, 40, 60, 80, 100])
    panel_header(
        ax_c,
        "C",
        "幸存库近重淘汰对的真实成因",
        "同段 cos≥0.95 的 0★ vs ≥1★ 对：0★ 的主体是清晰片之间的局部胜负",
    )

    return save(fig, "paper_v2_data_and_tournament.png")


# ---------------------------------------------------------------------------
# 图 2：架构演进、余弦分带与双标尺
# ---------------------------------------------------------------------------

AP_ROWS = [
    # 名称, AP, 相对基线 delta 文本, 闭合率文本, 颜色, Bootstrap 区间（未舍入基线 0.206163 + CI）
    ("迭代 7 双图文合流 dec（终版）", 0.2347, "+2.86pt  [+1.47, +4.43]", "闭合 11.15%（+42.3%）", DEEP, (0.2208, 0.2504)),
    ("迭代 7 双图文合流 orig", 0.2325, "+2.64pt  [+1.27, +4.13]", "闭合 10.90% · Golden 0.6524", BLUE, (0.2189, 0.2475)),
    ("迭代 6  + 同段 CLIP 光影分", 0.2314, "+2.52pt  [+1.35, +3.78]", "闭合 10.77%", STEEL, (0.2196, 0.2440)),
    ("迭代 3  软槽 + 焦点画质 + 赛制", 0.2265, "+2.03pt  [+0.62, +3.67]", "闭合 10.20%", "#7fa3c2", (0.2123, 0.2429)),
    ("单图基线 baseline_joint", 0.2062, "—", "闭合 7.84%（参照）", BASE, None),
    ("随机下限", 0.1387, "—", "闭合 0%", "#b8c0c8", None),
]

BANDS = [
    ("0.00–0.73\n跨对象 / 光影", 0.638, 0.650, 0.668, "+2.9pt"),
    ("0.73–0.88\n同地换视角 / 焦段", 0.595, 0.609, 0.622, "+2.6pt"),
    ("0.88–0.95\n同景换构图", 0.591, 0.617, 0.626, "+3.5pt"),
    ("0.95–0.98\n近同机位微调", 0.569, 0.585, 0.594, "+2.4pt"),
    ("≥0.98\n极相似连拍", 0.533, 0.547, 0.594, "+6.1pt"),
]


def figure_architecture_progression() -> Path:
    fig = plt.figure(figsize=(14.8, 15.0))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.30, 1.00, 1.10], hspace=0.58)

    # ---- A：AP 演进 ----
    ax_a = fig.add_subplot(gs[0])
    clean_axes(ax_a, "x")
    ax_a.set_xlim(0.130, 0.256)
    ax_a.set_ylim(-0.70, 5.70)
    ax_a.axvline(0.2062, color=BASE, lw=1.1, ls=(0, (3, 3)), zorder=1)
    ys = np.arange(len(AP_ROWS))[::-1]
    tick_labels = []
    for y, (name, ap, delta, closure, color, ci) in zip(ys, AP_ROWS):
        if ci is not None:
            lo, hi = ci
            ax_a.errorbar(
                ap,
                y,
                xerr=[[ap - lo], [hi - ap]],
                fmt="o",
                ms=8.2,
                mfc=color,
                mec="white",
                mew=1.1,
                ecolor=color,
                elinewidth=2.0,
                capsize=4.5,
                capthick=1.4,
                zorder=4,
            )
        else:
            ax_a.plot(ap, y, "o", ms=8.0, mfc=color, mec="white", mew=1.1, zorder=4)
        tick_labels.append(f"{name}\nAP {ap:.4f}")
        if delta != "—":
            ax_a.text(ap, y + 0.285, delta, ha="center", va="center", fontsize=7.8, color=color)
            ax_a.text(ap, y - 0.285, closure, ha="center", va="center", fontsize=7.6, color=MUTED)
        else:
            ax_a.text(ap, y - 0.285, closure, ha="center", va="center", fontsize=7.6, color=MUTED)
    ax_a.set_yticks(ys, tick_labels)
    ax_a.set_xlabel("整场 AP≥3（14 场事件三折嵌套留出，事件宏平均）")
    ax_a.set_xticks([0.14, 0.16, 0.18, 0.20, 0.22, 0.24, 0.25])
    ax_a.text(
        0.2062,
        5.52,
        "单图基线 0.2062",
        ha="center",
        va="top",
        fontsize=7.4,
        color=BASE,
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85),
    )
    ax_a.text(
        0.0,
        -0.195,
        "随机 0.1387 · 完美上限 1.000 · 闭合率 = (AP - 0.1387) / (1 - 0.1387)；"
        "误差棒为相对单图基线的 95% 配对 Bootstrap 区间（映射回 AP 轴）。",
        transform=ax_a.transAxes,
        fontsize=7.8,
        color=MUTED,
    )
    panel_header(
        ax_a,
        "A",
        "14 场训练留出的 AP≥3 演进与配对 Bootstrap 提升",
        "四档召回、Golden 与浅景深同步抬升；所有提升区间严格不跨零",
    )

    # ---- B：余弦分带 ----
    ax_b = fig.add_subplot(gs[1])
    clean_axes(ax_b, "y")
    x = np.arange(len(BANDS))
    width = 0.245
    series = [
        ("单图基线", [b[1] for b in BANDS], BASE),
        ("迭代 6（c1_dec）", [b[2] for b in BANDS], STEEL),
        ("迭代 7 终版（i7_dec）", [b[3] for b in BANDS], DEEP),
    ]
    for k, (label, vals, color) in enumerate(series):
        offset = (k - 1) * width
        ax_b.bar(x + offset, vals, width=width, color=color, edgecolor="white", linewidth=0.8, label=label, zorder=3)
        for xi, v in zip(x + offset, vals):
            ax_b.text(xi, v + 0.0028, f"{v:.3f}", ha="center", va="bottom", fontsize=7.0, color=color)
    for xi, band in zip(x, BANDS):
        ax_b.text(xi, 0.690, band[4], ha="center", va="center", fontsize=8.4, color=COPPER, fontweight="bold")
    ax_b.axhline(0.500, color=MUTED, lw=1.0, ls=(0, (4, 3)), zorder=2)
    ax_b.text(
        0.5,
        0.504,
        "随机 0.500",
        ha="center",
        va="bottom",
        fontsize=7.4,
        color=MUTED,
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.92),
        zorder=5,
    )
    ax_b.set_xticks(x, [b[0] for b in BANDS])
    ax_b.set_xlim(-0.56, 4.66)
    ax_b.set_ylim(0.478, 0.700)
    ax_b.set_yticks([0.50, 0.55, 0.60, 0.65, 0.70])
    ax_b.set_ylabel("同段二选一准确率")
    ax_b.set_xlabel("同段对的 DINO 余弦分带")
    panel_header(
        ax_b,
        "B",
        "段内五个余弦分带的二选一准确率齐升",
        "柱序：单图基线（灰）→ 迭代 6（青）→ 迭代 7 终版（深蓝）；铜色为终版相对基线的净增",
    )

    # ---- C：关键切片与双标尺 ----
    gs_c = gs[2].subgridspec(1, 3, width_ratios=[1.32, 0.82, 1.24], wspace=0.46)
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    ax_c2 = fig.add_subplot(gs_c[0, 1])
    gs_c3 = gs_c[0, 2].subgridspec(2, 1, hspace=0.85)
    ax_c3a = fig.add_subplot(gs_c3[0, 0])
    ax_c3b = fig.add_subplot(gs_c3[1, 0])

    # C1：浅景深特写
    clean_axes(ax_c1, "y")
    xd = [0, 1, 2, 3]
    yd = [0.573, 0.621, 0.679, 0.748]
    ax_c1.plot(xd[:3], yd[:3], marker="o", ms=7.5, mfc=DEEP, mec="white", mew=1.0, color=DEEP, lw=1.9, zorder=3)
    ax_c1.plot(xd[2:], yd[2:], marker="D", ms=7.0, mfc="white", mec=COPPER, mew=1.7, color=COPPER, lw=1.4, ls=(0, (3, 2)), zorder=3)
    for xi, yi in zip(xd, yd):
        ax_c1.text(xi, yi + 0.011, f"{yi:.3f}", ha="center", va="bottom", fontsize=8.2, color=INK)
    ax_c1.text(0.5, 0.606, "+4.8pt", ha="center", fontsize=7.8, color=COPPER)
    ax_c1.text(1.5, 0.660, "+5.8pt", ha="center", fontsize=7.8, color=COPPER)
    ax_c1.text(1.0, 0.560, "融合 / 赛制读法", ha="center", fontsize=7.4, color=MUTED)
    ax_c1.text(2.5, 0.700, "脱窗读法", ha="center", fontsize=7.4, color=COPPER)
    ax_c1.set_xticks(xd, ["迭代 3\n软槽 + 焦点", "迭代 4.1\n散景解耦", "迭代 7\n双图文终版", "脱窗单图\nGlobal"])
    ax_c1.set_ylim(0.548, 0.786)
    ax_c1.set_yticks([0.55, 0.60, 0.65, 0.70, 0.75])
    ax_c1.set_ylabel("浅景深 1–3★ 准确率")
    ax_c1.set_title("C1｜浅景深特写：0.573 → 0.679", loc="left", fontsize=10.2, fontweight="bold", color=INK, pad=10)
    ax_c1.text(0.0, -0.30, "脱窗单图再高 6.9pt：赛制读法保覆盖，脱窗读法挑硬实力。", transform=ax_c1.transAxes, fontsize=7.4, color=MUTED)

    # C2：Golden
    clean_axes(ax_c2, "y")
    ax_c2.bar([0, 1], [0.592, 0.652], width=0.52, color=[BASE, DEEP], edgecolor="white", linewidth=0.8, zorder=3)
    for xi, yi in zip([0, 1], [0.592, 0.652]):
        ax_c2.text(xi, yi + 0.003, f"{yi:.3f}", ha="center", va="bottom", fontsize=8.6, color=INK)
    ax_c2.annotate(
        "",
        xy=(1.0, 0.666),
        xytext=(0.0, 0.666),
        arrowprops=dict(arrowstyle="->", color=COPPER, lw=1.2, shrinkA=0, shrinkB=0),
    )
    ax_c2.text(0.5, 0.670, "+6.1pt", ha="center", va="bottom", fontsize=8.4, color=COPPER)
    ax_c2.set_xticks([0, 1], ["单图基线", "迭代 7 orig"])
    ax_c2.set_ylim(0.555, 0.687)
    ax_c2.set_yticks([0.56, 0.59, 0.62, 0.65])
    ax_c2.set_ylabel("同团异星对准确率")
    ax_c2.set_title("C2｜Golden 盲评团：0.592 → 0.652", loc="left", fontsize=10.2, fontweight="bold", color=INK, pad=10)
    ax_c2.text(0.0, -0.30, "974 对同团盲评异星对；考卷永久不入训，只作破窗裁判。", transform=ax_c2.transAxes, fontsize=7.4, color=MUTED)

    # C3：同权重双标尺（以稳健版 i7_orig 为例）
    clean_axes(ax_c3a, "y")
    vals = [29.9, 20.4]
    ax_c3a.bar([0, 1], vals, width=0.50, color=[COPPER, BLUE], edgecolor="white", linewidth=0.8, zorder=3)
    for xi, yi in zip([0, 1], vals):
        ax_c3a.text(xi, yi + 0.7, f"{yi:.1f}%", ha="center", va="bottom", fontsize=8.4, color=INK)
    ax_c3a.annotate(
        "-9.5pt",
        xy=(1, 26.5),
        xytext=(0.5, 27.0),
        ha="center",
        fontsize=7.8,
        color=BLUE,
    )
    ax_c3a.set_xticks([0, 1], ["Global", "Prog10"])
    ax_c3a.set_ylim(0, 35)
    ax_c3a.set_yticks([0, 10, 20, 30])
    ax_c3a.set_ylabel("段间方差占比 %")
    ax_c3a.set_title("C3｜同一权重双标尺（i7_orig）", loc="left", fontsize=10.2, fontweight="bold", color=INK, pad=10)
    ax_c3a.text(1.46, 33.2, "越低越稳", ha="right", fontsize=7.2, color=MUTED)
    ax_c3a.text(0.5, 5.5, "Prog10 胜", ha="center", fontsize=7.2, color=BLUE)

    clean_axes(ax_c3b, "y")
    vals2 = [0.680, 0.666]
    ax_c3b.bar([0, 1], vals2, width=0.50, color=[COPPER, BLUE], edgecolor="white", linewidth=0.8, zorder=3)
    for xi, yi in zip([0, 1], vals2):
        ax_c3b.text(xi, yi + 0.0012, f"{yi:.3f}", ha="center", va="bottom", fontsize=8.4, color=INK)
    ax_c3b.annotate(
        "+1.4pt",
        xy=(0, 0.6875),
        xytext=(0.5, 0.6875),
        ha="center",
        fontsize=7.8,
        color=COPPER,
    )
    ax_c3b.set_xticks([0, 1], ["Global", "Prog10"])
    ax_c3b.set_ylim(0.645, 0.692)
    ax_c3b.set_yticks([0.65, 0.66, 0.67, 0.68])
    ax_c3b.set_ylabel("跨场同屏 absΔ≥2")
    ax_c3b.text(1.46, 0.6895, "越高越强", ha="right", fontsize=7.2, color=MUTED)
    ax_c3b.text(0.5, 0.651, "Global 胜", ha="center", fontsize=7.2, color=COPPER)
    ax_c3b.text(
        0.0,
        -0.42,
        "段间方差看代表覆盖，跨场同屏看跨段硬实力：同一权重、两种读出，各司其职。",
        transform=ax_c3b.transAxes,
        fontsize=7.4,
        color=MUTED,
    )

    return save(fig, "paper_v2_architecture_progression.png")


# ---------------------------------------------------------------------------
# 图 3：实际可用性与瓶颈瀑布
# ---------------------------------------------------------------------------

BUDGET = {
    "perfect": ([12.5, 20, 100], [91.1, 100, 100]),
    "i7_5": ([0, 12.5, 20, 25, 35, 50, 60, 70], [0, 27.0, 40.5, 52.6, 65.7, 77.0, 82.8, 89.0]),
    "i7_3": ([0, 12.5, 20, 25, 35, 50, 62.2, 70], [0, 25.2, 35.0, 43.6, 55.0, 69.5, 80.0, 85.8]),
    "base_3": ([0, 12.5, 20, 25, 35, 50, 65.2], [0, 21.1, 31.8, 37.1, 48.5, 64.8, 80.0]),
}

BOTTOM_CUT = {
    "x": ["砍最低 30%\n(150 / 500 张)", "砍最低 40%\n(200 / 500 张)", "砍最低 50%\n(250 / 500 张)"],
    "zero": [36.0, 46.4, 57.5],
    "ge3": [13.1, 21.3, 28.9],
    "five": [9.8, 15.8, 20.2],
}

WATERFALL = [
    # 标签, 下沿, 上沿, 类型
    ("当前\n0.231", 0.0, 0.2314, "base"),
    ("cos≥0.95\n连拍", 0.2314, 0.2804, "fine"),
    ("0.88–0.95\n同景构图", 0.2804, 0.3731, "fine"),
    ("同景细比\n小计", 0.0, 0.3731, "sub_fine"),
    ("0.73–0.88\n换视角", 0.3731, 0.5270, "cross"),
    ("cos<0.73\n跨对象", 0.5270, 0.8003, "cross"),
    ("段内神谕\n小计", 0.0, 0.8003, "sub_cross"),
    ("残差\n未分解", 0.8003, 1.0, "resid"),
]


def figure_usability_and_bottleneck() -> Path:
    fig = plt.figure(figsize=(16.0, 10.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.08, 1.0], hspace=0.60, wspace=0.25)
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])

    # ---- A：预算—召回曲线 ----
    clean_axes(ax_a, "both")
    ax_a.set_xlim(0, 100)
    ax_a.set_ylim(0, 103)
    ax_a.plot([0, 100], [0, 100], color=BASE, lw=1.25, ls=(0, (4, 3)), label="随机：召回 ≈ 预算比例", zorder=2)
    ax_a.plot(
        BUDGET["perfect"][0],
        BUDGET["perfect"][1],
        color=GREEN,
        lw=1.7,
        ls=(0, (5, 2)),
        marker="s",
        ms=4.5,
        label="完美排序上限（已测锚点）",
        zorder=2,
    )
    ax_a.plot(
        BUDGET["base_3"][0],
        BUDGET["base_3"][1],
        color=BASE,
        lw=1.8,
        marker="o",
        ms=4.2,
        label="单图基线 · ≥3★（R80 65.2%）",
        zorder=3,
    )
    ax_a.plot(
        BUDGET["i7_3"][0],
        BUDGET["i7_3"][1],
        color=DEEP,
        lw=2.3,
        marker="o",
        ms=5.0,
        label="i7 终版 · ≥3★ 召回",
        zorder=4,
    )
    ax_a.plot(
        BUDGET["i7_5"][0],
        BUDGET["i7_5"][1],
        color=COPPER,
        lw=1.7,
        ls=(0, (2, 1.6)),
        marker="^",
        ms=4.4,
        label="i7 终版 · 5★ 召回",
        zorder=3,
    )
    ax_a.axhline(80, color=MUTED, lw=0.9, ls=(0, (2, 3)), alpha=0.55, zorder=1)
    ax_a.text(1.2, 81.5, "R80 目标：80% 召回", fontsize=7.6, color=MUTED)
    ax_a.axvline(62.2, color=DEEP, lw=0.9, ls=(0, (2, 3)), alpha=0.45, zorder=1)
    ax_a.axvline(65.2, color=BASE, lw=0.9, ls=(0, (2, 3)), alpha=0.45, zorder=1)

    ax_a.annotate(
        "召回 25.2%｜纯度 25.3%",
        xy=(12.5, 25.2),
        xytext=(17.0, 12.0),
        fontsize=8.0,
        color=DEEP,
        va="center",
        arrowprops=dict(arrowstyle="->", color=DEEP, lw=0.8, shrinkA=2, shrinkB=2),
    )
    ax_a.annotate(
        "召回 43.6%｜纯度 22.3%",
        xy=(25.0, 43.6),
        xytext=(29.0, 35.0),
        fontsize=8.0,
        color=DEEP,
        va="center",
        arrowprops=dict(arrowstyle="->", color=DEEP, lw=0.8, shrinkA=2, shrinkB=2),
    )
    ax_a.annotate(
        "R80：62.2% 预算（311 张）\n召回 80.0%｜纯度 17.1%",
        xy=(62.2, 80.0),
        xytext=(67.0, 66.0),
        fontsize=8.0,
        color=DEEP,
        va="center",
        arrowprops=dict(arrowstyle="->", color=DEEP, lw=0.8, shrinkA=2, shrinkB=2),
    )
    ax_a.annotate(
        "上限 91.1%",
        xy=(12.5, 91.1),
        xytext=(21.0, 94.0),
        fontsize=7.8,
        color=GREEN,
        va="center",
        arrowprops=dict(arrowstyle="-", color=GREEN, lw=0.8, shrinkA=0, shrinkB=2),
    )
    ax_a.set_xlabel("保留比例 B（按模型分数从高到低）")
    ax_a.set_ylabel("召回率（%）")
    ax_a.set_xticks([0, 12.5, 25, 50, 62.2, 70, 100])
    ax_a.set_xticklabels(["0", "12.5", "25", "50", "62.2", "70", "100"])
    ax_a.set_yticks([0, 20, 40, 60, 80, 100])
    ax_a.legend(loc="lower right", ncol=2, handlelength=1.7, columnspacing=1.4, borderaxespad=0.7)
    panel_header(
        ax_a,
        "A",
        "单场 500 张外拍尺度：预算—召回与保留集纯度",
        "v2 train 14 场事件宏平均；基准率 12.9%，纯度 = 该预算保留集内 ≥3★ 占比",
    )

    # ---- B：反向垫底淘汰 ----
    clean_axes(ax_b, "y")
    x = np.arange(3)
    width = 0.24
    series_b = [
        ("0★ 清除比例", BOTTOM_CUT["zero"], GREEN),
        ("误伤 ≥3★", BOTTOM_CUT["ge3"], COPPER),
        ("误伤 5★", BOTTOM_CUT["five"], MAUVE),
    ]
    for k, (label, vals, color) in enumerate(series_b):
        offset = (k - 1) * width
        ax_b.bar(x + offset, vals, width=width, color=color, edgecolor="white", linewidth=0.8, label=label, zorder=3)
        for xi, v in zip(x + offset, vals):
            ax_b.text(xi, v + 1.1, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8, color=color)
    ax_b.set_xticks(x, BOTTOM_CUT["x"])
    ax_b.set_ylim(0, 68)
    ax_b.set_yticks([0, 20, 40, 60])
    ax_b.set_ylabel("比例（%）")
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=3, handlelength=1.4, columnspacing=1.2)
    ax_b.text(
        0.5,
        60.5,
        "每多砍 10%：多清 10.4–11.1pt 的 0★，代价是多伤 7.6–8.2pt 的 ≥3★",
        ha="center",
        va="center",
        fontsize=8.0,
        color=COPPER,
        bbox=dict(boxstyle="round,pad=0.35", fc="#fbf8f4", ec="#e2d4c2", lw=0.8),
    )
    panel_header(
        ax_b,
        "B",
        "反向垫底淘汰：0★ 清除与高星误伤同步放大",
        "按期望分 E[y] 升序 floor 截断：目前只适合降权折叠，尚不能一键盲删",
    )

    # ---- C：神谕瀑布 ----
    clean_axes(ax_c, "y")
    ax_c.set_xlim(-0.62, 7.62)
    ax_c.set_ylim(0, 1.235)
    ax_c.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_c.set_ylabel("整场 AP≥3")
    colors_c = {
        "base": ("#6d7f8f", "#6d7f8f"),
        "fine": (BLUE, BLUE),
        "sub_fine": ("#a9c3da", BLUE),
        "cross": (COPPER, COPPER),
        "sub_cross": ("#e3c4ab", COPPER),
        "resid": ("#e6e0d5", "#8a7a63"),
    }
    for i, (label, bottom, top, kind) in enumerate(WATERFALL):
        face, edge = colors_c[kind]
        width = 0.60 if kind.startswith("sub") or kind in ("base", "resid") else 0.64
        hatch = "///" if kind == "resid" else None
        ax_c.bar(
            i,
            top - bottom,
            bottom=bottom,
            width=width,
            color=face,
            edgecolor=edge,
            linewidth=0.9,
            hatch=hatch,
            zorder=3,
        )
        if i < len(WATERFALL) - 1:
            ax_c.plot(
                [i + width / 2, i + 1 - 0.32],
                [top, top],
                color="#8a97a4",
                lw=0.8,
                ls=(0, (1, 2)),
                zorder=2,
            )
    ax_c.text(0, 0.108, "0.231", ha="center", va="center", fontsize=8.4, color="white", fontweight="bold")
    ax_c.text(1, 0.297, "+0.049\n→0.280", ha="center", va="bottom", fontsize=7.6, color=BLUE, linespacing=1.3)
    ax_c.text(2, 0.390, "+0.093\n→0.373", ha="center", va="bottom", fontsize=7.6, color=BLUE, linespacing=1.3)
    ax_c.text(3, 0.390, "0.373", ha="center", va="bottom", fontsize=8.2, color=BLUE, fontweight="bold")
    ax_c.text(4, 0.545, "+0.154\n→0.527", ha="center", va="bottom", fontsize=7.6, color=COPPER, linespacing=1.3)
    ax_c.text(5, 0.818, "+0.273\n→0.800", ha="center", va="bottom", fontsize=7.6, color=COPPER, linespacing=1.3)
    ax_c.text(6, 0.818, "0.800", ha="center", va="bottom", fontsize=8.2, color=COPPER, fontweight="bold")
    ax_c.text(7, 1.018, "+0.200\n→1.000", ha="center", va="bottom", fontsize=7.6, color="#6b5a45", linespacing=1.3)

    # 两个分段括号
    ax_c.plot([1, 1, 2, 2], [1.075, 1.095, 1.095, 1.075], color=BLUE, lw=1.0)
    ax_c.text(1.5, 1.105, "同景细比 +0.142 · 占段内缺口 24.9%", ha="center", va="bottom", fontsize=7.8, color=BLUE)
    ax_c.plot([4, 4, 5, 5], [1.145, 1.165, 1.165, 1.145], color=COPPER, lw=1.0)
    ax_c.text(4.5, 1.175, "跨视角 / 跨对象 +0.427 · 占 75.1%", ha="center", va="bottom", fontsize=7.8, color=COPPER)

    ax_c.set_xticks(range(8), [w[0] for w in WATERFALL])
    ax_c.text(
        0.0,
        -0.215,
        "瀑布基线 0.2314 为神谕拆解所用迭代 6 模型；迭代 7 终版 0.2347 的 +0.0033 分摊于各分带。\n"
        "残差 +0.200 属跨段配额波动与单轮标签边界熵，尚未被实验分解。",
        transform=ax_c.transAxes,
        fontsize=7.2,
        color=MUTED,
        linespacing=1.5,
    )
    panel_header(
        ax_c,
        "C",
        "从 AP≥3 ≈ 0.235 到 1.000：剩余差距的神谕瀑布",
        "仅把各段内部排对即达 0.800；最后的 +0.200 尚未被实验分解",
    )

    return save(fig, "paper_v2_usability_and_bottleneck.png")


def main() -> None:
    setup_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    outputs = [
        figure_data_and_tournament(),
        figure_architecture_progression(),
        figure_usability_and_bottleneck(),
    ]
    for path in outputs:
        size_kb = path.stat().st_size / 1024
        print(f"{path.relative_to(ROOT)}  {size_kb:8.1f} KB")


if __name__ == "__main__":
    main()
