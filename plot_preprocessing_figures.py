"""根据 data_cleaning.py 生成两张预处理示意图。"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Polygon
import numpy as np

from paths import FIGURES_DIR

OUT = FIGURES_DIR
OUT.mkdir(exist_ok=True)

plt.rcParams.update(
    {
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.dpi": 160,
        "savefig.dpi": 200,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def fig1_sincos() -> Path:
    hours = np.arange(0, 25)
    hour_sin = np.sin(2 * np.pi * hours / 24.0)
    hour_cos = np.cos(2 * np.pi * hours / 24.0)

    dense = np.linspace(0, 24, 481)
    dsin = np.sin(2 * np.pi * dense / 24.0)
    dcos = np.cos(2 * np.pi * dense / 24.0)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6), gridspec_kw={"width_ratios": [1.35, 1]})

    ax = axes[0]
    ax.axvspan(22, 24, color="#6d5efc", alpha=0.10, zorder=0)
    ax.axvspan(0, 6, color="#6d5efc", alpha=0.10, zorder=0)
    ax.plot(dense, dsin, color="#6d5efc", lw=2.2, label=r"hour_sin $=\sin(2\pi h/24)$")
    ax.plot(dense, dcos, color="#f59e0b", lw=2.2, label=r"hour_cos $=\cos(2\pi h/24)$")
    ax.scatter(hours[:-1], hour_sin[:-1], s=28, color="#6d5efc", zorder=3)
    ax.scatter(hours[:-1], hour_cos[:-1], s=28, color="#f59e0b", zorder=3)
    ax.scatter([24], [hour_sin[0]], s=28, color="#6d5efc", zorder=3)
    ax.scatter([24], [hour_cos[0]], s=28, color="#f59e0b", zorder=3)

    ax.annotate(
        "23:00",
        xy=(23, np.sin(2 * np.pi * 23 / 24.0)),
        xytext=(19.4, 0.78),
        arrowprops=dict(arrowstyle="->", color="#334155", lw=1),
        fontsize=9,
        color="#334155",
    )
    ax.annotate(
        "00:00 与 24:00 重合",
        xy=(24, 0.0),
        xytext=(15.2, -0.35),
        arrowprops=dict(arrowstyle="->", color="#334155", lw=1),
        fontsize=9,
        color="#334155",
    )
    ax.set_xlim(0, 24)
    ax.set_xticks([0, 6, 12, 18, 24])
    ax.set_xticklabels(["0", "6", "12", "18", "24/0"])
    ax.set_ylim(-1.25, 1.25)
    ax.set_xlabel("小时 h（24 与 0 是同一时刻，波形首尾相接）")
    ax.set_ylabel("编码值")
    ax.set_title("小时 Sine / Cosine 周期波")
    ax.legend(frameon=False, loc="upper center", fontsize=8.5, ncol=1)
    ax.grid(axis="y", color="#eef2f7")

    ax2 = axes[1]
    theta = np.linspace(0, 2 * np.pi, 360)
    ax2.plot(np.cos(theta), np.sin(theta), color="#e2e8f0", lw=6, zorder=0)
    ax2.plot(np.cos(theta), np.sin(theta), color="#cbd5e1", lw=1.2, zorder=1)
    for h in range(24):
        ang = 2 * np.pi * h / 24.0
        x, y = np.sin(ang), np.cos(ang)
        night = h in (22, 23, 0, 1, 2)
        if h in (22, 23, 0, 1, 2, 6, 18):
            ax2.scatter([x], [y], s=42, color="#6d5efc" if night else "#64748b", zorder=3)
            label = "00" if h == 0 else f"{h:02d}"
            ax2.text(x * 1.22, y * 1.22, label, ha="center", va="center", fontsize=8, color="#334155")
        else:
            ax2.scatter([x], [y], s=14, color="#cbd5e1", zorder=2)

    a23 = 2 * np.pi * 23 / 24.0
    a0 = 0.0
    ax2.annotate(
        "",
        xy=(np.sin(a0) * 0.92, np.cos(a0) * 0.92),
        xytext=(np.sin(a23) * 0.92, np.cos(a23) * 0.92),
        arrowprops=dict(arrowstyle="-|>", color="#f59e0b", lw=1.8, connectionstyle="arc3,rad=0.25"),
    )
    ax2.text(0, -1.48, "整数 hour：23 与 0 相差 23\n圆周编码：23:00 紧挨 00:00", ha="center", fontsize=9, color="#475569")
    ax2.set_aspect("equal")
    ax2.set_xlim(-1.5, 1.5)
    ax2.set_ylim(-1.7, 1.4)
    ax2.axis("off")
    ax2.set_title("把一天绕成圆：深夜与清晨相邻")

    fig.suptitle("图 1 　时间特征的 Sine / Cosine 周期映射（data_cleaning.py）", fontsize=13, y=1.02)
    fig.tight_layout()
    path = OUT / "fig1_hour_sincos.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _iso_box(ax, origin, size, facecolor, edgecolor, label, sub=None, zorder=2):
    ox, oy = origin
    dx, dy, dz = size
    sx, sy = 0.45 * dz, 0.28 * dz
    front = [(ox, oy), (ox + dx, oy), (ox + dx, oy + dy), (ox, oy + dy)]
    top = [(ox, oy + dy), (ox + dx, oy + dy), (ox + dx + sx, oy + dy + sy), (ox + sx, oy + dy + sy)]
    side = [(ox + dx, oy), (ox + dx + sx, oy + sy), (ox + dx + sx, oy + dy + sy), (ox + dx, oy + dy)]
    ax.add_patch(Polygon(front, closed=True, fc=facecolor, ec=edgecolor, lw=1.2, zorder=zorder))
    ax.add_patch(Polygon(top, closed=True, fc=facecolor, ec=edgecolor, lw=1.2, alpha=0.85, zorder=zorder))
    ax.add_patch(Polygon(side, closed=True, fc=facecolor, ec=edgecolor, lw=1.2, alpha=0.7, zorder=zorder))
    ax.text(ox + dx / 2, oy + dy / 2, label, ha="center", va="center", fontsize=10, color="#0f172a", zorder=zorder + 1)
    if sub:
        ax.text(ox + dx / 2, oy + 0.18, sub, ha="center", va="center", fontsize=7.5, color="#475569", zorder=zorder + 1)


def fig2_tensor() -> Path:
    n_rows, n_feat = 35064, 31
    shapes = {"train": (23019, 24, 31), "val": (3430, 24, 31), "test": (6941, 24, 31)}

    fig, ax = plt.subplots(figsize=(11.4, 5.8))
    ax.set_xlim(0, 14.2)
    ax.set_ylim(0, 7.2)
    ax.axis("off")
    ax.set_title("图 2 　二维特征表 → 三维滑窗张量  (N, 24, F)", fontsize=13, pad=10)

    ax.text(3.3, 6.85, "清洗后 CSV（二维）", ha="center", fontsize=11, color="#334155")
    table = FancyBboxPatch((0.45, 3.05), 5.7, 3.55, boxstyle="round,pad=0.08,rounding_size=0.12",
                           facecolor="#f8fafc", edgecolor="#cbd5e1", lw=1.4)
    ax.add_patch(table)
    ax.text(3.3, 6.28, f"shape = ({n_rows:,} 小时, {n_feat} 特征)", ha="center", fontsize=9.5, color="#64748b")

    headers = ["PM2.5", "…", "hour_sin", "hour_cos", "wd_NW"]
    for i, h in enumerate(headers):
        ax.add_patch(Rectangle((0.7 + i * 1.05, 5.55), 0.95, 0.48, fc="#eef2ff", ec="#c7d2fe"))
        ax.text(1.17 + i * 1.05, 5.79, h, ha="center", va="center", fontsize=7.5, color="#4338ca")
    for r, lab in enumerate(["t=0", "t=1", "…", "t=23", "t=24  y"]):
        y = 5.05 - r * 0.42
        in_window = r < 4
        fc = "#ddd6fe" if in_window else "#fef3c7"
        ec = "#c4b5fd" if in_window else "#f59e0b"
        ax.add_patch(Rectangle((0.7, y), 0.95, 0.38, fc=fc, ec=ec))
        ax.text(1.17, y + 0.19, lab, ha="center", va="center", fontsize=7)
        for c in range(1, 5):
            ax.add_patch(Rectangle((0.7 + c * 1.05, y), 0.95, 0.38, fc=fc, ec="#e2e8f0"))
            ax.text(1.17 + c * 1.05, y + 0.19, "·", ha="center", va="center", color="#94a3b8")
    ax.add_patch(Rectangle((0.62, 3.75), 5.35, 1.72, fill=False, ec="#6d5efc", lw=1.6, ls="--"))
    ax.text(3.3, 3.08, "虚线框 = 输入 X（24×31）；橙行 = 标签 y", ha="center", fontsize=7.5, color="#6d5efc")

    ax.annotate(
        "",
        xy=(7.35, 4.6),
        xytext=(6.35, 4.6),
        arrowprops=dict(arrowstyle="-|>", color="#6d5efc", lw=2.0),
    )
    ax.text(6.85, 5.05, "create_sequences\nwindow=24  stride=1", ha="center", fontsize=8, color="#6d5efc")

    ax.text(10.7, 6.85, "三维张量 X（三维）", ha="center", fontsize=11, color="#334155")
    _iso_box(ax, (8.05, 3.55), (4.55, 2.55, 1.55), "#eef2ff", "#6d5efc",
             "X.shape\n(N, 24, 31)", None)
    ax.text(10.9, 3.22, "N 样本   ·   24 小时窗口   ·   31 维特征", ha="center", fontsize=8.5, color="#475569")

    y0 = 0.45
    boxes = [
        (0.5, "#dcfce7", "#16a34a", "训练集", f"X_train  {shapes['train']}\ny_train  {shapes['train'][0], 1}"),
        (5.05, "#fef3c7", "#d97706", "验证集", f"X_val  {shapes['val']}\ny_val  {shapes['val'][0], 1}"),
        (9.6, "#fee2e2", "#dc2626", "测试集", f"X_test  {shapes['test']}\ny_test  {shapes['test'][0], 1}"),
    ]
    ax.text(7.1, 2.35, "时序 70% / 10% / 20% 划分后各自滑窗（含 NaN 的窗口已丢弃）", ha="center", fontsize=9, color="#64748b")
    for x, fc, ec, title, body in boxes:
        ax.add_patch(FancyBboxPatch((x, y0), 4.15, 1.65, boxstyle="round,pad=0.08,rounding_size=0.1",
                                    facecolor=fc, edgecolor=ec, lw=1.2))
        ax.text(x + 2.07, y0 + 1.28, title, ha="center", fontsize=10, color=ec)
        ax.text(x + 2.07, y0 + 0.62, body, ha="center", va="center", fontsize=8.5, color="#334155",
                family="Consolas")

    path = OUT / "fig2_sliding_window_tensor.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


if __name__ == "__main__":
    p1 = fig1_sincos()
    p2 = fig2_tensor()
    print(p1)
    print(p2)
