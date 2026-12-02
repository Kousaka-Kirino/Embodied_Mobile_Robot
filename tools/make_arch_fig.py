"""画项目整体架构图：主栈（在线闭环）+ 三条支线（学习 / 视觉 / 评测交付）。

产出 `项目介绍/架构图.png`，约 2160×1340 像素，可直接放进文档或幻灯片。

为什么手画而不是让 Mermaid 自动布局：这张图要表达「分层 + 闭环 + 三条支线」，
Mermaid 的 dagre 会把 subgraph 拉成一列，或者把回边画成大弧线；手画能保证
每层一行、箭头不交叉。

版面约定（单位是坐标轴上的 0–100，不是像素）：
- 每一层的底板里，层名占顶部约 2.9 个单位，模块框必须从 `y1 - 4.3` 以下开始，
  否则层名会压到框的边线上（第一版就是这么翻车的）。
- 左列主栈 4.5–57.5，右列支线 65.5–97.0，中间留 8 个单位给箭头标签。

用法（项目根目录）：

    python tools/make_arch_fig.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from stage0_env.plotting import setup_matplotlib  # noqa: E402

OUT = ROOT / "项目介绍" / "架构图.png"

# 每层一个主色：浅色铺底、深色描边
C_APP = "#2e6f9e"
C_DEC = "#1f6fd0"
C_CTL = "#e07b39"
C_PERC = "#2e9e5b"
C_LEARN = "#7b3fa0"
C_VIS = "#0f8b8d"
C_EVAL = "#6b7280"
C_BASE = "#3b3b46"

TEXT = "#1c1c22"
MUTED = "#555b63"

LX0, LX1 = 4.5, 57.5     # 主栈
RX0, RX1 = 65.5, 97.0    # 支线
CX = 31.3                # 主栈纵向箭头所在的 x
HEAD = 4.3               # 层名占用的高度：模块框顶必须低于 y1 - HEAD


def lighten(hex_color: str, amount: float = 0.90) -> tuple[float, float, float]:
    """把颜色朝白色插值，得到铺底色。"""
    r = int(hex_color[1:3], 16) / 255
    g = int(hex_color[3:5], 16) / 255
    b = int(hex_color[5:7], 16) / 255
    return (r + (1 - r) * amount, g + (1 - g) * amount, b + (1 - b) * amount)


def band(ax, x0, y0, x1, y1, label, color, *, dashed=False, label_size=9.0):
    """画一层的底板 + 左上角层名。"""
    ax.add_patch(
        FancyBboxPatch(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            boxstyle="round,pad=0.32,rounding_size=1.1",
            linewidth=1.1,
            edgecolor=color,
            facecolor=lighten(color),
            linestyle=(0, (4, 3)) if dashed else "solid",
            zorder=1,
        )
    )
    ax.text(
        x0 + 0.9,
        y1 - 0.75,
        label,
        ha="left",
        va="top",
        fontsize=label_size,
        color=color,
        fontweight="bold",
        zorder=3,
    )


def box(ax, x0, y0, x1, y1, title, sub="", color=C_DEC, *, title_size=8.1, sub_size=6.6):
    """一个模块框：标题一行、说明（可两行）一行。"""
    ax.add_patch(
        FancyBboxPatch(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            boxstyle="round,pad=0.26,rounding_size=0.8",
            linewidth=1.0,
            edgecolor=color,
            facecolor="white",
            zorder=2,
        )
    )
    cx = (x0 + x1) / 2
    if sub:
        # 标题用中心对齐放在顶部往下 1.25 处，说明从再往下 1.1 处开始排；
        # 这样 4.4 个单位高的框（标题 + 一行说明）也不会压到底边。
        ax.text(cx, y1 - 1.25, title, ha="center", va="center", fontsize=title_size,
                color=TEXT, fontweight="bold", zorder=3)
        ax.text(cx, y1 - 2.35, sub, ha="center", va="top", fontsize=sub_size,
                color=MUTED, zorder=3, linespacing=1.45)
    else:
        ax.text(cx, (y0 + y1) / 2, title, ha="center", va="center", fontsize=title_size,
                color=TEXT, fontweight="bold", zorder=3)


def arrow(ax, p0, p1, *, color="#444a52", lw=1.05, style="-|>", ls="solid",
          label=None, lx=0.0, ly=0.0, label_size=6.4, rotate=0):
    """一条箭头，可带一个白底标签。"""
    ax.add_patch(
        FancyArrowPatch(
            p0, p1,
            arrowstyle=style,
            mutation_scale=10,
            linewidth=lw,
            color=color,
            linestyle=ls,
            shrinkA=1.5,
            shrinkB=1.5,
            zorder=4,
        )
    )
    if label:
        ax.text(
            (p0[0] + p1[0]) / 2 + lx,
            (p0[1] + p1[1]) / 2 + ly,
            label,
            ha="center", va="center",
            fontsize=label_size, color=MUTED, rotation=rotate, zorder=5,
            bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="none", alpha=0.93),
        )


def main() -> int:
    setup_matplotlib()
    fig, ax = plt.subplots(figsize=(10.8, 6.7))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    L0, L1 = 6.0, 30.6     # 主栈左列
    R0, R1 = 32.0, 55.9    # 主栈右列

    # ---- 主栈五层 -------------------------------------------------------
    band(ax, LX0, 83.2, LX1, 96.6, "① 应用与任务  S12", C_APP)
    box(ax, L0, 84.8, L1, 92.0, "语言指令解析", "12 条模式 · 语义区域", C_APP)
    box(ax, R0, 84.8, R1, 92.0, "任务 FSM", "parse → plan → drive → arrived", C_APP)

    band(ax, LX0, 65.2, LX1, 79.8, "② 决策与规划  S4–S5", C_DEC)
    box(ax, L0, 66.9, L1, 75.4, "全局 A*", "膨胀栅格 · string pulling\np50 12 ms · 与 Dijkstra 差 1e-14", C_DEC)
    box(ax, R0, 66.9, R1, 75.4, "局部 DWA", "135 候选批量打分 · 0.34 ms/拍\n12/12 到达 · 路程/最优 0.94×", C_DEC)

    band(ax, LX0, 47.6, LX1, 62.6, "③ 控制与安全  S3", C_CTL)
    box(ax, L0, 49.4, L1, 58.0, "PID / 纯跟踪", "条件积分抗饱和 · 曲率限速\n直线横向 RMSE 5.3 mm", C_CTL)
    box(ax, R0, 49.4, R1, 58.0, "安全层", "60° 楔形 · 刹车包络\n停车 0.35 m（无盾 0.20 m 撞）", C_CTL)

    band(ax, LX0, 17.8, LX1, 44.4, "④ 感知与仿真  S0–S2", C_PERC)
    box(ax, L0, 32.6, L1, 40.0, "差速运动学", "解析圆弧解 + RK4 · 电机惯性\n50 Hz 物理 / 10 Hz 决策", C_PERC)
    box(ax, R0, 32.6, R1, 40.0, "栅格地图", "3 风格 × 4 档 · 五约束\n200 张/档 100% 合法", C_PERC)
    box(ax, L0, 20.2, L1, 29.4, "LiDAR 360 束", "EDT + 球体行进\nσ=1 cm · 1.4 ms/帧", C_PERC)
    box(ax, R0, 20.2, R1, 29.4, "观测 123 维", "3 帧激光 + 几何 + 语义\n+ 行人方位 · 0.08 ms", C_PERC)

    # ---- 底座 -----------------------------------------------------------
    band(ax, LX0, 3.4, RX1, 15.2, "⑤ 契约与验收（单一真源）", C_BASE)
    box(ax, 6.0, 4.6, 45.0, 11.0, "config.py：153 个常量 + 种子分区",
        "train 0–999 / val 1000–1999 / test 2000–2999", C_BASE, title_size=7.9, sub_size=6.7)
    box(ax, 46.4, 4.6, 95.6, 11.0, "240 项硬判据 · verify_all.py",
        "13 个阶段一键复跑，约 2–4 分钟", C_BASE, title_size=7.9, sub_size=6.7)

    # ---- 右侧三条支线 ---------------------------------------------------
    band(ax, RX0, 65.2, RX1, 79.8, "学习链路  S6–S8", C_LEARN)
    box(ax, 66.8, 70.4, 95.8, 75.2, "Gym 环境", "terminated / truncated 分离", C_LEARN)
    box(ax, 66.8, 65.8, 95.8, 70.0, "BC → warm start → PPO 200 万步", "6 万条演示 · 20 个 checkpoint 选型", C_LEARN,
        title_size=7.5, sub_size=6.4)

    band(ax, RX0, 44.6, RX1, 63.4, "视觉链路  S9", C_VIS)
    box(ax, 66.8, 53.8, 95.8, 58.2, "U-Net 语义分割", "mIoU 0.719 · 103k 参数", C_VIS)
    box(ax, 66.8, 45.4, 95.8, 52.6, "sem_to_cells → belief grid", "像素 → 0.05 m 栅格 → 重跑 A*", C_VIS)

    band(ax, RX0, 18.0, RX1, 36.6, "评测与交付  S10 · F", C_EVAL)
    box(ax, 66.8, 27.2, 95.8, 32.2, "主表：560 回合", "Wilson 95% · 配对 McNemar", C_EVAL)
    box(ax, 66.8, 19.8, 95.8, 26.0, "emr 包 + CLI + REPORT", "map / navi / demo / eval / report", C_EVAL)

    # ---- 主栈内部纵向流 -------------------------------------------------
    arrow(ax, (CX, 83.2), (CX, 80.1), label="目标点 x_g", lx=7.0)
    arrow(ax, (CX, 65.2), (CX, 62.9), label="路径 / 速度指令", lx=9.2)
    arrow(ax, (CX, 47.6), (CX, 44.7), label="轮速 (v, ω)", lx=7.2)

    # 感知 → 决策：观测回边，走最左侧留白
    arrow(ax, (LX0, 42.2), (2.0, 42.2), lw=1.0)
    arrow(ax, (2.0, 42.2), (2.0, 72.0), lw=1.0)
    arrow(ax, (2.0, 72.0), (LX0, 72.0), lw=1.0,
          label="观测 123 维 · 10 Hz", lx=1.3, ly=15.0, rotate=90, label_size=6.2)

    # ---- 支线汇入主栈 ---------------------------------------------------
    arrow(ax, (RX0, 74.0), (LX1 + 0.2, 74.0), color=C_LEARN, lw=1.0, ls=(0, (3, 2)),
          label="策略权重", ly=1.7, label_size=6.2)
    arrow(ax, (RX0, 49.6), (LX1 + 0.2, 41.2), color=C_VIS, lw=1.0, ls=(0, (3, 2)),
          label="语义格进栅格", lx=0.4, ly=1.4, label_size=6.2)
    arrow(ax, (LX1 + 0.2, 31.0), (RX0, 31.0), color=C_EVAL, lw=1.0, ls=(0, (3, 2)),
          label="回合记录", ly=1.6, label_size=6.2)

    # ---- 标题与脚注 -----------------------------------------------------
    ax.text(4.5, 97.9, "EMR 整体架构：一条在线闭环 + 三条支线 + 一个单一真源底座",
            fontsize=11.6, color="#132a3f", fontweight="bold", va="bottom")
    ax.text(4.5, 0.9,
            "在线：指令 → 决策 → 规划 → 控制 → 仿真/感知 → 观测回决策（10 Hz 决策 / 50 Hz 物理 / 5 Hz 相机）；"
            "虚线 = 离线汇入与评测回路",
            fontsize=6.9, color=MUTED, va="bottom")
    ax.text(97.0, 0.9, "python tools/make_arch_fig.py", fontsize=6.3, color="#9aa0a6", va="bottom", ha="right")

    fig.tight_layout(pad=0.4)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"写出 {OUT.relative_to(ROOT)}（{OUT.stat().st_size / 1024:.0f} KB）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
