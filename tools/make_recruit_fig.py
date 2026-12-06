"""复试页配图：技术栈一条线（4 个环节 + 语言指令层 + 工具）。

为什么不用 `项目介绍/架构图.png`：那张图有 5 层 + 3 条支线，缩到 4.8 英寸宽时
内部文字只剩几个像素。这一页要讲的是「技术栈」，所以画一条能看清的链路：
感知 → 深度学习 → 强化学习 → 控制，底部标出语言指令层与工具。

输出：
- `项目介绍/复试_技术栈图.png`（幻灯片右侧用）
- `项目介绍/复试_结果图.png`（备用：成功率对比图）
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stage0_env.plotting import setup_matplotlib  # noqa: E402

OUT_STACK = ROOT / "项目介绍" / "复试_技术栈图.png"
OUT_RESULT = ROOT / "项目介绍" / "复试_结果图.png"

INK = "#1c1c22"
MUTED = "#555b63"

# (标题, 第 1 行, 第 2 行, 主色)
STAGES = [
    ("语言指令", "CLIP + Qwen", "接地·意图解析", "#c0392b"),
    ("多模态感知", "LiDAR + RGB", "123 维观测", "#2e9e5b"),
    ("深度学习", "U-Net", "5 类逐像素", "#7b3fa0"),
    ("强化学习", "BC + PPO", "Actor-Critic", "#e07b39"),
    ("控制执行", "纯跟踪 + PID", "安全层兜底", "#1f6fd0"),
]


def draw_stack(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.9, 2.55), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 52)
    ax.axis("off")

    w, h, gap = 17.6, 22.0, 2.4
    y0 = 24.0
    for i, (title, line1, line2, color) in enumerate(STAGES):
        x = 1.2 + i * (w + gap)
        box = FancyBboxPatch(
            (x, y0), w, h,
            boxstyle="round,pad=0.0,rounding_size=1.6",
            linewidth=1.3, edgecolor=color, facecolor=color + "14", zorder=2,
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y0 + h - 4.4, title, ha="center", va="center",
                fontsize=9.2, fontweight="bold", color=color, zorder=3)
        ax.text(x + w / 2, y0 + h - 10.8, line1, ha="center", va="center",
                fontsize=7.2, color=INK, zorder=3)
        ax.text(x + w / 2, y0 + h - 16.4, line2, ha="center", va="center",
                fontsize=6.6, color=MUTED, zorder=3)

        if i < len(STAGES) - 1:
            ax.add_patch(FancyArrowPatch(
                (x + w + 0.35, y0 + h / 2), (x + w + gap - 0.45, y0 + h / 2),
                arrowstyle="-|>,head_width=3.0,head_length=3.8",
                color="#9aa3b0", linewidth=1.3, zorder=3, shrinkA=0, shrinkB=0,
            ))

    # 底部：语言指令层 + 工具
    ax.add_patch(FancyBboxPatch(
        (1.4, 2.4), 97.2, 13.2,
        boxstyle="round,pad=0.0,rounding_size=1.4",
        linewidth=1.0, edgecolor="#d5dae1", facecolor="#f6f8fb", zorder=2,
    ))
    ax.text(2.8, 11.7, "工具链", ha="left", va="center",
            fontsize=8.6, fontweight="bold", color="#1f6fd0", zorder=3)
    ax.text(12.6, 11.7, "NumPy · PyTorch · transformers · Gymnasium · SB3",
            ha="left", va="center", fontsize=7.6, color=INK, zorder=3)
    ax.text(2.8, 6.2, "评测", ha="left", va="center",
            fontsize=8.6, fontweight="bold", color="#1f6fd0", zorder=3)
    ax.text(12.6, 6.2, "560 回合 / 7 策略 / 种子分区 · Wilson 区间 · McNemar",
            ha="left", va="center", fontsize=7.6, color=MUTED, zorder=3)

    fig.subplots_adjust(left=0.01, right=0.99, top=0.985, bottom=0.015)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"写出 {path.relative_to(ROOT)}（{path.stat().st_size / 1024:.0f} KB）")


def draw_result(path: Path) -> None:
    bars = [
        ("随机动作", 0.0, "#c3c8d0"),
        ("纯跟踪", 75.0, "#9aa3b0"),
        ("A* + 纯跟踪", 80.0, "#6f7d90"),
        ("A* + DWA", 91.0, "#1f6fd0"),
        ("PPO", 44.0, "#e07b39"),
        ("PPO + 安全层", 54.0, "#2e9e5b"),
    ]
    fig, ax = plt.subplots(figsize=(4.7, 2.9), dpi=300)
    labels = [b[0] for b in bars]
    values = np.array([b[1] for b in bars])
    y = np.arange(len(bars))[::-1]
    ax.barh(y, values, color=[b[2] for b in bars], height=0.62, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=11)
    ax.set_xlim(0, 108)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.tick_params(axis="x", labelsize=9, colors=MUTED)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("成功率（%）", fontsize=10, color=MUTED)
    for yi, v in zip(y, values):
        ax.text(v + 2.0, yi, f"{v:.0f}%" if v else "0%", va="center", fontsize=11,
                fontweight="bold", color=INK if v else "#8a9099")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#d5dae1")
    ax.grid(axis="x", color="#e8ecf1", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.set_title("同一套测试集：4 档难度 × 20 张图（每策略 80 回合）", fontsize=10.5,
                 color="#132a3f", pad=8, loc="left")
    fig.tight_layout(pad=0.4)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"写出 {path.relative_to(ROOT)}（{path.stat().st_size / 1024:.0f} KB）")


def main() -> int:
    setup_matplotlib()
    draw_stack(OUT_STACK)
    draw_result(OUT_RESULT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
