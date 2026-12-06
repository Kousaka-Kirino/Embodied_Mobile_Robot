"""复试页配图：同一套测试集上的成功率对比（横向条形，字号足够投影）。

为什么不用 `项目介绍/架构图.png`：那张图有 5 层 + 3 条支线，缩到 4.7 英寸宽时
内部文字只剩几个像素，投出来看不清。这一页真正要让人记住的是一个对比：
经典规划 91%，PPO 44%，加上安全层 54%。

输出 `项目介绍/复试_结果图.png`（4.7 × 2.9 英寸 @ 300 dpi）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stage0_env.plotting import setup_matplotlib  # noqa: E402

OUT = ROOT / "项目介绍" / "复试_结果图.png"

# (标签, 成功率 %, 颜色)
BARS = [
    ("随机动作", 0.0, "#c3c8d0"),
    ("纯跟踪", 75.0, "#9aa3b0"),
    ("A* + 纯跟踪", 80.0, "#6f7d90"),
    ("A* + DWA", 91.0, "#1f6fd0"),
    ("PPO", 44.0, "#e07b39"),
    ("PPO + 安全层", 54.0, "#2e9e5b"),
]


def main() -> int:
    setup_matplotlib()
    fig, ax = plt.subplots(figsize=(4.7, 2.9), dpi=300)

    labels = [b[0] for b in BARS]
    values = np.array([b[1] for b in BARS])
    colors = [b[2] for b in BARS]
    y = np.arange(len(BARS))[::-1]

    ax.barh(y, values, color=colors, height=0.62, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=11)
    ax.set_xlim(0, 108)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.tick_params(axis="x", labelsize=9, colors="#555b63")
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("成功率（%）", fontsize=10, color="#555b63")

    for yi, v in zip(y, values):
        ax.text(v + 2.0, yi, f"{v:.0f}%" if v else "0%", va="center", fontsize=11,
                fontweight="bold", color="#1c1c22" if v else "#8a9099")

    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#d5dae1")
    ax.grid(axis="x", color="#e8ecf1", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)

    ax.set_title("同一套测试集：4 档难度 × 20 张图（每策略 80 回合）", fontsize=10.5,
                 color="#132a3f", pad=8, loc="left")

    fig.tight_layout(pad=0.4)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"写出 {OUT.relative_to(ROOT)}（{OUT.stat().st_size / 1024:.0f} KB）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
