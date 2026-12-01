"""生成 `项目介绍/figs/fig4_results.png`：七个策略在 test 四档上的成功率。

为什么不用 Mermaid 的 `xychart-beta`：它的柱子既不能标数值，也不能画置信区间。
这张图是要放进复试材料的主结果图，必须一眼看出「差多少」和「这点差是不是噪声」，
所以用 matplotlib 画 Wilson 95% 区间并在柱子端点写数字。

数据来源：`实验记录/bench_main.json`（560 个回合 = 7 策略 × 4 档 × 20 张）。
`ppo` / `ppo_shield` 两行来自换 v9 权重后的重测，`--merge` 写回同一个文件。

用法（项目根目录）：

    python tools/make_intro_fig.py

产出：`项目介绍/figs/fig4_results.png`（约 1580×800 像素）。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from stage0_env.config import WILSON_Z  # noqa: E402
from stage0_env.plotting import setup_matplotlib  # noqa: E402
from stage10_eval.stats import wilson_interval  # noqa: E402

SRC = ROOT / "实验记录" / "bench_main.json"
OUT = ROOT / "项目介绍" / "figs" / "fig4_results.png"

# 显示顺序与配色：经典方法一套蓝，学习方法一套紫，随机基线灰。
ORDER = ["random", "pure_pursuit", "astar_pp", "dwa", "social_dwa", "ppo", "ppo_shield"]
LABELS = {
    "random": "随机动作",
    "pure_pursuit": "纯跟踪",
    "astar_pp": "A* + 纯跟踪",
    "dwa": "DWA",
    "social_dwa": "SocialDWA",
    "ppo": "PPO",
    "ppo_shield": "PPO + 安全层",
}
CLASSIC = {"pure_pursuit", "astar_pp", "dwa", "social_dwa"}
COLOR_CLASSIC = "#1f6fd0"
COLOR_LEARNED = "#7b3fa0"
COLOR_RANDOM = "#9aa0a6"
COLOR_OTHER = "#e07b39"


def load() -> dict[str, tuple[int, int]]:
    """读 JSON，返回 {policy: (成功数, 总数)}。"""
    data = json.loads(SRC.read_text(encoding="utf-8"))
    cases = data["cases"] if isinstance(data, dict) else data
    counts: dict[str, list[int]] = {}
    for case in cases:
        bucket = counts.setdefault(case["policy"], [0, 0])
        bucket[1] += 1
        if case["outcome"] == "reached":
            bucket[0] += 1
    return {k: (v[0], v[1]) for k, v in counts.items()}


def color_of(policy: str) -> str:
    if policy == "random":
        return COLOR_RANDOM
    if policy in CLASSIC:
        return COLOR_CLASSIC
    if policy.startswith("ppo"):
        return COLOR_LEARNED
    return COLOR_OTHER


def main() -> int:
    if not SRC.exists():
        print(f"找不到 {SRC}，先跑 tools/bench_main.py")
        return 3

    setup_matplotlib()
    counts = load()
    policies = [p for p in ORDER if p in counts]
    k = [counts[p][0] for p in policies]
    n = [counts[p][1] for p in policies]
    rates = [100.0 * a / b for a, b in zip(k, n)]
    lows, highs = [], []
    for a, b in zip(k, n):
        lo, hi = wilson_interval(a, b, z=WILSON_Z)
        lows.append(100.0 * lo)
        highs.append(100.0 * hi)

    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    ys = list(range(len(policies)))[::-1]
    colors = [color_of(p) for p in policies]
    ax.barh(ys, rates, height=0.62, color=colors, alpha=0.9, edgecolor="white")
    ax.errorbar(
        rates,
        ys,
        xerr=[[(r - lo_) for r, lo_ in zip(rates, lows)], [(hi - r) for r, hi in zip(rates, highs)]],
        fmt="none",
        ecolor="#333333",
        elinewidth=1.2,
        capsize=3,
    )
    for y, r, lo_, hi_, a, b in zip(ys, rates, lows, highs, k, n):
        ax.text(
            hi_ + 1.6,
            y,
            f"{r:.0f}%  [{lo_:.1f}, {hi_:.1f}]",
            va="center",
            ha="left",
            fontsize=8.5,
            color="#222222",
        )
    ax.set_yticks(ys)
    ax.set_yticklabels([LABELS[p] for p in policies], fontsize=9.5)
    ax.set_xlim(0, 118)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("成功率 %（test 四档合计，每策略 n=80；横线为 Wilson 95% 区间）", fontsize=9)
    ax.set_title(
        "同一套观测、同一批地图：规则策略 91%，学习策略 44%，加安全层 54%",
        fontsize=11,
        pad=10,
        color="#1b3b6f",
    )
    ax.grid(axis="x", color="#dddddd", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.text(
        0.01,
        0.015,
        "数据：实验记录/bench_main.json（560 回合，test 种子 2000–2319）    生成：python tools/make_intro_fig.py",
        fontsize=7,
        color="#777777",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=220)
    plt.close(fig)
    print(f"写出 {OUT.relative_to(ROOT)}（{OUT.stat().st_size / 1024:.0f} KB）")
    for p, a, b, r in zip(policies, k, n, rates):
        print(f"  {p:<14} {a:>3}/{b:<3} {r:5.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
