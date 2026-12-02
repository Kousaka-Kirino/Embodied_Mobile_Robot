"""画项目整体架构图：分层导航栈 + 学习 / 视觉 / 评测三条支线 + 技术栈。

只表达「有哪些层、每层用什么算法、三条支线怎么接进来」，**不写任何实测数字、
不写任何文件名**——数字属于报告，文件属于代码，架构图只讲结构与技术选型。

为什么手画而不是让 Mermaid 自动布局：这张图要表达「分层 + 闭环 + 三条支线」，
Mermaid 的 dagre 会把 subgraph 拉成一列，或者把回边画成大弧线；手画能保证
每层一行、箭头不交叉。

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
C_SIM = "#0f8b8d"
C_LEARN = "#7b3fa0"
C_VIS = "#1f8a70"
C_EVAL = "#6b7280"
C_STACK = "#3b3b46"

TEXT = "#1c1c22"
MUTED = "#555b63"

LX0, LX1 = 4.5, 60.0     # 主栈
RX0, RX1 = 66.0, 97.0    # 支线
CX = 32.2                # 主栈纵向箭头所在的 x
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
            boxstyle="round,pad=0.30,rounding_size=1.0",
            linewidth=1.1,
            edgecolor=color,
            facecolor=lighten(color),
            linestyle=(0, (4, 3)) if dashed else "solid",
            zorder=1,
        )
    )
    ax.text(
        x0 + 0.9,
        y1 - 0.7,
        label,
        ha="left",
        va="top",
        fontsize=label_size,
        color=color,
        fontweight="bold",
        zorder=3,
    )


def box(ax, x0, y0, x1, y1, title, lines, color, *, title_size=8.2, line_size=7.0):
    """一个模块框：标题一行，下面是若干行技术名（不加数字）。"""
    ax.add_patch(
        FancyBboxPatch(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            boxstyle="round,pad=0.24,rounding_size=0.8",
            linewidth=1.0,
            edgecolor=color,
            facecolor="white",
            zorder=2,
        )
    )
    cx = (x0 + x1) / 2
    ax.text(cx, y1 - 1.35, title, ha="center", va="center", fontsize=title_size,
            color=TEXT, fontweight="bold", zorder=3)
    ax.text(cx, y1 - 2.60, "\n".join(lines), ha="center", va="top", fontsize=line_size,
            color=MUTED, zorder=3, linespacing=1.55)


def arrow(ax, p0, p1, *, color="#444a52", lw=1.05, style="-|>", ls="solid",
          label=None, lx=0.0, ly=0.0, label_size=6.6, rotate=0):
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
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.94),
        )


def main() -> int:
    setup_matplotlib()
    fig, ax = plt.subplots(figsize=(10.8, 6.7))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    L0, L1 = 6.2, 31.8
    R0, R1 = 33.4, 58.4

    # ---- 主栈五层 -------------------------------------------------------
    band(ax, LX0, 84.0, LX1, 96.4, "① 任务与语言层", C_APP)
    box(ax, L0, 85.4, L1, 93.0, "指令理解", ["规则解析 · 槽位抽取", "同义词归一 · 意图兜底"], C_APP)
    box(ax, R0, 85.4, R1, 93.0, "任务状态机", ["解析 → 规划 → 行驶 → 到达", "失败回退与重规划"], C_APP)

    band(ax, LX0, 68.6, LX1, 81.0, "② 规划层", C_DEC)
    box(ax, L0, 70.0, L1, 77.6, "全局规划", ["A* 八邻接 · octile 启发", "加权搜索 · 字符串拉直"], C_DEC)
    box(ax, R0, 70.0, R1, 77.6, "局部规划", ["动态窗口 · 圆弧前向仿真", "净空 / 贴合 / 速度多目标"], C_DEC)

    band(ax, LX0, 53.2, LX1, 65.6, "③ 控制与安全层", C_CTL)
    box(ax, L0, 54.6, L1, 62.2, "轨迹跟踪", ["纯跟踪前视点", "曲率限速 · 终点减速"], C_CTL)
    box(ax, R0, 54.6, R1, 62.2, "底层控制与安全", ["PID 条件积分抗饱和", "楔形 TTC · 刹车包络"], C_CTL)

    band(ax, LX0, 37.8, LX1, 50.2, "④ 感知层", C_PERC)
    box(ax, L0, 39.2, L1, 46.8, "几何感知", ["二维射线投射", "欧氏距离变换 · 栅格地图"], C_PERC)
    box(ax, R0, 39.2, R1, 46.8, "语义感知", ["BEV 语义投影", "分割结果 · 行人状态"], C_PERC)

    band(ax, LX0, 22.4, LX1, 34.8, "⑤ 仿真层", C_SIM)
    box(ax, L0, 23.8, L1, 31.4, "运动学与执行器", ["差速模型 · 解析圆弧", "RK4 积分 · 电机一阶惯性"], C_SIM)
    box(ax, R0, 23.8, R1, 31.4, "动态障碍", ["规则社会导航", "路径跟随 · 硬分离"], C_SIM)

    # ---- 主栈内部流 -----------------------------------------------------
    arrow(ax, (CX, 84.0), (CX, 81.2), label="目标点", lx=5.0)
    arrow(ax, (CX, 68.6), (CX, 65.8), label="参考路径", lx=5.6)
    arrow(ax, (CX, 53.2), (CX, 50.4), label="轮速指令", lx=5.6)
    arrow(ax, (CX, 37.8), (CX, 35.0), label="位姿与回波", lx=6.4)

    # 感知 → 规划：观测回边，走最左侧留白
    arrow(ax, (LX0, 45.0), (2.0, 45.0), lw=1.0)
    arrow(ax, (2.0, 45.0), (2.0, 74.0), lw=1.0,
          label="观测向量 · 激光 + 几何 + 语义", lx=1.5, rotate=90, label_size=6.3)
    arrow(ax, (2.0, 74.0), (LX0, 74.0), lw=1.0)

    # ---- 右侧三条支线 ---------------------------------------------------
    band(ax, RX0, 66.6, RX1, 81.0, "学习支线", C_LEARN)
    box(ax, 67.6, 68.2, 95.4, 79.4, "从演示到策略",
        ["Gymnasium 环境封装 · 向量化并行",
         "行为克隆 → 价值网络温启动 → PPO",
         "势函数奖励塑形 · GAE · 熵正则"],
        C_LEARN, title_size=8.2, line_size=6.8)

    band(ax, RX0, 50.2, RX1, 64.6, "视觉支线", C_VIS)
    box(ax, 67.6, 51.8, 95.4, 63.0, "语义分割与融合",
        ["合成语义数据 · 成像扰动增广",
         "U-Net 语义分割",
         "语义像素 → 栅格融合 → belief grid"],
        C_VIS, title_size=8.2, line_size=6.8)

    band(ax, RX0, 34.4, RX1, 48.8, "评测支线", C_EVAL)
    box(ax, 67.6, 36.0, 95.4, 47.2, "把结论做成可检验",
        ["Wilson 区间 · Bootstrap 置信区间",
         "McNemar 配对检验 · SPL",
         "失败分类学 · 消融与对照"],
        C_EVAL, title_size=8.2, line_size=6.8)

    # ---- 支线汇入主栈 ---------------------------------------------------
    arrow(ax, (RX0, 74.0), (LX1 + 0.2, 74.0), color=C_LEARN, lw=1.0, ls=(0, (3, 2)),
          label="策略权重", ly=1.6, label_size=6.3)
    arrow(ax, (RX0, 55.0), (LX1 + 0.2, 44.0), color=C_VIS, lw=1.0, ls=(0, (3, 2)),
          label="语义栅格", lx=0.6, ly=1.4, label_size=6.3)
    arrow(ax, (LX1 + 0.2, 42.0), (RX0, 42.0), color=C_EVAL, lw=1.0, ls=(0, (3, 2)),
          label="回合记录", ly=1.6, label_size=6.3)

    # ---- 技术栈底座 -----------------------------------------------------
    band(ax, LX0, 3.0, RX1, 18.8, "技术栈（无游戏引擎、无机器人中间件的纯 Python 栈）", C_STACK, label_size=8.6)
    box(ax, 6.0, 4.6, 33.4, 14.2, "数值与仿真内核",
        ["NumPy 向量化", "SciPy 距离变换 / 图搜索"], C_STACK, title_size=8.0, line_size=6.9)
    box(ax, 34.8, 4.6, 64.6, 14.2, "学习与视觉",
        ["PyTorch · Gymnasium", "Stable-Baselines3（PPO）"], C_STACK, title_size=8.0, line_size=6.9)
    box(ax, 66.0, 4.6, 95.4, 14.2, "可视化与工程",
        ["Matplotlib", "模块化包 · 命令行入口 · 自检"], C_STACK, title_size=8.0, line_size=6.9)

    # ---- 标题与脚注 -----------------------------------------------------
    ax.text(4.5, 97.7, "EMR 整体架构：分层导航栈 + 学习 / 视觉 / 评测三条支线",
            fontsize=11.8, color="#132a3f", fontweight="bold", va="bottom")
    ax.text(4.5, 0.9,
            "实线 = 在线数据流（指令 → 规划 → 控制 → 仿真/感知 → 观测回决策）；"
            "虚线 = 离线训练、语义融合与评测回路",
            fontsize=6.9, color=MUTED, va="bottom")
    
    fig.tight_layout(pad=0.4)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"写出 {OUT.relative_to(ROOT)}（{OUT.stat().st_size / 1024:.0f} KB）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
