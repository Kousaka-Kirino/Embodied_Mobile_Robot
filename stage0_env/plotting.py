"""
阶段 0 · 全项目共用的画图设置。

为什么单独一个文件？
    「中文变成方框」在每个阶段都会发生一次：matplotlib 的默认字体没有中文字形，
    而 Windows 上字体名又和 Linux 不同。把它写在 10 个 verify 脚本里，
    就是 10 份会逐渐走样的复制品。这里写一次，所有阶段 import。

用法
----
    from stage0_env.plotting import PALETTE, save_figure, setup_matplotlib

    setup_matplotlib()                 # 必须在 import pyplot 之前调用
    import matplotlib.pyplot as plt    # noqa: E402
    ...
    save_figure(fig, OUT_DIR / "x.png")

诚实边界
--------
matplotlib 只是「出图工具」：本项目所有交互式可视化都退化成 PNG，
因为无窗口渲染能进 CI、也不会在演示时被弹窗打断。要看动画请翻
`outputs/*.gif`（由 imageio 生成）。
"""
from __future__ import annotations

import pathlib
from typing import Any

#: 四个难度档、五种策略的固定配色。图例一多，颜色一致比好看重要。
PALETTE: dict[str, str] = {
    # 难度
    "easy": "#2e9e5b",
    "medium": "#e39b1c",
    "hard": "#d1493f",
    "dynamic": "#8e5bd1",
    # 策略
    "astar": "#1f6fd0",
    "dwa": "#e07b39",
    "ppo": "#7b3fa0",
    "oracle": "#666666",
    "pid": "#3aa6a6",
    # 结果
    "success": "#2e9e5b",
    "collision": "#d1493f",
    "timeout": "#e39b1c",
    "stuck": "#8e5bd1",
    "out_of_bounds": "#444444",
    # 场景元素
    "wall": "#3b3b46",
    "furniture": "#8a8f9c",
    "pedestrian": "#e0483c",
    "goal": "#1f9e4a",
    "robot": "#1b3b6f",
    "path": "#1f6fd0",
    "lidar": "#5aa9e6",
}

#: 语义类别 -> 颜色（RGB 0-255），分割掩码上色用。
SEM_COLORS: dict[int, tuple[int, int, int]] = {
    0: (245, 245, 245),   # 空：近白
    1: (59, 59, 70),      # 墙：深灰蓝
    2: (138, 143, 156),   # 家具：灰
    3: (224, 72, 60),     # 行人：红
    4: (31, 158, 74),     # 目标区：绿
}


def setup_matplotlib(font_candidates: tuple[str, ...] | None = None) -> None:
    """切换到无窗口后端并配置中文字体。

    必须在 ``import matplotlib.pyplot`` **之前**调用 ``matplotlib.use("Agg")``，
    否则某些后端会尝试连显示器。字体按顺序尝试，找不到就用默认字体
    （中文会变方框，但不会崩 —— 崩掉比方框更糟，因为 CI 会红）。
    """
    import matplotlib

    matplotlib.use("Agg")
    candidates = font_candidates or ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans")
    matplotlib.rcParams["font.sans-serif"] = list(candidates)
    matplotlib.rcParams["axes.unicode_minus"] = False
    matplotlib.rcParams["figure.dpi"] = 110
    matplotlib.rcParams["savefig.dpi"] = 130
    matplotlib.rcParams["axes.grid"] = False


def save_figure(fig: Any, path: pathlib.Path | str, *, close: bool = True) -> pathlib.Path:
    """保存图片并自动建目录，返回最终路径。

    为什么不用 ``plt.savefig``？
        因为多人协作时总有一个人忘了 ``fig.savefig`` 而改用全局状态；
        显式传 ``fig`` 能让「保存哪张图」这件事不可能搞错。
    """
    import matplotlib.pyplot as plt

    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, bbox_inches="tight", facecolor="white")
    if close:
        plt.close(fig)
    return p
