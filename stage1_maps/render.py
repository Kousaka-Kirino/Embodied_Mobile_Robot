"""
阶段 1 · 画图：把地图画成人能看懂的样子。

为什么需要它？因为「合法率 100%」这种数字无法告诉你地图有多难。
一张 95% 自由空间的地图，和一张 60% 自由空间的地图，成功率可能差 30 个点。
整个项目里所有「看起来对不对」的判断，第一眼都靠这几张图。
"""
from __future__ import annotations

import math
import pathlib

import matplotlib.pyplot as plt
import numpy as np

from stage0_env.config import ROBOT_RADIUS, WALL_THICKNESS
from stage0_env.plotting import PALETTE, save_figure, setup_matplotlib
from stage1_maps.grid import KIND_FREE, KIND_FURNITURE, KIND_WALL, GridMap
from stage1_maps.mapgen import MapSpec

#: 三类格的 RGB（0..1）。自由格用很浅的灰，墙用深色，家具用中灰 —— 打印出来也能区分。
KIND_RGB: dict[int, tuple[float, float, float]] = {
    KIND_FREE: (0.97, 0.97, 0.97),
    KIND_WALL: (0.20, 0.20, 0.25),
    KIND_FURNITURE: (0.62, 0.65, 0.70),
}


def map_rgb(grid: GridMap) -> np.ndarray:
    """把 ``kind`` 数组转成 ``(ny, nx, 3)`` 的 RGB 图，可直接 imshow。"""
    img = np.zeros((*grid.kind.shape, 3), dtype=np.float32)
    for kind_id, rgb in KIND_RGB.items():
        img[grid.kind == kind_id] = rgb
    return img


def draw_map(
    ax: plt.Axes,
    spec: MapSpec,
    *,
    title: str | None = None,
    show_robot: bool = True,
    path: np.ndarray | None = None,
    path_color: str | None = None,
    path_label: str | None = None,
    show_grid_lines: bool = False,
) -> None:
    """在已有的 axes 上画一张地图：墙/家具 + 起终点 + 机器人足迹。

    参数
    ----
    path:
        ``(k, 2)`` 的世界坐标点序列，画成折线（S4/S5 的轨迹直接复用）。
    show_grid_lines:
        只有画「栅格是什么」的示意图时才打开，否则 400 条线会把图糊掉。
    """
    grid = spec.grid
    size = grid.nx * grid.res
    ax.imshow(
        map_rgb(grid),
        origin="lower",
        extent=(0.0, size, 0.0, size),
        interpolation="nearest",
        zorder=1,
    )
    ax.set_xlim(0.0, size)
    ax.set_ylim(0.0, size)
    ax.set_aspect("equal")

    if path is not None and len(path) > 0:
        ax.plot(
            path[:, 0],
            path[:, 1],
            color=path_color or PALETTE["path"],
            lw=1.6,
            label=path_label,
            zorder=3,
        )

    # 起点：机器人足迹圆 + 朝向箭头
    sx, sy = spec.start
    gx, gy = spec.goal
    if show_robot:
        ax.add_patch(
            plt.Circle((sx, sy), ROBOT_RADIUS, facecolor=PALETTE["robot"], alpha=0.85, zorder=4)
        )
        ax.annotate(
            "",
            xy=(sx + 0.45 * math.cos(spec.start_yaw), sy + 0.45 * math.sin(spec.start_yaw)),
            xytext=(sx, sy),
            arrowprops={"arrowstyle": "-|>", "color": PALETTE["robot"], "lw": 1.6},
            zorder=5,
        )
    else:
        ax.plot([sx], [sy], "o", color=PALETTE["robot"], ms=5, zorder=5)

    # 终点：方框（和圆形的起点区分开，黑白打印也能分）
    ax.plot([gx], [gy], "s", color=PALETTE["goal"], ms=7, zorder=5)
    ax.add_patch(
        plt.Circle((gx, gy), 0.25, facecolor="none", edgecolor=PALETTE["goal"], lw=1.2, zorder=5)
    )

    if show_grid_lines:
        n = grid.nx
        step = 1.0  # 每 1 米一根线
        for k in range(0, int(size) + 1, int(step)):
            ax.axvline(k, color="0.75", lw=0.4, zorder=2)
            ax.axhline(k, color="0.75", lw=0.4, zorder=2)
        _ = n  # 保留，将来画细栅格用

    if title:
        ax.set_title(title, fontsize=10)
    ax.tick_params(labelsize=7)


def figure_styles(
    specs: list[tuple[str, MapSpec]], path: pathlib.Path, *, cols: int = 3
) -> pathlib.Path:
    """把若干 (标题, 地图) 画成网格图并存盘。"""
    setup_matplotlib()
    n = len(specs)
    rows = int(math.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 4.2 * rows), squeeze=False)
    for idx, (title, spec) in enumerate(specs):
        ax = axes[idx // cols][idx % cols]
        draw_map(ax, spec, title=title)
        # 每张图右下角标注关键指标（读者不用回去翻表）
        ax.text(
            0.5,
            -0.10,
            f"起终点 {spec.start_goal_dist:.1f} m · 自由 {spec.grid.free_fraction*100:.0f}%",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=8,
            color="0.30",
        )
    for idx in range(n, rows * cols):
        axes[idx // cols][idx % cols].axis("off")
    fig.tight_layout()
    save_figure(fig, path)
    return path


def figure_grid_anatomy(grid: GridMap, path: pathlib.Path) -> pathlib.Path:
    """画一张「栅格解剖图」：原图 | 距离场 | 可通行掩码。三张并排。"""
    setup_matplotlib()
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))
    size = grid.nx * grid.res

    axes[0].imshow(map_rgb(grid), origin="lower", extent=(0, size, 0, size), interpolation="nearest")
    axes[0].set_title(f"① 占据图（{grid.nx}×{grid.ny} 格，每格 {grid.res*100:.0f} cm）", fontsize=10)

    dist = grid.dist
    im = axes[1].imshow(dist, origin="lower", extent=(0, size, 0, size), cmap="viridis")
    axes[1].set_title("② 距离场 dist：每格到最近障碍的距离 (m)", fontsize=10)
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.03)

    mask = grid.traversable(ROBOT_RADIUS)
    axes[2].imshow(mask, origin="lower", extent=(0, size, 0, size), cmap="gray", vmin=0, vmax=1)
    axes[2].set_title(f"③ 可通行掩码：dist ≥ r = {ROBOT_RADIUS:.2f} m", fontsize=10)

    for ax in axes:
        ax.set_aspect("equal")
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    save_figure(fig, path)
    return path


__all__ = ["KIND_RGB", "map_rgb", "draw_map", "figure_styles", "figure_grid_anatomy", "WALL_THICKNESS"]
