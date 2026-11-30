"""
阶段 2 · 俯视语义相机（BEV camera）。

为什么要一个「俯视相机」而不是透视相机？
    因为后面所有阶段（语义融合、语言指令、可视化）都需要一张
    **以车为中心、车头朝上** 的语义图。从一张透视 RGB 反推这张图是
    研究级的问题（单目深度 + 占据预测）；而俯视图是它的「标注答案」。
    所以这个阶段先给出标注，阶段 9 再训练一个分割器去**从 RGB 预测**它 ——
    那时你会看到「真值」和「预测」差多少，这正是 sim-to-real 的核心问题。

坐标约定（BEV，96×96，每像素 6.25 cm，覆盖车身周围 6×6 米）
-----------------------------------------------------------
- 图像 ``[row, col]``：``row=0`` 在车的**正前方** 3 米处，``row=95`` 在正后方 3 米；
  ``col=0`` 是车的**左侧**，``col=95`` 是右侧。
- 像素中心相对车心的坐标：``fwd = (48 - (row+0.5)) * 0.0625``、
  ``right = ((col+0.5) - 48) * 0.0625``。
- 车身坐标系 ``+x`` 向前、``+y`` 向左（阶段 0 的约定），所以 ``y = -right``。

> 现实里这张图对应「车里头顶一颗朝下的深度/语义相机」，或者「地面上的视觉标记」。
> 目标区（绿色）就是地上的标记 —— 真实机器人能看到的只有坐标，这里的
> 目标区是**为了让人看懂**，策略并不依赖它（观测里只用了非空占比）。
"""
from __future__ import annotations

import numpy as np

from stage0_env.config import (
    BEV_PX,
    BEV_RES,
    BEV_SIZE,
    GOAL_ZONE_RADIUS,
    PED_RADIUS,
    SEM_EMPTY,
    SEM_FURNITURE,
    SEM_GOAL,
    SEM_PEDESTRIAN,
    SEM_WALL,
)

#: 语义类别 -> RGB 颜色（0..255）。和 SEM_NAMES 一一对应。
SEM_RGB: dict[int, tuple[int, int, int]] = {
    SEM_EMPTY: (236, 238, 240),
    SEM_WALL: (58, 58, 72),
    SEM_FURNITURE: (150, 156, 166),
    SEM_PEDESTRIAN: (222, 76, 60),
    SEM_GOAL: (34, 158, 84),
}


def bev_axes(px: int = BEV_PX, res: float = BEV_RES) -> tuple[np.ndarray, np.ndarray]:
    """返回每个像素中心的 ``(fwd, right)`` 坐标，形状 ``(px, px)``。

    只算一次（模块级缓存由调用方持有），整张图就是这两张表 + 一次 seeded 采样。
    """
    idx = np.arange(px, dtype=np.float64)
    fwd = (px / 2.0 - (idx + 0.5)) * res
    right = ((idx + 0.5) - px / 2.0) * res
    fwd_grid, right_grid = np.meshgrid(fwd, right, indexing="ij")
    return fwd_grid, right_grid


#: 预计算好的像素坐标表（96×96 的两张 float64，约 147 KB，比每次重算划算）。
_FWD, _RIGHT = bev_axes()


def render_semantic(
    grid,
    pose: tuple[float, float, float],
    *,
    pedestrians: np.ndarray | None = None,
    goal: tuple[float, float] | None = None,
    goal_zone: bool = True,
) -> np.ndarray:
    """渲染一张 ``(96, 96)`` 的语义图，取值 :data:`SEM_*`。

    参数
    ----
    pedestrians:
        ``(k, 2)`` 或 ``(k, 3)``；第三列是半径（默认 :data:`PED_RADIUS`）。
    goal_zone:
        是否把目标区画出来。评测/可视化用 True，训练观测用 False
        （否则「目标区占多少像素」会泄露目标的远近，虽然观测里只用了非空占比）。
    """
    x0, y0, th = float(pose[0]), float(pose[1]), float(pose[2])
    c, s = np.cos(th), np.sin(th)

    # 车体系 -> 世界系：body = (fwd, left) = (fwd, -right)
    wx = x0 + c * _FWD + s * _RIGHT
    wy = y0 + s * _FWD - c * _RIGHT

    ix = np.floor(wx / grid.res).astype(np.int64)
    iy = np.floor(wy / grid.res).astype(np.int64)
    inside = (ix >= 0) & (ix < grid.nx) & (iy >= 0) & (iy < grid.ny)

    sem = np.full((BEV_PX, BEV_PX), SEM_WALL, dtype=np.uint8)  # 视野出界 = 墙
    sem[inside] = grid.kind[iy[inside], ix[inside]]

    if pedestrians is not None and len(pedestrians) > 0:
        peds = np.atleast_2d(np.asarray(pedestrians, dtype=np.float64))
        rad = peds[:, 2] if peds.shape[1] > 2 else np.full(peds.shape[0], PED_RADIUS)
        for (px, py), pr in zip(peds[:, :2], rad):
            d2 = (wx - px) ** 2 + (wy - py) ** 2
            sem[d2 <= pr * pr] = SEM_PEDESTRIAN

    if goal_zone and goal is not None:
        d2 = (wx - goal[0]) ** 2 + (wy - goal[1]) ** 2
        sem[d2 <= GOAL_ZONE_RADIUS**2] = SEM_GOAL

    return sem


def render_rgb(sem: np.ndarray, *, rng: np.random.Generator | None = None, noise: float = 0.03) -> np.ndarray:
    """语义图 -> ``(96, 96, 3)`` uint8 的「照片」。

    这里没有光照、没有透视，只是给每类涂色再加一点噪声 ——
    它是阶段 9 那个分割器的**训练输入**的一个占位版本。到阶段 9 你会发现，
    真正的难点不是「怎么分割」，而是「输入里根本没有足够的线索」。
    """
    img = np.zeros((*sem.shape, 3), dtype=np.float64)
    for cls, color in SEM_RGB.items():
        img[sem == cls] = np.asarray(color, dtype=np.float64) / 255.0
    if rng is not None and noise > 0.0:
        img = img + rng.normal(0.0, noise, img.shape)
    return np.clip(img * 255.0, 0, 255).astype(np.uint8)


def sem_ratio(sem: np.ndarray, *, ignore_goal: bool = True) -> float:
    """非空像素占比（观测第 118 维）。

    这是一个**极低带宽**的视觉信号：一个标量。它的作用不是「看见」，
    而是告诉策略「视觉上周围有东西的比例变了」。阶段 9 会把它换成
    真正的多通道语义图，并证明这个标量不够用。

    为什么把「墙」排除在外？因为墙占的面积主要取决于车离墙多近，
    而离墙多近这件事激光雷达已经知道得很清楚了 —— 再放一遍是冗余，
    还会让策略把「贴墙」和「前面有东西」混为一谈。
    """
    mask = (sem == SEM_FURNITURE) | (sem == SEM_PEDESTRIAN)
    if not ignore_goal:
        mask |= sem == SEM_GOAL
    return float(mask.mean())


def describe_sem(sem: np.ndarray) -> str:
    """一行摘要，打印用。"""
    total = sem.size
    parts = []
    for cls, name in ((SEM_EMPTY, "空"), (SEM_WALL, "墙"), (SEM_FURNITURE, "家具"),
                      (SEM_PEDESTRIAN, "行人"), (SEM_GOAL, "目标")):
        n = int((sem == cls).sum())
        parts.append(f"{name} {n/total*100:4.1f}%")
    return f"{BEV_SIZE:.1f}×{BEV_SIZE:.1f} m @ {BEV_RES*100:.2f} cm/px | " + " ".join(parts)
