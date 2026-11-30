"""
阶段 9 · 矮障碍（椅子）：LiDAR 看不见、相机看得见的东西。

为什么需要它
------------
前面所有阶段的避障都基于**占据栅格的二维切片**：LiDAR 打一圈，得到「这个方向
多远有东西」。但真实世界里有一类障碍物**根本不在扫描平面上**：椅子、纸箱、
桌子下的横梁、宠物。本项目把椅子建成 **0.15 m 高、低于 0.18 m 的激光平面**，
LiDAR 一个点都打不到，
车会直接撞上去 —— 这就是「视觉关键场景」的物理来源。

在本仿真里，我们让这件事变得可测：

- 椅子**不写进** ``GridMap``（否则 LiDAR 的距离场就包含它了，等于作弊）；
- 椅子只在**相机**里出现：:func:`overlay_chairs` 把它们画到语义图的 ``SEM_FURNITURE``
  类上（相机是俯视的，它看得见地面上的一切，高度无关紧要）；
- 碰撞判定单独算：:func:`collides`。

于是「有视觉 / 无视觉」的差别就是**信息**的差别，不是调参的差别 —— 这正是
验收第 16 条（有语义 − 无语义 ≥ +15 个百分点）要测的东西。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from stage0_env.config import BEV_RES, PED_RADIUS, ROBOT_RADIUS, SEM_FURNITURE
from stage2_perception.camera import _FWD, _RIGHT

#: 椅子半径（m）。0.20 m 和机器人的 0.22 m 差不多大 —— 足够撞上，又不至于堵死走廊。
CHAIR_RADIUS = 0.20

#: 摆椅子时离墙的最小距离（m）：贴着墙摆等于没摆（车本来就绕开了）。
CHAIR_WALL_MARGIN = 0.35


@dataclass(frozen=True)
class Chair:
    """一张椅子：圆心 + 半径。"""

    x: float
    y: float
    r: float = CHAIR_RADIUS

    def distance_to(self, xy: tuple[float, float]) -> float:
        return float(np.hypot(self.x - xy[0], self.y - xy[1]) - self.r)


def place_chairs(
    grid,
    path: np.ndarray,
    rng: np.random.Generator,
    n: int = 3,
    *,
    start_xy: tuple[float, float] | None = None,
    goal_xy: tuple[float, float] | None = None,
    min_clear: float = CHAIR_WALL_MARGIN,
    lateral: tuple[float, float] = (0.0, 0.0),
    clear_for_pass: float = 0.85,
) -> list[Chair]:
    """沿 A* 路径摆 ``n`` 张椅子（就摆在车的必经之路上）。

    关键参数是 ``lateral``：它可以沿路径法向偏移；本项目的默认是 ``(0.0, 0.0)``，
即**放在路径正中**（阶段 9 的对照表就是这么跑出来的）。
若改成横向偏 0.25–0.40 m，会得到一个「绕行更从容」的变体。

    为什么不能放正中？因为 ``0.25–0.40 < ROBOT_RADIUS + CHAIR_RADIUS = 0.42``：
    沿路径中心线开的车必然撞上（Blind 策略因此必撞）；但椅子侧面留出的空隙
    又够车绕过去（``clear_for_pass`` 要求椅子所在位置的净空 ≥ 0.85 m，
    车心离椅子 0.42 m 时还有 0.33 m 余量）。放在正中就成了「一堵墙」，
    连 Oracle 都过不去 —— 那样测的就不是视觉，而是「场景本身无解」。
    """
    from stage3_control.pursuit import path_arclength, point_at_arclength

    if n <= 0 or len(path) < 2:
        return []
    pts = np.asarray(path, dtype=np.float64)
    s = path_arclength(pts)
    total = float(s[-1])
    if total < 2.0:
        return []

    out: list[Chair] = []
    tries = 0
    while len(out) < n and tries < 400:
        tries += 1
        # 留出起点/终点各 1.2 m，否则一出生就压着椅子。
        s_i = float(rng.uniform(1.2, max(1.3, total - 1.2)))
        # 路径在 s_i 处的切向 → 法向，用来做横向偏移。
        j = int(np.searchsorted(s, s_i))
        j = min(max(j, 1), len(pts) - 1)
        t = pts[j] - pts[j - 1]
        nrm = float(np.hypot(t[0], t[1]))
        if nrm < 1e-9:
            continue
        nx, ny = -t[1] / nrm, t[0] / nrm
        off = float(rng.uniform(*lateral)) * (1.0 if rng.random() < 0.5 else -1.0)
        x, y = point_at_arclength(pts, s_i)
        cx, cy = float(x + nx * off), float(y + ny * off)
        if start_xy is not None and np.hypot(cx - start_xy[0], cy - start_xy[1]) < 1.2:
            continue
        if goal_xy is not None and np.hypot(cx - goal_xy[0], cy - goal_xy[1]) < 1.2:
            continue
        if grid.clearance(cx, cy) < max(clear_for_pass, min_clear + CHAIR_RADIUS):
            continue
        if any(np.hypot(c.x - cx, c.y - cy) < 0.8 for c in out):
            continue
        out.append(Chair(cx, cy))
    return out


def chairs_array(chairs: list[Chair]) -> np.ndarray:
    """``(M, 3)`` 的 ``(x, y, r)``，方便塞进 DWA 的 ``obstacles=``。"""
    if not chairs:
        return np.zeros((0, 3), dtype=np.float64)
    return np.array([[c.x, c.y, c.r] for c in chairs], dtype=np.float64)


def overlay_chairs(sem: np.ndarray, pose: tuple[float, float, float], chairs: list[Chair]) -> np.ndarray:
    """把椅子画到语义图上（返回新数组，不改入参）。"""
    if not chairs:
        return sem
    x0, y0, th = float(pose[0]), float(pose[1]), float(pose[2])
    c, s = np.cos(th), np.sin(th)
    wx = x0 + c * _FWD + s * _RIGHT
    wy = y0 + s * _FWD - c * _RIGHT
    out = sem.copy()
    for ch in chairs:
        inside = (wx - ch.x) ** 2 + (wy - ch.y) ** 2 <= (ch.r + 0.5 * BEV_RES) ** 2
        out[inside] = SEM_FURNITURE
    return out


def collides(
    xy: tuple[float, float],
    chairs: list[Chair],
    *,
    robot_radius: float = ROBOT_RADIUS,
) -> bool:
    """车心到任一椅子圆心的距离 < ``robot_radius + chair.r`` 即算撞上。"""
    for ch in chairs:
        if np.hypot(ch.x - xy[0], ch.y - xy[1]) < robot_radius + ch.r:
            return True
    return False


def nearest_chair(xy: tuple[float, float], chairs: list[Chair]) -> float:
    """到最近椅子的边缘距离（没有椅子时返回 ``inf``）。"""
    if not chairs:
        return float("inf")
    return min(ch.distance_to(xy) for ch in chairs)


def grid_with_chairs(grid, chairs: list[Chair], *, margin: float = 0.06):
    """把椅子「写进」栅格，返回一张新地图（用于重新规划）。

    这是真实系统的标准做法：视觉看到障碍 → 更新局部代价地图 →
    全局规划器重算一条绕开的路。只靠 DWA 绕不开 —— 它是**局部**规划器，
    局部目标就在椅子后面时，前向轨迹全被否决，车只会原地打转（实测 Oracle
    策略 100% 超时）。
    """
    from stage1_maps.grid import GridMap, KIND_FURNITURE

    free = grid.free.copy()
    kind = grid.kind.copy()
    yy, xx = np.mgrid[0 : grid.ny, 0 : grid.nx]
    xs = (xx + 0.5) * grid.res
    ys = (yy + 0.5) * grid.res
    for ch in chairs:
        inside = (xs - ch.x) ** 2 + (ys - ch.y) ** 2 <= (ch.r + margin) ** 2
        free[inside] = False
        kind[inside] = KIND_FURNITURE
    return GridMap.from_free(free, kind=kind, res=grid.res)


def grid_with_cells(grid, iy: np.ndarray, ix: np.ndarray):
    """把若干栅格坐标标成障碍，返回新地图（视觉 → 占据栅格更新）。"""
    from stage1_maps.grid import GridMap, KIND_FURNITURE

    free = grid.free.copy()
    kind = grid.kind.copy()
    if len(iy):
        ok = (iy >= 0) & (iy < grid.ny) & (ix >= 0) & (ix < grid.nx)
        free[iy[ok], ix[ok]] = False
        kind[iy[ok], ix[ok]] = KIND_FURNITURE
    return GridMap.from_free(free, kind=kind, res=grid.res)


def describe(chairs: list[Chair]) -> str:
    """一行摘要，报告里用。"""
    if not chairs:
        return "无椅子"
    pts = " ".join(f"({c.x:.2f},{c.y:.2f})" for c in chairs)
    return f"{len(chairs)} 把椅子 {pts}"


__all__ = [
    "CHAIR_RADIUS",
    "CHAIR_WALL_MARGIN",
    "Chair",
    "chairs_array",
    "collides",
    "describe",
    "grid_with_cells",
    "grid_with_chairs",
    "nearest_chair",
    "overlay_chairs",
    "place_chairs",
    "PED_RADIUS",
]
