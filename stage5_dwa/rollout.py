"""
阶段 5 · 推演：把一条 (v, ω) 变成「未来 1 秒我会经过哪些点」。

为什么用圆弧而不是欧拉积分
--------------------------
DWA 每拍要推演 135 条候选轨迹，每条 20 个点，也就是每拍 2700 次积分。
用 RK4 是浪费：在 1 秒、0.6 m/s 的尺度上，**匀速圆弧的闭式解**才是对的 ——
(v, ω) 常数时车走的本来就是一个半径 ``r = v/ω`` 的圆弧，一步到位，误差为零。

推演出的轨迹要回答两个问题：

1. 这条轨迹会撞上东西吗？（整段的最小净空 < 车半径）
2. 这条轨迹走到头时离障碍多远？（末端净空，用来打分）

两个都靠阶段 1 算好的**距离场**（``GridMap.dist``）回答：查表 O(1)，
不用逐条射线求交。这是整个 DWA 能跑到 1 毫秒量级的关键。

为什么要 ``rollout_batch``
--------------------------
单条单条地算，135 条就是 135 次 NumPy 调用，光解释器开销就 5 ms 以上。
把「135 条 × 21 点」摊成一个 ``(135, 21, 3)`` 的数组一次算完，
同样的数学、少一个数量级的 Python 开销 —— 实测从 13 ms/步降到 1.5 ms/步。

::: 距离场是按格子查的，轨迹点是连续坐标，所以净空有半格（2.5 cm）的量化误差。
::: 对「在候选里挑一个」完全够用，但验收「净空是否小于车半径」时要把这个误差算进去。
"""
from __future__ import annotations

import math

import numpy as np

from stage0_env.config import DWA_HORIZON, DWA_SIM_DT, ROBOT_RADIUS
from stage1_maps.grid import GridMap

#: 角速度小于它就当成直线（``r = v/ω`` 会炸成无穷大）。
W_EPS = 1e-9


def _traj_points(state: np.ndarray, v: np.ndarray, w: np.ndarray, n: int, sim_dt: float) -> np.ndarray:
    """核心公式：对 ``(N,)`` 的 v、w 一次算出 ``(N, K, 3)`` 的圆弧点。"""
    t = np.arange(n + 1, dtype=float) * sim_dt  # (K,)
    x0, y0, th0 = float(state[0]), float(state[1]), float(state[2])
    v = v[:, None]
    w = w[:, None]
    th = th0 + w * t[None, :]
    straight = np.abs(w) < W_EPS
    # 直线部分
    xs_line = x0 + v * t[None, :] * math.cos(th0)
    ys_line = y0 + v * t[None, :] * math.sin(th0)
    # 圆弧部分：r = v/ω；w≈0 时把 r 置 0 避免除零（结果会被 where 丢掉）
    r = np.where(straight, 0.0, v / np.where(straight, 1.0, w))
    xs_arc = x0 + r * (np.sin(th) - math.sin(th0))
    ys_arc = y0 - r * (np.cos(th) - math.cos(th0))
    xs = np.where(straight, xs_line, xs_arc)
    ys = np.where(straight, ys_line, ys_arc)
    return np.stack([xs, ys, th], axis=2)


def rollout_arc(
    state: np.ndarray,
    v: float,
    w: float,
    *,
    horizon: float = DWA_HORIZON,
    sim_dt: float = DWA_SIM_DT,
) -> np.ndarray:
    """从 ``state`` 出发、以恒定 (v, ω) 推演 ``horizon`` 秒。

    返回 ``(K, 3)``：每行 ``(x, y, θ)``，第 0 行是当前状态，步长 ``sim_dt``。

    用匀速圆弧的闭式解::

        ω ≈ 0:  x(t) = x0 + v·t·cosθ0        y(t) = y0 + v·t·sinθ0
        ω ≠ 0:  r = v/ω
                x(t) = x0 + r·(sin(θ0+ωt) − sinθ0)
                y(t) = y0 − r·(cos(θ0+ωt) − cosθ0)
    """
    if sim_dt <= 0.0:
        raise ValueError(f"sim_dt 必须为正，收到 {sim_dt!r}")
    n = int(round(horizon / sim_dt))
    return _traj_points(state, np.array([float(v)]), np.array([float(w)]), n, sim_dt)[0]


def rollout_batch(
    state: np.ndarray,
    controls: np.ndarray,
    *,
    horizon: float = DWA_HORIZON,
    sim_dt: float = DWA_SIM_DT,
) -> np.ndarray:
    """``(N, 2)`` 的 (v, ω) → ``(N, K, 3)`` 的轨迹批。"""
    if sim_dt <= 0.0:
        raise ValueError(f"sim_dt 必须为正，收到 {sim_dt!r}")
    ctrl = np.asarray(controls, dtype=float)
    if ctrl.ndim != 2 or ctrl.shape[1] != 2:
        raise ValueError(f"controls 形状必须是 (N, 2)，收到 {ctrl.shape}")
    n = int(round(horizon / sim_dt))
    return _traj_points(state, ctrl[:, 0], ctrl[:, 1], n, sim_dt)


def grid_indices(grid: GridMap, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """把 ``(…, 2)`` 世界坐标换成 ``(ix, iy, inside)``；越界的格子索引被夹到边界。"""
    ix = np.floor(points[..., 0] / grid.res).astype(np.int64)
    iy = np.floor(points[..., 1] / grid.res).astype(np.int64)
    inside = (ix >= 0) & (ix < grid.nx) & (iy >= 0) & (iy < grid.ny)
    ix = np.clip(ix, 0, grid.nx - 1)
    iy = np.clip(iy, 0, grid.ny - 1)
    return ix, iy, inside


def _dist_at(grid: GridMap, points: np.ndarray) -> np.ndarray:
    """``(…, 2)`` 的点 → 同形状的距离场读数；越界读 0（地图外没有自由空间）。"""
    ix, iy, inside = grid_indices(grid, points)
    d = grid.dist[iy, ix].astype(float)
    d[~inside] = 0.0
    return d


def min_clearance(grid: GridMap, traj: np.ndarray) -> float:
    """轨迹上离障碍最近的距离（米）。越界视为 0。"""
    if len(traj) == 0:
        return 0.0
    return float(_dist_at(grid, traj[:, :2]).min())


def end_clearance(grid: GridMap, traj: np.ndarray) -> float:
    """轨迹**末端**离障碍的距离（米）。

    为什么打分用末端、判撞用最小值：

    - 判撞必须看整段（中间擦到就是撞了，``min_clearance``）；
    - 打分只看末端。用整段最小值打分是个陷阱：车从 1.2 m 宽的缝里穿过去时，
      轨迹中段的净空必然很小，于是「站着不动」反而比「穿过去」得分高，
      车会停在缝口一辈子。
    """
    if len(traj) == 0:
        return 0.0
    return float(_dist_at(grid, traj[-1:, :2])[0])


def clearance_batch(grid: GridMap, trajs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(N, K, 3)`` 的轨迹批 → ``(整段最小净空 (N,), 末端净空 (N,))``。"""
    d = _dist_at(grid, trajs[..., :2])  # (N, K)
    return d.min(axis=1), d[:, -1]


def hits(grid: GridMap, traj: np.ndarray, radius: float = ROBOT_RADIUS) -> bool:
    """这条轨迹在推演窗口内会不会撞上（圆心距障碍 < ``radius``）。"""
    return min_clearance(grid, traj) < radius


def collision_time(grid: GridMap, traj: np.ndarray, radius: float = ROBOT_RADIUS) -> float:
    """第一次「撞上」发生在第几个推演点（秒）；不撞返回 ``inf``。"""
    if len(traj) == 0:
        return math.inf
    d = _dist_at(grid, traj[:, :2])
    bad = np.nonzero(d < radius)[0]
    if len(bad) == 0:
        return math.inf
    return float(bad[0]) * DWA_SIM_DT


def describe_traj(traj: np.ndarray) -> str:
    """一行话描述一条轨迹：走了多远、转了多大弯。"""
    if len(traj) < 2:
        return "空轨迹"
    dx = traj[-1, 0] - traj[0, 0]
    dy = traj[-1, 1] - traj[0, 1]
    dist = math.hypot(dx, dy)
    turn = math.degrees(traj[-1, 2] - traj[0, 2])
    return f"位移 {dist:.3f} m，转了 {turn:+.1f}°，{len(traj)} 个点"
