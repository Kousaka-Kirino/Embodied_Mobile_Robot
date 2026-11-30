"""
阶段 5 · 打分：135 条候选轨迹，凭什么选这一条？

DWA 的评价函数是四项加权和（Fox 1997 的原始形式，这里按本项目的需求调过）::

    J = w_h · 朝向分 + w_c · 净空分 + w_p · 贴合分 + w_s · 速度分

四项都被归一到 [0, 1]，所以权重可以直接解释成「这一项最多值多少」：

- **朝向分**：轨迹末端的车头对着局部目标吗？对着 1 分，背对 0 分。
- **净空分**：车体边缘离障碍还有多少余量？0.6 m 以上满分，贴着走 0 分。
- **贴合分**：轨迹离全局路径（A* 给的折线）有多远？在线上 1 分，偏 1 m 得 0 分。
- **速度分**：跑得快不快？``v / V_MAX``。

为什么不能只看「朝向 + 速度」
------------------------------
这两项会把车直接怼进墙里 —— 墙后面的目标朝向最好、速度也能拉满。
净空分负责「别撞」，贴合分负责「别绕远路」，四项各管一件事，
少一项就会看到一种典型的失败方式（阶段 8 的失败分类学会逐条对上）。

一个反直觉的细节
----------------
速度分只奖励**线速度**、不奖励角速度。奖励角速度会让车在原地转圈拿分，
这是 DWA 调参时最常见的退化行为。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from stage0_env.config import (
    DWA_CLEARANCE_CAP,
    DWA_PATH_CAP,
    DWA_W_CLEARANCE,
    DWA_W_HEADING,
    DWA_W_PATH,
    DWA_W_SPEED,
    ROBOT_RADIUS,
    V_MAX,
)
from stage0_env.kinematics import wrap_angle


@dataclass(frozen=True)
class ScoreParts:
    """一条候选轨迹的四项分数与加权总分（全部在 [0, 1]，总分 ≤ 权重和）。"""

    heading: float
    clearance: float
    path: float
    speed: float
    total: float

    def describe(self) -> str:
        return (
            f"J={self.total:.3f}（朝向 {self.heading:.2f} / 净空 {self.clearance:.2f} / "
            f"贴合 {self.path:.2f} / 速度 {self.speed:.2f}）"
        )


def heading_score(traj: np.ndarray, target_xy: tuple[float, float]) -> float:
    """末端车头与「末端→目标」方向的夹角，越小越好。"""
    if len(traj) == 0:
        return 0.0
    x, y, th = traj[-1]
    bearing = math.atan2(target_xy[1] - y, target_xy[0] - x)
    err = abs(wrap_angle(bearing - th))
    return 1.0 - err / math.pi


def clearance_score(min_clear: float, *, cap: float = DWA_CLEARANCE_CAP) -> float:
    """车体边缘到障碍的余量，归一化到 [0, 1]。"""
    margin = min_clear - ROBOT_RADIUS
    if cap <= 0.0:
        return 0.0
    return float(np.clip(margin / cap, 0.0, 1.0))


def distance_to_polyline(points: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """``(K, 2)`` 的点到 ``(M, 2)`` 折线的最短距离，返回 ``(K,)``。"""
    if len(poly) == 0:
        return np.full(len(points), np.inf)
    if len(poly) == 1:
        return np.linalg.norm(points - poly[0], axis=1)
    a = poly[:-1]
    b = poly[1:]
    seg = b - a
    seg_len2 = np.einsum("ij,ij->i", seg, seg)
    seg_len2 = np.where(seg_len2 < 1e-18, 1e-18, seg_len2)
    rel = points[:, None, :] - a[None, :, :]
    t = np.einsum("kij,ij->ki", rel, seg) / seg_len2[None, :]
    t = np.clip(t, 0.0, 1.0)
    closest = a[None, :, :] + t[..., None] * seg[None, :, :]
    d = np.linalg.norm(points[:, None, :] - closest, axis=2)
    return d.min(axis=1)


def path_score(
    traj: np.ndarray,
    path: np.ndarray,
    *,
    cap: float = DWA_PATH_CAP,
    stride: int = 5,
) -> float:
    """轨迹整体贴合全局路径的程度。

    只取每 5 个推演点算一次距离：轨迹是光滑圆弧，20 个点里取 5 个已经足够，
    但耗时能省 4 倍（这是每拍 135 条 × 20 点的一部分，省下来是纯利润）。
    """
    if len(path) == 0 or len(traj) == 0:
        return 1.0
    pts = traj[:: max(1, stride), :2]
    if len(pts) == 0:
        pts = traj[:1, :2]
    d = float(distance_to_polyline(pts, path[:, :2]).max())
    if cap <= 0.0:
        return 0.0
    return float(np.clip(1.0 - d / cap, 0.0, 1.0))


def speed_score(v: float, *, v_max: float = V_MAX) -> float:
    """线速度归一化。倒车（v<0）给 0 分。"""
    return float(np.clip(v / v_max, 0.0, 1.0))


def combine(
    heading: float,
    clearance: float,
    path: float,
    speed: float,
    *,
    w_heading: float = DWA_W_HEADING,
    w_clearance: float = DWA_W_CLEARANCE,
    w_path: float = DWA_W_PATH,
    w_speed: float = DWA_W_SPEED,
) -> ScoreParts:
    """四项加权求和（权重全为正，所以总分越大越好）。"""
    total = (
        w_heading * heading
        + w_clearance * clearance
        + w_path * path
        + w_speed * speed
    )
    return ScoreParts(heading, clearance, path, speed, total)


def score_trajectory(
    traj: np.ndarray,
    v: float,
    *,
    target_xy: tuple[float, float],
    path: np.ndarray,
    min_clear: float,
    w_heading: float = DWA_W_HEADING,
    w_clearance: float = DWA_W_CLEARANCE,
    w_path: float = DWA_W_PATH,
    w_speed: float = DWA_W_SPEED,
) -> ScoreParts:
    """把一条轨迹的四个分量一次算完。"""
    return combine(
        heading_score(traj, target_xy),
        clearance_score(min_clear),
        path_score(traj, path),
        speed_score(v),
        w_heading=w_heading,
        w_clearance=w_clearance,
        w_path=w_path,
        w_speed=w_speed,
    )


# ==== 批量版：135 条候选一次算完 ====
# 逐个调用上面四个函数时，135 次 NumPy 调用的解释器开销比数学本身还贵。
# 批量版把四项都摊成 (N,) 的数组运算，语义与上面逐条版逐位一致（verify 会查）。


def heading_score_batch(traj_ends: np.ndarray, target_xy: tuple[float, float]) -> np.ndarray:
    """``(N, 3)`` 的轨迹末端 → ``(N,)`` 朝向分。"""
    dx = target_xy[0] - traj_ends[:, 0]
    dy = target_xy[1] - traj_ends[:, 1]
    err = np.abs(wrap_angle(np.arctan2(dy, dx) - traj_ends[:, 2]))
    return np.clip(1.0 - err / math.pi, 0.0, 1.0)


def clearance_score_batch(min_clear: np.ndarray, *, cap: float = DWA_CLEARANCE_CAP) -> np.ndarray:
    """``(N,)`` 的净空 → ``(N,)`` 净空分（车体边缘之外的余量才计入）。"""
    c = np.asarray(min_clear, dtype=float)
    if cap <= 0.0:
        return np.zeros_like(c)
    return np.clip((c - ROBOT_RADIUS) / cap, 0.0, 1.0)


def path_score_batch(
    trajs: np.ndarray,
    path: np.ndarray,
    *,
    cap: float = DWA_PATH_CAP,
    stride: int = 5,
) -> np.ndarray:
    """``(N, K, 3)`` 的轨迹批 → ``(N,)`` 贴合分。"""
    n = trajs.shape[0]
    if len(path) == 0:
        return np.ones(n)
    pts = trajs[:, :: max(1, stride), :2]  # (N, M, 2)
    flat = pts.reshape(-1, 2)
    d = distance_to_polyline(flat, path[:, :2]).reshape(n, -1).max(axis=1)
    if cap <= 0.0:
        return np.zeros(n)
    return np.clip(1.0 - d / cap, 0.0, 1.0)


def speed_score_batch(v: np.ndarray, *, v_max: float = V_MAX) -> np.ndarray:
    """``(N,)`` 线速度 → ``(N,)`` 速度分。"""
    return np.clip(np.asarray(v, dtype=float) / v_max, 0.0, 1.0)


def score_batch(
    trajs: np.ndarray,
    v: np.ndarray,
    *,
    target_xy: tuple[float, float],
    path: np.ndarray,
    min_clear: np.ndarray,
    w_heading: float = DWA_W_HEADING,
    w_clearance: float = DWA_W_CLEARANCE,
    w_path: float = DWA_W_PATH,
    w_speed: float = DWA_W_SPEED,
    stride: int = 5,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """整个候选集一次打分。

    返回 ``(total (N,), parts)``，``parts`` 里是四个 ``(N,)`` 分量，
    方便调用方把「被否决」的候选置成 ``-inf`` 之后再取最大值。
    """
    parts = {
        "heading": heading_score_batch(trajs[:, -1, :], target_xy),
        "clearance": clearance_score_batch(min_clear),
        "path": path_score_batch(trajs, path, stride=stride),
        "speed": speed_score_batch(v),
    }
    total = (
        w_heading * parts["heading"]
        + w_clearance * parts["clearance"]
        + w_path * parts["path"]
        + w_speed * parts["speed"]
    )
    return total, parts
