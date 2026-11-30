"""
阶段 6 · 回合账本：把一回合的结局归到某一个**确定的**类别里。

为什么必须分类
--------------
只报「成功率 78%」没有信息量：剩下的 22% 是撞了、卡住了、还是走错方向了？
不同的失败方式对应完全不同的修法，而且它们的**比例本身就是结论**（阶段 8 的
失败分类学就是把这个账本按难度、按障碍密度拆开看）。

契约里冻结了五种失败（``FAILURE_MODES``）::

    collision      车体（半径 0.22 m 的圆）与障碍/行人相交
    timeout        t ≥ 60 s 还没到
    stuck          4 s 内净位移 < 0.10 m（原地打转、顶着墙推）
    out_of_bounds  车心出了地图外 1.0 m（逻辑上不该发生，发生了就是 bug）
    error          环境内部异常（兜底，不允许静默吞掉）

成功只有一种：``reached``，且**必须没碰撞**。允许"擦着过去算成功"会让指标
失去意义 —— 现场演示撞一下墙就结束了。

为什么卡死判定用「窗口内最大位移」而不是「当前速度」
--------------------------------------------------
车速为 0 有两种情况：正常停车（到终点了）和原地打转。量的变化率会骗人，
位移不会。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from stage0_env.config import (
    EPISODE_T_MAX,
    GOAL_RADIUS,
    OOB_MARGIN,
    ROBOT_RADIUS,
    STUCK_DISP,
    STUCK_WINDOW,
)
from stage1_maps.grid import GridMap


@dataclass
class EpisodeTracker:
    """逐拍累积回合统计。``reset`` 之后开始记。"""

    grid: GridMap
    goal: tuple[float, float]
    start_xy: tuple[float, float]
    start_distance: float = 0.0
    t: float = 0.0
    steps: int = 0
    travelled: float = 0.0
    min_clearance: float = math.inf
    min_range: float = math.inf
    prev_xy: tuple[float, float] = (0.0, 0.0)
    _history: list[tuple[float, float, float]] = field(default_factory=list)

    def reset(self, state: np.ndarray) -> None:
        self.start_distance = math.hypot(state[0] - self.goal[0], state[1] - self.goal[1])
        self.t = 0.0
        self.steps = 0
        self.travelled = 0.0
        self.min_clearance = math.inf
        self.min_range = math.inf
        self.prev_xy = (float(state[0]), float(state[1]))
        self._history = [(0.0, float(state[0]), float(state[1]))]

    # ------------------------------------------------------------------
    def observe(self, state: np.ndarray, min_range: float, dt: float) -> None:
        """记一拍：时间、路程、净空、最近障碍距离，以及位置历史。"""
        x, y = float(state[0]), float(state[1])
        self.t += dt
        self.steps += 1
        self.travelled += math.hypot(x - self.prev_xy[0], y - self.prev_xy[1])
        self.prev_xy = (x, y)
        self._history.append((self.t, x, y))
        clear = float(self.grid.clearance(x, y))
        self.min_clearance = min(self.min_clearance, clear)
        if not math.isnan(min_range):
            self.min_range = min(self.min_range, float(min_range))

    # ------------------------------------------------------------------
    def stuck(self) -> bool:
        """过去 ``STUCK_WINDOW`` 秒里的净位移是否小于 ``STUCK_DISP``。"""
        if self.t < STUCK_WINDOW:
            return False
        t_cut = self.t - STUCK_WINDOW
        px, py = self.prev_xy
        # 找到窗口起点之后的第一个点，与当前点比净位移
        for tt, hx, hy in self._history:
            if tt >= t_cut:
                return math.hypot(px - hx, py - hy) < STUCK_DISP
        return False

    def out_of_bounds(self) -> bool:
        x, y = self.prev_xy
        return (
            x < -OOB_MARGIN
            or y < -OOB_MARGIN
            or x > self.grid.width + OOB_MARGIN
            or y > self.grid.height + OOB_MARGIN
        )

    def collided(self) -> bool:
        """车心到最近障碍的距离 < 车半径。距离场已量化到半格（2.5 cm）。"""
        x, y = self.prev_xy
        return collides(self.grid, x, y)

    def reached(self) -> bool:
        x, y = self.prev_xy
        return math.hypot(x - self.goal[0], y - self.goal[1]) <= GOAL_RADIUS

    def timeout(self) -> bool:
        return self.t >= EPISODE_T_MAX

    # ------------------------------------------------------------------
    def classify(self, *, collided: bool, reached: bool) -> tuple[str, bool]:
        """返回 ``(outcome, terminated)``。

        ``terminated`` 表示「真的结束了」（到达或碰撞），``truncated``
        （超时/卡死）在调用方单独处理 —— 这是 Gymnasium 的语义：
        terminated 的转移动要 ``done=True`` 地算回报，truncated 则要做
        bootstrap。阶段 8 的统计会把两者分开算。
        """
        if collided:
            return "collision", True
        if reached:
            return "reached", True
        if self.out_of_bounds():
            return "out_of_bounds", True
        if self.timeout():
            return "timeout", False
        if self.stuck():
            return "stuck", False
        return "running", False

    def summary(self) -> dict[str, float]:
        return {
            "t": self.t,
            "steps": float(self.steps),
            "travelled": self.travelled,
            "min_clearance": self.min_clearance,
            "min_range": self.min_range,
            "start_distance": self.start_distance,
        }


def collides(grid, x: float, y: float) -> bool:
    """车心 (x, y) 处是否与障碍相交。

    地图外**不算碰撞**：``grid.clearance`` 对越界点会把索引夹到边界格，
    那里距离场必然是「贴着墙」，直接查会把「车跑出地图」误判成撞墙。
    越界由 :meth:`EpisodeTracker.out_of_bounds` 负责，两者不要混。
    环境 ``step`` 与回合账本都必须走这一个函数，否则两边的判定会漂。
    """
    if not grid.in_bounds_xy(x, y):
        return False
    return float(grid.clearance(x, y)) < ROBOT_RADIUS


__all__ = ["EpisodeTracker", "collides"]
