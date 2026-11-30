"""
阶段 12 · 任务状态机：一句话 → 一条路径 → 一次到达

为什么要状态机
--------------
到这一步，每个零件都有了：地图、感知、控制、规划、局部避障、语言解析。
把它们串起来时，问题不在算法，在**时序**：

- 语言解析只在开头发生一次，不该每拍都做；
- A* 要重算，但不是每拍——图变了才重算（这里简化为「只算一次 + 卡住时重算」）；
- 到没到要判断，判断完要停下来，而不是继续往前开；
- 每一步都要留下「现在处于哪个状态」的证据，否则出了 bug 只能看视频猜。

所以 ``TaskRunner`` 是一个很小的有限状态机::

    PARSE ──ok──> PLAN ──ok──> DRIVE ──到达──> ARRIVED
      │             │             │
      └──fail──> FAILED <─────── 卡住/超时

``step()`` 每拍推进一步并返回 ``TaskStep``（含状态、命令、理由），所以
一个回合的完整轨迹可以存成 JSON 复盘。

与环境的耦合
------------
这里**不**用 Gymnasium 的 ``EMREnv``，而是直接拿 ``GridMap`` 与位姿迭代——
因为状态机要的是「我给它一个位姿，它给我一个动作」，而 Gym 接口是
「我给它一个动作，它给我下一个观测」。这一层薄封装在 ``task.py`` 里完成，
阶段 6 的环境一行不用改。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from stage0_env.config import (
    CONTROL_DT,
    GOAL_RADIUS,
    ROBOT_RADIUS,
    V_MAX,
)
from stage0_env.kinematics import limit_twist, rk4_step, wrap_angle
from stage1_maps.grid import GridMap
from stage3_control.pursuit import PurePursuit, path_arclength, project_on_path
from stage4_astar.astar import plan as astar_plan
from stage4_astar.astar import smooth_path
from stage5_dwa.dwa import DwaController
from stage12_language.language import Intent
from stage12_language.zones import Zone

#: 状态枚举（字符串，便于直接写进 JSON）。
PARSE = "parse"
PLAN = "plan"
DRIVE = "drive"
ARRIVED = "arrived"
FAILED = "failed"
STATES = (PARSE, PLAN, DRIVE, ARRIVED, FAILED)

#: 规划失败 / 执行卡住 / 超时的理由字符串。
REASON_NO_PATH = "no_path"
REASON_STUCK = "stuck"
REASON_TIMEOUT = "timeout"
REASON_BAD_INTENT = "bad_intent"
REASON_BAD_TARGET = "target_not_free"


@dataclass(frozen=True)
class TaskStep:
    """一拍的结果：状态、下发动作、可读理由。"""

    t: float
    state: str
    action: tuple[float, float]
    v: float
    w: float
    distance: float
    reason: str = ""

    def describe(self) -> str:
        return (
            f"t={self.t:5.2f}s {self.state:7s} "
            f"v={self.v:+.2f} w={self.w:+.2f} 距目标 {self.distance:5.2f} m"
            + (f"（{self.reason}）" if self.reason else "")
        )


@dataclass
class TaskResult:
    """一个完整回合的总结。"""

    intent: Intent
    zone: Zone | None
    target: tuple[float, float] | None
    state: str
    t: float
    steps: int
    travelled: float
    final_distance: float
    reason: str = ""
    trace: list[tuple[float, float]] = field(default_factory=list)
    transitions: list[tuple[float, str, str]] = field(default_factory=list)

    @property
    def success(self) -> bool:
        return self.state == ARRIVED

    def describe(self) -> str:
        head = "到达" if self.success else f"失败（{self.reason or self.state}）"
        where = (
            f"目标 ({self.target[0]:.2f}, {self.target[1]:.2f})"
            if self.target is not None
            else "无目标"
        )
        return (
            f"{head}：{where}，用时 {self.t:.1f} s、{self.steps} 拍、"
            f"走了 {self.travelled:.1f} m、最终距离 {self.final_distance:.2f} m"
        )


class TaskRunner:
    """把「意图 → 目标点 → A* → DWA/纯跟踪 → 到达」串成一个状态机。

    参数
    ----
    grid
        已知地图（静态障碍）。视觉/行人等动态障碍不在这里，交给 ``DwaController`` 的
        ``obstacles`` 参数——这一阶段只验证「语言到执行」的链路，不重复阶段 8、9。
    start_xy, start_yaw
        初始位姿。
    controller
        ``"dwa"``（默认，能绕障）或 ``"pursuit"``（更快，但不会绕新出现的障碍）。
    max_t
        总时长上限，超时判失败。
    """

    def __init__(
        self,
        grid: GridMap,
        start_xy: tuple[float, float],
        start_yaw: float = 0.0,
        *,
        controller: str = "dwa",
        max_t: float = 90.0,
        stuck_window: float = 3.0,
        stuck_disp: float = 0.12,
    ) -> None:
        if controller not in ("dwa", "pursuit"):
            raise ValueError(f"controller 只能是 'dwa' 或 'pursuit'，收到 {controller!r}")
        self.grid = grid
        self.controller_name = controller
        self.max_t = float(max_t)
        self.stuck_window = float(stuck_window)
        self.stuck_disp = float(stuck_disp)
        self._dwa = DwaController() if controller == "dwa" else None
        self._pursuit = PurePursuit(v_max=0.35) if controller == "pursuit" else None
        self.reset((float(start_xy[0]), float(start_xy[1]), float(start_yaw)))

    # ---------------------------------------------------------------- 生命周期
    def reset(self, pose: tuple[float, float, float]) -> None:
        self.pose = np.array([pose[0], pose[1], pose[2], 0.0, 0.0], dtype=np.float64)
        self.t = 0.0
        self.steps = 0
        self.travelled = 0.0
        self.state = PARSE
        self.intent: Intent | None = None
        self.zone: Zone | None = None
        self.target: tuple[float, float] | None = None
        self.path: np.ndarray | None = None
        self.reason = ""
        self.transitions: list[tuple[float, str, str]] = []
        self.trace: list[tuple[float, float]] = [(float(self.pose[0]), float(self.pose[1]))]
        self._recent: list[tuple[float, float, float]] = []
        if self._dwa is not None:
            self._dwa.reset(self.pose)

    def _to(self, new_state: str, why: str = "") -> None:
        if new_state == self.state:
            return
        self.transitions.append((self.t, self.state, new_state))
        self.state = new_state
        if why:
            self.reason = why

    # ---------------------------------------------------------------- 各步
    def _do_parse(self, intent: Intent) -> None:
        self.intent = intent
        if not intent.ok:
            self._to(FAILED, REASON_BAD_INTENT)
            return
        if intent.kind == "stop":
            self._to(ARRIVED, "stop")
            return
        self._to(PLAN, "")

    def _target_from_intent(self, intent: Intent, zones: list[Zone]) -> tuple[float, float] | None:
        if intent.kind == "goto_zone":
            for zone in zones:
                if zone.name == intent.zone:
                    self.zone = zone
                    return zone.center
            return None
        if intent.kind == "goto_point":
            return intent.point
        return None

    def _do_plan(self, zones: list[Zone]) -> None:
        assert self.intent is not None
        target = self._target_from_intent(self.intent, zones)
        if target is None:
            self._to(FAILED, REASON_BAD_TARGET)
            return
        self.target = (float(target[0]), float(target[1]))
        # 目标落在不可通行格里时，吸附到最近的可通行格（半径约束由 A* 的膨胀负责）
        if not self.grid.is_free_xy(*self.target):
            gx, gy = self.grid.cell_of(*self.target)
            ok = False
            for r in range(1, 40):
                for dx in range(-r, r + 1):
                    for dy in (-r, r):
                        if self.grid.is_free_cell(int(gx) + dx, int(gy) + dy):
                            self.target = self.grid.world_of(int(gx) + dx, int(gy) + dy)
                            ok = True
                            break
                    if ok:
                        break
                for dy in range(-r + 1, r):
                    for dx in (-r, r):
                        if self.grid.is_free_cell(int(gx) + dx, int(gy) + dy):
                            self.target = self.grid.world_of(int(gx) + dx, int(gy) + dy)
                            ok = True
                            break
                    if ok:
                        break
                if ok:
                    break
            if not ok:
                self._to(FAILED, REASON_BAD_TARGET)
                return
        res = astar_plan(self.grid, (float(self.pose[0]), float(self.pose[1])), self.target)
        if not res.success:
            self._to(FAILED, REASON_NO_PATH)
            return
        self.path = smooth_path(res.path, self.grid)
        self._to(DRIVE, "")

    def _distance(self) -> float:
        if self.target is None:
            return float("inf")
        return float(np.hypot(self.pose[0] - self.target[0], self.pose[1] - self.target[1]))

    def _command(self) -> tuple[float, float, str]:
        """当前状态下的动作（已包含限幅前的 v,ω 与理由）。"""
        assert self.target is not None and self.path is not None
        if self.controller_name == "dwa":
            res = self._dwa.step(self.pose, self.path, self.grid, self.target)  # type: ignore[union-attr]
            return float(res.v), float(res.w), res.reason
        v, w = self._pursuit.step(self.pose, self.path)  # type: ignore[union-attr]
        return float(v), float(w), "pursuit"

    def _check_stuck(self) -> bool:
        """只有**窗口填满之后**才判卡住。

        第一版没加这个条件：起步时窗口里只有两三个采样点，位移必然小于
        ``stuck_disp``，于是出发 0.2 s 就被判卡住。起步慢不是卡住，
        是加速度限幅还没把速度拉起来。
        """
        x, y = float(self.pose[0]), float(self.pose[1])
        self._recent.append((self.t, x, y))
        while self._recent and self.t - self._recent[0][0] > self.stuck_window:
            self._recent.pop(0)
        if len(self._recent) < 2:
            return False
        if self.t - self._recent[0][0] < self.stuck_window * 0.99:
            return False
        x0, y0 = self._recent[0][1], self._recent[0][2]
        return float(np.hypot(x - x0, y - y0)) < self.stuck_disp

    # ---------------------------------------------------------------- 主循环
    def step(self, zones: list[Zone], intent: Intent | None = None) -> TaskStep:
        """推进一步。``intent`` 只在该回合第一拍需要给。"""
        if self.state == PARSE:
            if intent is None:
                raise ValueError("第一拍必须给 intent")
            self._do_parse(intent)
        if self.state == PLAN:
            self._do_plan(zones)

        if self.state in (ARRIVED, FAILED):
            return TaskStep(self.t, self.state, (0.0, 0.0), 0.0, 0.0, self._distance(), self.reason)

        # ---- DRIVE
        v_cmd, w_cmd, why = self._command()
        v, w = limit_twist(
            float(self.pose[3]),
            float(self.pose[4]),
            v_cmd,
            w_cmd,
            CONTROL_DT,
        )
        new_pose = rk4_step(self.pose, v, w, CONTROL_DT)
        self.travelled += float(np.hypot(new_pose[0] - self.pose[0], new_pose[1] - self.pose[1]))
        self.pose = new_pose
        self.t += CONTROL_DT
        self.steps += 1
        self.t += 0.0  # 保持浮点类型
        self.trace.append((float(self.pose[0]), float(self.pose[1])))

        distance = self._distance()
        if distance <= GOAL_RADIUS:
            self._to(ARRIVED, "goal")
        elif self.t >= self.max_t:
            self._to(FAILED, REASON_TIMEOUT)
        elif self._check_stuck():
            self._to(FAILED, REASON_STUCK)

        # 动作换算回归一化坐标，便于与阶段 6/7 的动作空间对照
        act = ((v / V_MAX) * 2.0 - 1.0, float(w) / 1.2)
        return TaskStep(self.t, self.state, act, float(v), float(w), distance, why)

    def run(self, zones: list[Zone], intent: Intent, *, max_steps: int = 2000) -> TaskResult:
        """跑完整回合（第一拍解析意图，之后每拍推进一步）。"""
        pending: Intent | None = intent
        for _ in range(max_steps):
            step = self.step(zones, pending)
            pending = None
            if step.state in (ARRIVED, FAILED):
                break
        return self.result()

    def result(self) -> TaskResult:
        return TaskResult(
            intent=self.intent if self.intent is not None else Intent("unknown", ""),
            zone=self.zone,
            target=self.target,
            state=self.state,
            t=float(self.t),
            steps=int(self.steps),
            travelled=float(self.travelled),
            final_distance=float(self._distance()),
            reason=self.reason,
            trace=[(float(x), float(y)) for x, y in self.trace],
            transitions=list(self.transitions),
        )


def route_length(path: np.ndarray) -> float:
    """折线长度（米）。"""
    if path is None or len(path) < 2:
        return 0.0
    d = np.diff(np.asarray(path, dtype=np.float64), axis=0)
    return float(np.hypot(d[:, 0], d[:, 1]).sum())


def approach_angle(pose: tuple[float, float, float], target: tuple[float, float]) -> float:
    """位姿到目标的方位角（用于「到了以后朝哪」）。"""
    return float(np.arctan2(target[1] - pose[1], target[0] - pose[0]))


__all__ = [
    "ARRIVED",
    "DRIVE",
    "FAILED",
    "PARSE",
    "PLAN",
    "REASON_BAD_INTENT",
    "REASON_BAD_TARGET",
    "REASON_NO_PATH",
    "REASON_STUCK",
    "REASON_TIMEOUT",
    "STATES",
    "TaskResult",
    "TaskRunner",
    "TaskStep",
    "approach_angle",
    "route_length",
]
