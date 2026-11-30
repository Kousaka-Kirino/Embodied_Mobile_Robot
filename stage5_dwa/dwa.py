"""
阶段 5 · DWA 控制器：把「窗口 → 推演 → 打分 → 选一个」串成一条闭环策略。

和阶段 4 的关系
---------------
A* 给的是**全局**折线：它知道整张地图，但不知道车现在速度多少、这一拍转得过来吗。
DWA 给的是**这一拍**的 (v, ω)：它只看 1 秒内会不会撞，但不知道 20 米外的门在哪。
两者级联就是最经典的 make-plan-then-execute：

    A* 折线 ──局部目标（前视 1.2 m）──> DWA 每一拍选速度 ──> 轮速

三个必须处理的失败模式
----------------------
1. **局部极小**（凹形障碍）：局部目标在墙后面，所有前向轨迹都撞墙，
   车会顶在墙上原地抖。判据是「2 秒内位移不到 0.1 m」，处理是原地转 0.8 秒。
2. **全被否决**（``n_valid == 0``）：窗口里没有一条不撞的轨迹。
   这时不能强行开，只能停下来（``blocked``），交给上层重新规划。
3. **在目标附近画圈**：局部目标换成真目标之后，朝向分和速度分打架，
   车会绕着目标转。用「目标 1.2 m 内把速度上限压到 v·d/1.2」解决。

为什么要单独一个类
------------------
因为「卡死」和「恢复」是**带状态**的：它必须记住上次移动的位置和时间。
纯函数算不出「我卡了 2 秒」这件事。这是本阶段唯一有内部状态的模块。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from stage0_env.config import (
    CONTROL_DT,
    DWA_CLEARANCE_CAP,
    DWA_GOAL_SWITCH,
    DWA_HORIZON,
    DWA_LOOKAHEAD,
    DWA_MARGIN,
    DWA_N_V,
    DWA_N_W,
    DWA_PATH_CAP,
    DWA_RECOVER_TIME,
    DWA_SIM_DT,
    DWA_STUCK_TIME,
    DWA_W_CLEARANCE,
    DWA_W_HEADING,
    DWA_W_PATH,
    DWA_W_SPEED,
    ROBOT_RADIUS,
    V_MAX,
    W_MAX,
)
from stage0_env.kinematics import wrap_angle
from stage1_maps.grid import GridMap
from stage3_control.pursuit import path_arclength, point_at_arclength, project_on_path
from stage5_dwa.rollout import (
    clearance_batch,
    min_clearance,
    rollout_arc,
    rollout_batch,
)
from stage5_dwa.scoring import ScoreParts, score_batch
from stage5_dwa.window import Window, dynamic_window, sample_controls

#: 没有前向动作可选时，原地转向用的角速度（占最大值的比例）。
RECOVER_W_RATIO = 0.8
#: 判定「卡住」的位移阈值（米）。
STUCK_DISP = 0.10


@dataclass
class DwaResult:
    """一拍 DWA 的完整决策记录（评测和调试都靠它）。"""

    v: float
    w: float
    score: float
    reason: str
    traj: np.ndarray
    min_clearance: float
    n_valid: int
    local_goal: tuple[float, float]
    window: Window
    parts: ScoreParts | None = None

    def describe(self) -> str:
        return (
            f"({self.v:.2f} m/s, {self.w:+.2f} rad/s) J={self.score:.3f} "
            f"净空 {self.min_clearance:.2f} m 有效 {self.n_valid} 条 [{self.reason}]"
        )


@dataclass
class DwaController:
    """DWA 控制器。无状态调用用 :func:`dwa_step`。"""

    n_v: int = DWA_N_V
    n_w: int = DWA_N_W
    horizon: float = DWA_HORIZON
    sim_dt: float = DWA_SIM_DT
    dt: float = CONTROL_DT
    margin: float = DWA_MARGIN
    lookahead: float = DWA_LOOKAHEAD
    goal_switch: float = DWA_GOAL_SWITCH
    stuck_time: float = DWA_STUCK_TIME
    recover_time: float = DWA_RECOVER_TIME
    radius: float = ROBOT_RADIUS
    w_heading: float = DWA_W_HEADING
    w_clearance: float = DWA_W_CLEARANCE
    w_path: float = DWA_W_PATH
    w_speed: float = DWA_W_SPEED
    clearance_cap: float = DWA_CLEARANCE_CAP
    path_cap: float = DWA_PATH_CAP
    #: 内部计时（秒），只在 ``step`` 时增长。
    _now: float = field(default=0.0, init=False, repr=False)
    _anchor: tuple[float, float] = field(default=(0.0, 0.0), init=False, repr=False)
    _anchor_time: float = field(default=0.0, init=False, repr=False)
    _recover_until: float = field(default=-1.0, init=False, repr=False)
    _recover_dir: float = field(default=1.0, init=False, repr=False)
    n_recover: int = field(default=0, init=False)
    n_blocked: int = field(default=0, init=False)

    # ------------------------------------------------------------------
    def reset(self, state: np.ndarray | None = None) -> None:
        """清空计时器（换回合时必须调用，否则上一回合的「卡死」会带过来）。"""
        self._now = 0.0
        self._anchor = (float(state[0]), float(state[1])) if state is not None else (0.0, 0.0)
        self._anchor_time = 0.0
        self._recover_until = -1.0
        self._recover_dir = 1.0
        self.n_recover = 0
        self.n_blocked = 0

    # ------------------------------------------------------------------
    def local_target(
        self,
        state: np.ndarray,
        path: np.ndarray,
        goal_xy: tuple[float, float],
    ) -> tuple[float, float]:
        """在全局路径上取前视点；离目标够近时直接用真目标。"""
        gx, gy = goal_xy
        d_goal = math.hypot(gx - state[0], gy - state[1])
        if d_goal <= self.goal_switch or len(path) < 2:
            return (float(gx), float(gy))
        s, _, _ = project_on_path(state, path)
        total = float(path_arclength(path)[-1])
        if s + self.lookahead >= total:
            return (float(gx), float(gy))
        p = point_at_arclength(path, s + self.lookahead)
        return (float(p[0]), float(p[1]))

    # ------------------------------------------------------------------
    def _recovery_command(self, state: np.ndarray, target: tuple[float, float]) -> tuple[float, float]:
        """原地转向：朝目标一侧转，目标恰好在正前方时按固定方向。"""
        bearing = math.atan2(target[1] - state[1], target[0] - state[0])
        err = wrap_angle(bearing - state[2])
        if abs(err) < 0.05:
            d = self._recover_dir
        else:
            d = 1.0 if err > 0 else -1.0
        return 0.0, d * RECOVER_W_RATIO * W_MAX

    # ------------------------------------------------------------------
    def step(
        self,
        state: np.ndarray,
        path: np.ndarray,
        grid: GridMap,
        goal_xy: tuple[float, float],
        *,
        obstacles: np.ndarray | None = None,
        social_weight: float = 0.0,
        social_gap: float = 0.30,
        obstacle_margin: float = 0.0,
    ) -> DwaResult:
        """走一拍：返回 (v, ω) 与为什么这么选。

        Args:
            obstacles: 可选的动态障碍 ``(M, 3)``，每行 ``(x, y, radius)``
                （阶段 8 的行人）。真撞（轨迹插进圆里）仍然否决；
                「离得近但没撞」改成扣分，避免 6 个人的走廊里一条候选都不剩。
            social_weight: 离动态障碍太近的扣分权重（0 = 完全忽略舒适度）。
            social_gap: 希望保持的额外间隙（米）。
            obstacle_margin: 硬否决时额外留的余量（米）。默认 0 = 沿「擦着过」
                的边界走；阶段 9 的椅子用 0.06 —— 车有 80 ms 的电机惯性，
                恰好卡在边界上的轨迹在真实积分里会擦进圆内。
        """
        self._now += self.dt
        target = self.local_target(state, path, goal_xy)
        window = dynamic_window(state[3], state[4], self.dt)

        # ---- 卡死检测：2 秒挪不到 10 cm 就进入恢复 ----
        x, y = float(state[0]), float(state[1])
        if math.hypot(x - self._anchor[0], y - self._anchor[1]) >= STUCK_DISP:
            self._anchor = (x, y)
            self._anchor_time = self._now
        if self._now - self._anchor_time >= self.stuck_time and self._now >= self._recover_until:
            self._recover_until = self._now + self.recover_time
            self._anchor_time = self._now
            self.n_recover += 1
            # 卡住时朝目标反方向转一下，换一个观察角，下一拍再试
            self._recover_dir = -self._recover_dir
        if self._now < self._recover_until:
            v, w = self._recovery_command(state, target)
            traj = rollout_arc(state, v, w, horizon=self.horizon, sim_dt=self.sim_dt)
            return DwaResult(
                v=v, w=w, score=0.0, reason="recover", traj=traj,
                min_clearance=min_clearance(grid, traj), n_valid=0,
                local_goal=target, window=window,
            )

        # ---- 采样 + 推演 + 打分（整批算，见 rollout_batch 的说明）----
        ctrl = sample_controls(
            window, n_v=self.n_v, n_w=self.n_w, include=(float(state[3]), float(state[4]))
        )
        stop_at = self.radius + self.margin
        trajs = rollout_batch(state, ctrl, horizon=self.horizon, sim_dt=self.sim_dt)
        # 判撞看整段最小净空，打分用末端净空（理由见 rollout.end_clearance）
        clr_min, clr_end = clearance_batch(grid, trajs)
        valid = clr_min >= stop_at
        d_obs: np.ndarray | None = None
        if obstacles is not None and len(obstacles):
            # 行人当作圆：**真撞**（轨迹离圆心小于「车半径 + 行人半径」）才否决；
            # 「靠得太近」改成扣分 —— 硬否决会让 6 个人的走廊一条候选都不剩，
            # 车就停死在那里（阶段 8 的 crowded 场景实测过：成功率掉到 40%）。
            obs = np.atleast_2d(np.asarray(obstacles, dtype=float))
            if obs.shape[1] >= 2:
                oxy = obs[:, :2]
                orad = obs[:, 2] if obs.shape[1] >= 3 else np.full(len(obs), self.radius)
                d2 = ((trajs[:, :, None, :2] - oxy[None, None, :, :]) ** 2).sum(axis=-1)
                d_obs = np.sqrt(d2).min(axis=(1, 2))
                valid &= d_obs >= (float(orad.max()) + self.radius + obstacle_margin)
                n_valid = int(valid.sum())
        n_valid = int(valid.sum())
        if n_valid == 0:
            self.n_blocked += 1
            traj = np.asarray([state[:3]], dtype=float)
            return DwaResult(
                v=0.0, w=0.0, score=0.0, reason="blocked", traj=traj,
                min_clearance=min_clearance(grid, traj), n_valid=0,
                local_goal=target, window=window,
            )

        total, parts = score_batch(
            trajs, ctrl[:, 0], target_xy=target, path=path, min_clear=clr_end,
            w_heading=self.w_heading, w_clearance=self.w_clearance,
            w_path=self.w_path, w_speed=self.w_speed,
        )
        total = np.where(valid, total, -np.inf)
        if d_obs is not None and social_weight > 0.0:
            # 社交距离：离最近行人越近扣得越多（软成本，硬约束上面已经否决了真撞）
            desired = float(np.max(np.atleast_2d(np.asarray(obstacles, dtype=float))[:, 2])) \
                + self.radius + social_gap
            total = total - social_weight * np.clip((desired - d_obs) / max(desired, 1e-6), 0.0, 1.0)

        # 平手时：先比总分，再比速度（快），最后比 |ω|（直）
        # np.lexsort 的主键放在最后：(-|ω|, -v, -total) 升序 ⇔ total > v > -|ω| 递减取第一
        order = np.lexsort((np.abs(ctrl[:, 1]), -ctrl[:, 0], -total))
        idx = int(order[0])
        v_best, w_best = float(ctrl[idx, 0]), float(ctrl[idx, 1])
        res = DwaResult(
            v=v_best, w=w_best, score=float(parts["heading"][idx] * self.w_heading
                                            + parts["clearance"][idx] * self.w_clearance
                                            + parts["path"][idx] * self.w_path
                                            + parts["speed"][idx] * self.w_speed),
            reason="ok",
            traj=trajs[idx], min_clearance=float(clr_min[idx]), n_valid=n_valid,
            local_goal=target, window=window,
            parts=ScoreParts(
                heading=float(parts["heading"][idx]),
                clearance=float(parts["clearance"][idx]),
                path=float(parts["path"][idx]),
                speed=float(parts["speed"][idx]),
                total=float(total[idx]),
            ),
        )
        # 目标附近限速：1.2 m 内速度上限线性压到 0，避免绕着目标转圈
        d_goal = math.hypot(goal_xy[0] - x, goal_xy[1] - y)
        if d_goal < self.goal_switch and res.v > 0.0:
            cap = max(0.05, V_MAX * d_goal / self.goal_switch)
            if res.v > cap:
                res.v = cap
                res.traj = rollout_arc(state, res.v, res.w, horizon=self.horizon, sim_dt=self.sim_dt)
                res.min_clearance = min_clearance(grid, res.traj)
        return res


# ----------------------------------------------------------------------
def dwa_step(
    state: np.ndarray,
    path: np.ndarray,
    grid: GridMap,
    goal_xy: tuple[float, float],
    *,
    controller: DwaController | None = None,
) -> DwaResult:
    """无状态调用：没有「卡死」记忆，适合单拍演示与单元测试。"""
    ctrl = controller or DwaController()
    return ctrl.step(state, path, grid, goal_xy)
