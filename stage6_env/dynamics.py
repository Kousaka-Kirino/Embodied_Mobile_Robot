"""
阶段 6 · 动作执行：一拍控制指令怎么变成 0.1 秒后的车姿。

为什么需要单独一个文件
----------------------
阶段的 0–5 里，「执行」这件事是各管各的：

- 阶段 3 的 ``limit_twist`` 管加速度限幅与一阶惯性；
- 阶段 0 的 ``rk4_step`` 管积分；
- 阶段 5 的闭环里，我们自己写了 ``for _ in range(5): state = rk4_step(...)``。

到了强化学习，这段代码每回合要跑 600 次、训练时要跑上百万次，所以把它固定成
一个函数、一个频率契约，比散落在各处更好查错：

::

    控制频率 10 Hz  →  一拍控制 dt = 0.1 s
    仿真频率 50 Hz  →  一拍控制 = 5 个子步，每个 0.02 s
    动作 a ∈ [-1, 1]² → (v_cmd, ω_cmd)

``v_cmd`` 与 ``ω_cmd`` 先过电机模型（一阶惯性 τ=0.08 s + 加速度上限），再以
50 Hz 用 RK4 积分。这样「动作」与「物理」之间有一层真实的滞后 —— 策略不能靠
「一拍之内瞬移」作弊，也就学不到那种作弊行为。

为什么不直接把动作当加速度
--------------------------
因为底盘给的是**速度**指令（``cmd_vel``）。把它建模成加速度会更"标准"，但
实测的直流电机在 0.1 s 内基本跟得上速度指令（τ=0.08 s），一阶惯性 + 加速度
限幅已经足够真实，而且少一个要调的积分器。
"""
from __future__ import annotations

import numpy as np

from stage0_env.config import (
    ACTION_REPEAT,
    A_MAX,
    CONTROL_DT,
    MOTOR_TAU,
    SIM_DT,
    V_MAX,
    W_MAX,
)
from stage0_env.kinematics import action_to_twist, limit_twist, rk4_step


def clip_action(action: np.ndarray) -> np.ndarray:
    """把动作夹到 [-1, 1]²。

    强化学习的策略网络输出经过 ``tanh`` 后本来就在 (-1, 1)，但脚本策略
    （A*、DWA）直接给物理量，所以夹一步是必须的 —— 这也是 ``gymnasium``
    的 ``check_env`` 要求的。
    """
    a = np.asarray(action, dtype=float).ravel()
    if a.size != 2:
        raise ValueError(f"动作必须是 2 维，收到 {a.shape}")
    return np.clip(a, -1.0, 1.0)


def execute(
    state: np.ndarray,
    action: np.ndarray,
    *,
    dt: float = CONTROL_DT,
    repeat: int = ACTION_REPEAT,
    substep: float = SIM_DT,
) -> np.ndarray:
    """执行一拍动作，返回新的状态（``[x, y, θ, v, ω]``，不修改入参）。

    步骤：

    1. 动作 → 速度指令：``v = V_MAX·(a0+1)/2``、``ω = W_MAX·a1``；
    2. 过电机模型：``limit_twist(当前 v, 当前 ω, 指令, dt)`` —— 加加速度上限、
       加一阶惯性、把线速度夹在 ``[0, V_MAX]``（不倒车）；
    3. 以 ``substep`` 为步长、RK4 积分 ``repeat`` 次。

    注意第 2 步用的是**整拍** ``dt=0.1``，不是 0.02：电机模型描述的是「0.1 秒内
    跟得上多少」，一步一算才是对的；拆成 5 个 0.02 s 去算会把惯性算小。
    """
    st = np.array(state, dtype=float, copy=True)
    a = clip_action(action)
    v_cmd, w_cmd = action_to_twist(a)
    v, w = limit_twist(st[3], st[4], v_cmd, w_cmd, dt, tau=MOTOR_TAU, a_max=A_MAX)
    for _ in range(repeat):
        st = rk4_step(st, v, w, substep)
        st[3], st[4] = v, w
    return st


def twist_of(action: np.ndarray) -> tuple[float, float]:
    """动作对应的**指令**速度（未经电机限幅），给日志与画图用。"""
    v, w = action_to_twist(clip_action(action))
    return float(v), float(w)


def action_bounds() -> tuple[np.ndarray, np.ndarray]:
    """动作空间的上下界（``gymnasium.spaces.Box`` 要用）。"""
    return np.array([-1.0, -1.0]), np.array([1.0, 1.0])


#: 一次 ``execute`` 让车最多走多远（满速、一拍）—— 轨迹平滑/卡死检测会用到。
MAX_STEP_DISTANCE = V_MAX * CONTROL_DT


__all__ = [
    "MAX_STEP_DISTANCE",
    "action_bounds",
    "clip_action",
    "execute",
    "twist_of",
]
