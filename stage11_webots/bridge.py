"""
阶段 11 · Webots 与 2D 世界的「接口契约」

这一段代码存在的唯一理由，是回答一个很容易被忽视的问题：

> 仿真器和训练环境之间，到底有哪些东西会对不上？

答案是五样，而且每一样都会**静默出错**（不报错、只是行为慢慢变怪）：

1. **世界坐标**：Webots 用 ENU（x 东、y 北、z 天），我们的栅格是「x 向右、y 向上」。
   两者同向，但 yaw 的符号、以及 ``rotation`` 字段用的「轴角」表示，必须显式转换。
2. **激光角度**：Webots 的 ``horizontalResolution = n`` 表示「从 −fov/2 到 +fov/2，
   **两端都含**」，共 n 个点，间距 ``fov/(n−1)``；我们的 360 束是「从 −π 开始，
   间距 ``2π/n``，**不含** +π」。差半个束宽，直接取下标会让障碍物「横着走」。
3. **时间步**：Webots 的 ``basicTimeStep`` 是 20 ms，控制器每个基本步都会被调一次；
   我们的决策频率是 10 Hz。所以每 5 帧才算一次动作，中间保持轮速。
4. **电机单位**：``wb_motor_set_velocity`` 吃的是 rad/s，不是 m/s，也不是 RPM。
5. **位姿获取**：只有 supervisor 能读自己的 ``translation``/``rotation``；普通机器人
   只能靠里程计，而里程计会漂。这一阶段用 supervisor 读真值，并在文档里写明
   「真机没有这个特权」——和阶段 6 的位姿真值假设是同一件事。

``bridge.py`` 只放**纯函数 + 一个不依赖 Webots 的类**，所以 verify 能全部跑通；
真正跟 Webots 说话的那 40 行胶水在 ``controller.py`` 里，本机不执行。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from stage0_env.config import (
    ACTION_REPEAT,
    CONTROL_DT,
    LIDAR_BEAMS,
    ROBOT_RADIUS,
    SIM_DT,
    V_MAX,
    W_MAX,
    WHEEL_RADIUS,
)
from stage2_perception.observation import ObservationBuilder

#: Webots 的 Lidar 用 ``numberOfLayers × horizontalResolution`` 描述点数。
WEBOTS_FOV = 2.0 * math.pi
#: 一个控制周期包含几个基本步（50 Hz 基本步、10 Hz 决策 → 5）。
SUBSTEPS = int(round(CONTROL_DT / SIM_DT))
assert SUBSTEPS == ACTION_REPEAT, "控制周期必须是基本步的整数倍"


# ==== 1. 坐标与角度 ========================================================


def yaw_from_rotation(axis_angle: tuple[float, float, float, float]) -> float:
    """Webots ``rotation`` 字段（轴 + 角，右手系）→ 平面 yaw。

    对绕 z 轴旋转（轴 ≈ (0,0,±1)）直接取角度并按轴方向定符号；轴不沿 z 时
    取投影角。返回值 wrap 到 (-π, π]。
    """
    ax, ay, az, angle = axis_angle
    norm = math.sqrt(ax * ax + ay * ay + az * az)
    if norm < 1e-9:
        return 0.0
    az /= norm
    yaw = angle * (1.0 if az >= 0.0 else -1.0)
    return wrap_angle(yaw)


def wrap_angle(angle):
    """把角度折到 (-π, π]。标量与数组都能用（数组版本供重采样做广播比较）。"""
    wrapped = (np.asarray(angle, dtype=float) + math.pi) % (2.0 * math.pi) - math.pi
    # 恰好落在 -π 上的点抬回 +π，保证值域是 (-π, π] 而不是 [-π, π)
    wrapped = np.where(wrapped == -math.pi, math.pi, wrapped)
    return float(wrapped) if np.ndim(wrapped) == 0 else wrapped


def state_to_webots(state: tuple[float, float, float]) -> tuple[float, float, float, float]:
    """``(x, y, yaw)`` → Webots 的 ``translation`` 与 ``rotation`` 字段值。"""
    x, y, yaw = state
    return (x, y, 0.0, 0.0, 0.0, 1.0, wrap_angle(yaw))


def webots_to_state(
    translation: tuple[float, float, float],
    rotation: tuple[float, float, float, float],
) -> tuple[float, float, float]:
    """Webots 的 ``translation`` + ``rotation`` → ``(x, y, yaw)``。"""
    return (float(translation[0]), float(translation[1]), yaw_from_rotation(rotation))


# ==== 2. 激光重采样 ========================================================


def ours_angles(n: int = LIDAR_BEAMS) -> np.ndarray:
    """我们的 360 束角度：第 i 束 = −π + i·2π/n（不含 +π）。"""
    return -math.pi + np.arange(n, dtype=float) * (2.0 * math.pi / n)


def webots_angles(n: int = LIDAR_BEAMS, *, fov: float = WEBOTS_FOV) -> np.ndarray:
    """Webots 的 n 束角度：从 −fov/2 到 +fov/2，**两端都含**，间距 fov/(n−1)。"""
    if n <= 1:
        return np.zeros(1, dtype=float)
    return -fov / 2.0 + np.arange(n, dtype=float) * (fov / (n - 1))


def nearest_index_table(n: int = LIDAR_BEAMS, *, fov: float = WEBOTS_FOV) -> np.ndarray:
    """我们的第 i 束 → Webots 的第几束（最近邻）；落在视野外的束记 **-1**。

    差半个束宽看着无害，但它会让「正前方」在 n=360 时偏 0.5°；如果还叠上
    ``fov`` 不是 2π（比如 270° 雷达），直接按下标读就会**整体错位 45°**，
    而视野外的那 90° 根本没有数据——必须显式标成「盲区」，不能拿边界的值凑数。
    """
    ours = ours_angles(n)
    theirs = webots_angles(n, fov=fov)
    diff = np.abs(wrap_angle(ours[:, None] - theirs[None, :]))
    best = diff.min(axis=1)
    table = diff.argmin(axis=1).astype(int)
    # 允许的误差：相邻束间距的一半再放宽 1%（浮点比较），超出即视为视野外
    step = fov / max(n - 1, 1)
    table[best > step * 0.5 * 1.01] = -1
    return table


def scan_webots_to_ours(
    ranges: np.ndarray, *, fov: float = WEBOTS_FOV, fill: float = math.inf
) -> np.ndarray:
    """把 Webots 返回的距离数组重排成我们的束序（NaN/None 统一成 ``fill``）。"""
    values = np.asarray(ranges, dtype=float)
    table = nearest_index_table(len(values), fov=fov)
    safe = np.where(table < 0, 0, table)
    out = values[safe]
    out[table < 0] = fill
    out[~np.isfinite(out)] = fill
    return out


# ==== 3. 电机单位 ==========================================================


def wheel_angular_velocity(v_left: float, v_right: float) -> tuple[float, float]:
    """轮子线速度 (m/s) → 电机角速度 (rad/s)。"""
    return (v_left / WHEEL_RADIUS, v_right / WHEEL_RADIUS)


def wheel_rpm(v_left: float, v_right: float) -> tuple[float, float]:
    """轮子线速度 (m/s) → RPM，方便和 ``maxVelocity`` 对照。"""
    wl, wr = wheel_angular_velocity(v_left, v_right)
    return (wl * 60.0 / (2.0 * math.pi), wr * 60.0 / (2.0 * math.pi))


def twist_to_wheels(v: float, omega: float, *, half_base: float | None = None) -> tuple[float, float]:
    """``(v, ω)`` → 左右轮线速度。"""
    from stage0_env.config import WHEEL_BASE

    half = WHEEL_BASE / 2.0 if half_base is None else half_base
    return (v - omega * half, v + omega * half)


# ==== 4. 传感器帧与桥接 ====================================================


@dataclass
class SensorFrame:
    """一帧传感器数据，字段与 Webots 的设备一一对应。"""

    stamp: float
    pose: tuple[float, float, float]  # (x, y, yaw)
    ranges: np.ndarray  # 已重排成我们的束序、单位米
    sem: np.ndarray | None = None  # 96×96 uint8 语义图，没有相机时为 None


@dataclass
class VehicleCommand:
    """桥的输出：给电机的角速度 + 便于日志的中间量。"""

    left_rad_s: float
    right_rad_s: float
    v: float
    omega: float
    action: np.ndarray
    control_step: int
    reason: str = "drive"

    def describe(self) -> str:
        return (
            f"#{self.control_step} v={self.v:+.3f} m/s ω={self.omega:+.3f} rad/s → "
            f"轮速 {self.left_rad_s:+.2f}/{self.right_rad_s:+.2f} rad/s（{self.reason}）"
        )


@dataclass
class WebotsBridge:
    """把「Webots 的一帧」变成「一个动作 + 两个轮子角速度」。

    决策频率与传感器频率不同：Webots 每个基本步（20 ms）调用一次控制器，
    而我们只在每 ``SUBSTEPS`` 帧（100 ms）重新决策一次，中间保持上一条轮速命令。
    这个「保持」必须显式写出来——如果每帧都重新算，动作速率惩罚的实际含义
    （每 0.1 s 的变化）就和训练时对不上了。
    """

    policy: object
    goal_xy: tuple[float, float]
    builder: ObservationBuilder = field(default_factory=ObservationBuilder)
    substeps: int = SUBSTEPS
    v_max: float = V_MAX
    w_max: float = W_MAX
    shield: object | None = None
    prev_action: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float32))
    _frame_index: int = 0
    _last: VehicleCommand | None = None
    commands: list[VehicleCommand] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.builder.reset(np.full(LIDAR_BEAMS, math.inf))

    @property
    def control_steps(self) -> int:
        return len(self.commands)

    def _action_of(self, obs: np.ndarray) -> np.ndarray:
        if hasattr(self.policy, "predict"):
            action, _ = self.policy.predict(obs, deterministic=True)
        else:
            action = self.policy(obs)
        return np.clip(np.asarray(action, dtype=np.float32).reshape(2), -1.0, 1.0)

    def step(self, frame: SensorFrame) -> VehicleCommand:
        """喂一帧传感器，拿到这一帧该下发的轮速。"""
        # _frame_index 数的是「已喂过多少帧」。首帧（0）立刻决策，之后
        # 每 substeps 帧决策一次：0、5、10…… 恰好 10 Hz；不会出现「首帧后 4 帧」。
        if self._last is not None and self._frame_index % self.substeps != 0:
            # 非决策帧：保持上一条命令
            held = VehicleCommand(
                self._last.left_rad_s,
                self._last.right_rad_s,
                self._last.v,
                self._last.omega,
                self._last.action,
                self._last.control_step,
                "hold",
            )
            self._frame_index += 1
            return held

        x, y, theta = frame.pose
        state = np.array([x, y, theta, 0.0, 0.0], dtype=float)
        d_g = float(np.hypot(self.goal_xy[0] - x, self.goal_xy[1] - y))
        prev = self.prev_action
        obs = self.builder.build(state, self.goal_xy, prev, frame.ranges, sem=frame.sem)
        action = self._action_of(obs)

        v = self.v_max * (float(action[0]) + 1.0) / 2.0
        w = self.w_max * float(action[1])
        reason = "drive"
        if self.shield is not None:
            decision = self.shield.filter(v, w, frame.ranges, v_cur=0.0, dt=CONTROL_DT)
            v, w = decision.v_out, decision.w_out
            reason = decision.reason
        left, right = twist_to_wheels(v, w)
        left_rad, right_rad = wheel_angular_velocity(left, right)
        self.prev_action = action
        cmd = VehicleCommand(
            left_rad_s=left_rad,
            right_rad_s=right_rad,
            v=v,
            omega=w,
            action=action,
            control_step=self.control_steps + 1,
            reason=reason,
        )
        self.commands.append(cmd)
        self._last = cmd
        self._frame_index += 1
        return cmd


__all__ = [
    "SUBSTEPS",
    "WEBOTS_FOV",
    "SensorFrame",
    "VehicleCommand",
    "WebotsBridge",
    "nearest_index_table",
    "ours_angles",
    "scan_webots_to_ours",
    "state_to_webots",
    "twist_to_wheels",
    "webots_angles",
    "webots_to_state",
    "wheel_angular_velocity",
    "wheel_rpm",
    "wrap_angle",
    "yaw_from_rotation",
]
