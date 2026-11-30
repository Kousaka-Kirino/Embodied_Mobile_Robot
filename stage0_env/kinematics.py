"""
阶段 0 · 运动学与本项目的「物理真相」。

为什么阶段 0 要专门做运动学？
    后面所有东西 —— 激光雷达、A*、DWA、PPO 的 200 万步训练、评测报告 ——
    都建立在同一句话上：「给定 (v, omega)，车下一时刻在哪」。
    这句话如果错了，你会在第 7 阶段看到「训练不收敛」，然后花两周去调
    PPO 的超参；而真正的原因是积分器把 0.02 秒当成了 0.2 秒。

本模块回答四个问题
------------------
1. 角度怎么对齐？            -> :func:`wrap_angle`
2. 神经网络输出的 [-1, 1] 怎么变成速度？ -> :func:`action_to_twist`
3. 从指令速度到真实速度有什么限制？     -> :func:`limit_twist`
4. 真实速度怎么推位姿？       -> :func:`exact_step` / :func:`rk4_step`

状态向量约定
------------
``state = [x, y, theta, v, omega]``
    x, y    世界系位置（米）
    theta   车头朝向（弧度，相对 +x 轴，逆时针为正，已 wrap）
    v       线速度（米/秒，>= 0）
    omega   角速度（弧度/秒）

为什么用「精确解」还要写「RK4」？
    :func:`exact_step` 只在 v、omega 恒定时才是精确的，而真实控制里它们是变的。
    :func:`rk4_step` 处理变化的情况，代价是单步有 O(dt^5) 的局部误差。
    两者都在这里实现，是为了在验收时**互相校验**：恒定输入下它们必须对得上
    （误差 < 1e-9），否则说明其中一个写错了。这是本项目所有「验证」的范式：
    不是「看起来对」，而是「两条独立路径算出同一个数」。
"""
from __future__ import annotations

import math

import numpy as np

from stage0_env.config import (
    A_MAX,
    ACTION_V_OFFSET,
    ACTION_V_SCALE,
    ALPHA_MAX,
    MOTOR_TAU,
    V_MAX,
    W_MAX,
    WHEEL_BASE,
    WHEEL_RADIUS,
)

#: 状态向量的切片位置，避免满代码 `state[3]` 这种看不懂的下标。
SX, SY, STH, SV, SW = 0, 1, 2, 3, 4
#: 状态维度。
STATE_DIM = 5
#: 角速度小于它时按「直线」处理，避免 v/omega 除零。
OMEGA_EPS = 1e-9


# ============================================================================
# 1. 角度
# ============================================================================
def wrap_angle(angle: float | np.ndarray) -> float | np.ndarray:
    """把任意角度 wrap 到 ``(-pi, pi]``。

    为什么不是 ``[-pi, pi)``？
        因为「目标在正后方」时我们希望得到 ``+pi`` 而不是 ``-pi``：
        ``theta_g - theta`` 为 ``-pi`` 还是 ``+pi`` 会让 sin/cos 相同、
        但「往哪边转」的打印结果相反，排查问题时很折磨人。约定成闭开区间后
        所有模块（控制、观测、评测）用的都是同一个数。

    参数
    ----
    angle:
        标量或数组，单位弧度。

    返回
    ----
    与输入同形状的数组/标量，范围 ``(-pi, pi]``。

    例子
    ----
    >>> round(wrap_angle(0.0), 6)
    0.0
    >>> round(wrap_angle(3 * math.pi), 6)     # 3pi 与 pi 同向
    3.141593
    >>> round(wrap_angle(-3 * math.pi), 6)    # -3pi 也 wrap 到 +pi
    3.141593
    """
    arr = np.asarray(angle, dtype=np.float64)
    wrapped = (arr + math.pi) % (2.0 * math.pi) - math.pi
    # (a + pi) % 2pi - pi 的值域是 [-pi, pi)，把 -pi 挪到 +pi，得到 (-pi, pi]。
    wrapped = np.where(np.isclose(wrapped, -math.pi), math.pi, wrapped)
    if np.ndim(angle) == 0:
        return float(wrapped)
    return wrapped


def angle_diff(target: float, current: float) -> float:
    """从 ``current`` 转到 ``target`` 的最短有符号转角，范围 ``(-pi, pi]``。

    「最短」很重要：如果目标在右后方 10 度，车应该往右转 10 度，
    而不是往左转 350 度。所有基于「朝向误差」的控制器都用这个函数。
    """
    return float(wrap_angle(target - current))


# ============================================================================
# 2. 动作 <-> 速度
# ============================================================================
def action_to_twist(action: np.ndarray | tuple[float, float]) -> tuple[float, float]:
    """把策略输出 ``a in [-1, 1]^2`` 映射成期望的 ``(v, omega)``。

    映射：``v = V_MAX * (a0 + 1) / 2``，``omega = W_MAX * a1``。

    为什么这么设计？
        - ``a0 = -1`` 对应停车，``a0 = +1`` 对应满速：PPO 用 tanh 输出，
          天然落在 (-1, 1)，正好把整个速度区间用满，不会「挤在一头」。
        - 不允许倒车（v >= 0）。倒车会让「前进奖励」和「碰撞判据」都要特判，
          而它对「从 A 点到 B 点」这个任务没有价值。

    返回
    ----
    ``(v_cmd, omega_cmd)``，单位米/秒与弧度/秒。这是**期望**速度，
    还没经过加速度限幅（见 :func:`limit_twist`）。
    """
    a = np.asarray(action, dtype=np.float64).reshape(2)
    v_cmd = float(V_MAX * (a[0] + ACTION_V_OFFSET) * ACTION_V_SCALE)
    w_cmd = float(W_MAX * a[1])
    return v_cmd, w_cmd


def twist_to_action(v: float, omega: float) -> np.ndarray:
    """:func:`action_to_twist` 的逆映射，用于「把专家轨迹喂给策略」这类场景。"""
    a0 = 2.0 * float(v) / V_MAX - 1.0
    a1 = float(omega) / W_MAX
    return np.clip(np.array([a0, a1], dtype=np.float64), -1.0, 1.0)


def twist_to_wheels(v: float, omega: float) -> tuple[float, float]:
    """差速底盘解算：``v_l = v - omega*b/2``，``v_r = v + omega*b/2``。

    返回左右轮**线速度**（米/秒）。正 omega（左转）时右轮更快，符合直觉。
    """
    half = omega * WHEEL_BASE / 2.0
    return float(v - half), float(v + half)


def wheels_to_twist(v_left: float, v_right: float) -> tuple[float, float]:
    """差速底盘正解：``v = (v_r + v_l)/2``，``omega = (v_r - v_l)/b``。"""
    return (
        float((v_right + v_left) / 2.0),
        float((v_right - v_left) / WHEEL_BASE),
    )


def wheels_to_rpm(v_left: float, v_right: float) -> tuple[float, float]:
    """轮线速度 -> 电机转速（RPM）。只用于在文档里和真实底盘对照。"""
    scale = 60.0 / (2.0 * math.pi * WHEEL_RADIUS)
    return float(v_left * scale), float(v_right * scale)


# ============================================================================
# 3. 执行器限制
# ============================================================================
def limit_twist(
    v: float,
    omega: float,
    v_cmd: float,
    w_cmd: float,
    dt: float,
    tau: float = MOTOR_TAU,
    a_max: float = A_MAX,
    alpha_max: float = ALPHA_MAX,
) -> tuple[float, float]:
    """一阶惯性 + 加速度限幅：给出 ``dt`` 之后**真实**能达到的 ``(v, omega)``。

    模型：``a = clip((v_cmd - v) / tau, -a_max, a_max)``，然后 ``v += a * dt``。

    为什么要一阶惯性？
        真实的轮子不会「请求 0.6 m/s 就瞬间 0.6 m/s」。没有这一项时，
        策略会学到「满舵 + 满速」这种在真机上会打滑的动作，然后
        仿真里 95%、真机上 0% —— 这种落差是 sim-to-real 最常见的死因。

    为什么先限加速度再积分？
        ``tau`` 只决定「响应多快」，``a_max`` 是硬约束（电机扭矩上限）。
        两者叠加才既平滑又有上限。先算期望加速度、再裁剪，最后积分。
    """
    if dt <= 0.0:
        return float(v), float(omega)
    a_des = (float(v_cmd) - float(v)) / max(tau, 1e-6)
    a = float(np.clip(a_des, -a_max, a_max))
    v_new = float(v) + a * dt

    al_des = (float(w_cmd) - float(omega)) / max(tau, 1e-6)
    al = float(np.clip(al_des, -alpha_max, alpha_max))
    w_new = float(omega) + al * dt

    # 硬约束：线速度不许倒车、不许超上限；角速度同理。
    v_new = float(np.clip(v_new, 0.0, V_MAX))
    w_new = float(np.clip(w_new, -W_MAX, W_MAX))
    return v_new, w_new


# ============================================================================
# 4. 位姿积分
# ============================================================================
def exact_step(state: np.ndarray, v: float, omega: float, dt: float) -> np.ndarray:
    """恒定 ``(v, omega)`` 下 ``dt`` 秒后的精确位姿（圆弧解析解）。

    直线（``|omega| < OMEGA_EPS``）::

        x' = x + v*dt*cos(theta)
        y' = y + v*dt*sin(theta)

    圆弧（半径 ``r = v/omega``）::

        dtheta = omega*dt
        x' = x + r*(sin(theta+dtheta) - sin(theta))
        y' = y - r*(cos(theta+dtheta) - cos(theta))

    直接对 ``x += v*cos(theta)*dt`` 做欧拉积分会在转弯时把车「推」到圆外，
    每步误差 ~ O(dt^2)，60 秒后偏出去 10 厘米以上 —— 正好是碰撞判定的量级。
    所以**能用解析解就用解析解**。
    """
    s = np.asarray(state, dtype=np.float64)
    x, y, th = float(s[SX]), float(s[SY]), float(s[STH])
    if abs(omega) < OMEGA_EPS:
        x_new = x + v * dt * math.cos(th)
        y_new = y + v * dt * math.sin(th)
        th_new = th
    else:
        dth = omega * dt
        r = v / omega
        x_new = x + r * (math.sin(th + dth) - math.sin(th))
        y_new = y - r * (math.cos(th + dth) - math.cos(th))
        th_new = th + dth
    out = s.copy()
    out[SX], out[SY], out[STH] = x_new, y_new, wrap_angle(th_new)
    out[SV], out[SW] = v, omega
    return out


def _derivative(state: np.ndarray, v: float, omega: float) -> np.ndarray:
    """连续时间运动学导数 ``[dx, dy, dtheta, dv, domega]``。

    v、omega 视为外部输入（在积分区间内由执行器模型决定那条更慢的曲线），
    这里只管几何。
    """
    th = float(state[STH])
    return np.array(
        [v * math.cos(th), v * math.sin(th), omega, 0.0, 0.0],
        dtype=np.float64,
    )


def rk4_step(state: np.ndarray, v: float, omega: float, dt: float) -> np.ndarray:
    """经典 4 阶 Runge-Kutta 推进一步（恒定 v、omega）。

    和 :func:`exact_step` 用两种完全不同的方法算同一件事，验收时互相比对。
    恒定输入下两者之差应 < 1e-9 —— 对不上就说明某一个有 bug。
    """
    s = np.asarray(state, dtype=np.float64)
    k1 = _derivative(s, v, omega)
    k2 = _derivative(s + 0.5 * dt * k1, v, omega)
    k3 = _derivative(s + 0.5 * dt * k2, v, omega)
    k4 = _derivative(s + dt * k3, v, omega)
    out = s + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    out[STH] = wrap_angle(out[STH])
    out[SV], out[SW] = v, omega
    return out


def simulate(
    state: np.ndarray,
    twist: tuple[float, float],
    n_steps: int,
    dt: float,
    method: str = "exact",
) -> np.ndarray:
    """在恒定 ``twist`` 下连推 ``n_steps`` 步，返回 ``(n_steps+1, 5)`` 轨迹。

    用于验收（画圆、比直线）和文档里的示意图；训练循环不用它 —— 那里要的是
    每步都能改动作。
    """
    stepper = exact_step if method == "exact" else rk4_step
    traj = np.empty((n_steps + 1, STATE_DIM), dtype=np.float64)
    traj[0] = np.asarray(state, dtype=np.float64)
    for i in range(n_steps):
        traj[i + 1] = stepper(traj[i], twist[0], twist[1], dt)
    return traj


# ============================================================================
# 5. 坐标变换
# ============================================================================
def world_to_robot(state: np.ndarray, points: np.ndarray) -> np.ndarray:
    """把世界坐标点 ``(N, 2)`` 变到车体系（+x 车头，+y 车左）。

    激光雷达、BEV 相机都在车体系下工作；地图、A*、评测都在世界系下工作。
    这两个系之间的转换要写**一次**，并且只有这一份实现。
    """
    pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
    th = float(state[STH])
    c, s = math.cos(th), math.sin(th)
    d = pts - np.array([float(state[SX]), float(state[SY])])
    # 旋转 -theta：把世界系的 +x 转到车头。
    rx = c * d[:, 0] + s * d[:, 1]
    ry = -s * d[:, 0] + c * d[:, 1]
    return np.stack([rx, ry], axis=1)


def robot_to_world(state: np.ndarray, points: np.ndarray) -> np.ndarray:
    """车体系点 ``(N, 2)`` 变回世界系，是 :func:`world_to_robot` 的逆。"""
    pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
    th = float(state[STH])
    c, s = math.cos(th), math.sin(th)
    wx = c * pts[:, 0] - s * pts[:, 1] + float(state[SX])
    wy = s * pts[:, 0] + c * pts[:, 1] + float(state[SY])
    return np.stack([wx, wy], axis=1)


def body_heading_to_world(angle_body: float, theta: float) -> float:
    """车体系角度 -> 世界系角度（只是加朝向，再 wrap）。

    激光雷达每一束的编号 i 对应车体系角度；要把点画到地图上、或者算它
    打到哪面墙，都要先转成世界系角度。
    """
    return float(wrap_angle(angle_body + theta))
