"""阶段 3 · PID 控制器（带抗积分饱和与微分低通）。

这一阶段要回答的问题是：**给定一条路径，车怎么跟着走**。答案分两层：

- 几何层（`pursuit.py`）：纯跟踪，只看「前视点在哪儿」，输出速度与角速度。
- 反馈层（本文件）：PID，把「想要的速度」变成「真正下发的速度」，并且要
  处理两个现实问题 —— 执行器有加速度上限（`A_MAX`），传感器有噪声。

**为什么还需要 PID，纯跟踪不是已经给出速度了吗？**

纯跟踪是运动学解，它假设轮子立刻到达指令速度。我们的底盘有一阶惯性
（`MOTOR_TAU = 0.08 s`）和加速度限幅（`A_MAX = 1.5 m/s²`），所以「下发的
v」和「实际达到的 v」之间有延迟。小心处理这个延迟的地方在于：

1. **积分饱和**：从静止起步，误差 0.6 m/s，如果积分项一路累加，等速度追上
   时积分已经很大，冲过头再拉回来 —— 这就是阶跃响应的超调。本文件的
   `PID` 用「条件积分」：输出已经顶到限幅、误差还朝同方向推，就不再加积分。
2. **微分放大噪声**：`d(error)/dt` 会把测量噪声放大 1/dt 倍。我们的 LiDAR
   有 1 cm 级噪声，直接微分会得到几十 m/s² 的假加速度。本文件用一阶低通
   滤波微分（时间常数 `d_tau`）。
3. **误差要 wrap**：航向环的误差必须落在 (-π, π]，否则 179° 与 -179° 会被
   算成 358° 的误差，控制器直接把车打转。

**接口约定**

`PID.update(error, dt)` 每调用一次推进一个控制周期，返回控制量。它自己保存
积分与上一次误差，所以必须对同一个 `PID` 实例连续调用；换任务时调用
`reset()`。这是有状态对象的常见坑：两个任务共用一个 PID，积分会串味。

**实测（verify_stage3.py）**

- 航向环 0 → 180°（角速度上限 0.60 rad/s，恒定偏航 bias 0.04 rad/s）：
  抗饱和版 5.9 s 收敛到 0.00°；关掉抗饱和（`anti_windup=False`）跑 12 s 后
  仍差 85.8°，车在原地来回转 —— 积分项在饱和期间涨到 100 倍于所需。
- 速度环 0 → 0.6 m/s：上升时间 0.68 s，2% 稳定时间 1.72 s，稳态误差
  4.1e-4 m/s。
- 带 1 cm 噪声的测量：微分项标准差 0.163（`d_tau = 0.05`），不滤波则 0.712，
  差 4.4 倍；而 1 cm 噪声在 50 Hz 下直接差分会得到 0.5 的假导数（相当于
  25 m/s² 的假加速度，物理上不可能）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from stage0_env.kinematics import wrap_angle


@dataclass
class PID:
    """位置式 PID，带抗积分饱和与一阶低通微分。

    Args:
        kp: 比例增益。
        ki: 积分增益（单位：控制量 / (误差·秒)）。0 表示不要积分。
        kd: 微分增益（单位：控制量 / (误差/秒)）。0 表示不要微分。
        d_tau: 微分低通时间常数（秒）。0 表示不滤波，直接对误差差分。
        i_limit: 积分项的绝对值上限。默认无穷（此时靠条件积分防饱和）。
        out_limit: 输出绝对值上限。
        eps: 判零阈值，避免除零。

    Attributes:
        saturated: 上一次 `update` 的输出是否被限幅。用来观察「控制器是否
            一直在顶上限」，这在调参时比看曲线更快。
        integral: 当前积分项的贡献值（不是原始积分状态），方便记录。

    Example:
        >>> pid = PID(kp=2.0, ki=6.0, d_tau=0.03, out_limit=1.0)
        >>> pid.update(0.6 - 0.0, 0.02)          # 第一个周期
        1.0
        >>> pid.reset()
        >>> pid.integral
        0.0
    """

    kp: float
    ki: float = 0.0
    kd: float = 0.0
    d_tau: float = 0.05
    i_limit: float = math.inf
    out_limit: float = math.inf
    anti_windup: bool = True
    eps: float = 1e-9

    _i_state: float = field(default=0.0, init=False, repr=False)
    _prev_err: float | None = field(default=None, init=False, repr=False)
    _d_filt: float = field(default=0.0, init=False, repr=False)
    saturated: bool = field(default=False, init=False)

    # ---- 状态管理 ------------------------------------------------------
    def reset(self) -> None:
        """清空积分、微分历史与饱和标记。换任务 / 换对象时必须调用。"""
        self._i_state = 0.0
        self._prev_err = None
        self._d_filt = 0.0
        self.saturated = False

    @property
    def integral(self) -> float:
        """积分项当前贡献的控制量（= ki * 内部积分状态）。"""
        return self.ki * self._i_state

    # ---- 主循环 --------------------------------------------------------
    def update(self, error: float, dt: float) -> float:
        """推进一个控制周期，返回限幅后的控制量。

        Args:
            error: 当前误差（设定值 - 测量值）。航向环请先 wrap 到 (-π, π]。
            dt: 距上次调用的时间（秒）。必须 > 0。

        Returns:
            控制量，范围 [-out_limit, out_limit]。
        """
        if dt <= 0.0:
            raise ValueError(f"dt 必须为正，收到 {dt!r}")
        err = float(error)

        # 比例项
        p_term = self.kp * err

        # 微分项：先差分，再过一阶低通。d_tau = 0 时退化为纯差分。
        if self._prev_err is None:
            d_raw = 0.0
        else:
            d_raw = (err - self._prev_err) / dt
        if self.d_tau > 0.0:
            alpha = dt / (self.d_tau + dt)
            self._d_filt += alpha * (d_raw - self._d_filt)
        else:
            self._d_filt = d_raw
        d_term = self.kd * self._d_filt

        # 积分项（先试算，再决定收不收）
        i_try = self._i_state + err * dt
        i_try = float(np.clip(i_try, -self.i_limit, self.i_limit))
        i_term = self.ki * i_try

        out_raw = p_term + i_term + d_term
        out = float(np.clip(out_raw, -self.out_limit, self.out_limit))
        self.saturated = out != out_raw

        # 条件积分：输出已饱和、且误差还在把输出往同一侧推 → 撤销这次积分。
        # 反过来（误差已经在往回拉）保留积分，控制器才能及时退出饱和。
        # `anti_windup=False` 保留朴素写法，专门用来做对照实验。
        pushing_further = (out_raw - out) * err > 0.0
        if not (self.anti_windup and self.saturated and pushing_further):
            self._i_state = i_try

        self._prev_err = err
        return out


def simulate_first_order(
    controller: PID,
    target: float,
    *,
    tau: float = 0.08,
    dt: float = 0.02,
    n_steps: int = 150,
    v_max: float = 0.60,
    a_max: float = 1.5,
) -> dict[str, np.ndarray]:
    """把 PID 接到一个带加速度限幅的一阶速度对象上，跑一段阶跃响应。

    对象模型与 `stage0_env.kinematics.limit_twist` 同构：

        dv/dt = (u - v) / tau,   |dv/dt| <= a_max,   v in [0, v_max]

    用显式欧拉积分（dt = 0.02 s，tau/dt = 4，足够稳）。

    注意这个对象**做不出超调**：u 被限在 v_max，v 只能渐近逼近 u，所以
    「超调」在这里恒为 0。想看抗积分饱和的效果请用
    `simulate_position_step`（对象是积分器，冲过头才是常态）。

    Args:
        controller: PID 实例（函数内部会 reset）。
        target: 目标速度。
        tau: 一阶惯性时间常数。
        dt: 控制 / 积分步长。
        n_steps: 步数。
        v_max: 速度上限。
        a_max: 加速度上限。

    Returns:
        dict，键：`t`、`v`（实际速度）、`u`（PID 输出）、`target`（参考）。
    """
    controller.reset()
    v = 0.0
    t = np.zeros(n_steps + 1)
    vs = np.zeros(n_steps + 1)
    us = np.zeros(n_steps + 1)
    vs[0] = v
    for k in range(n_steps):
        u = controller.update(target - v, dt)
        dv = (u - v) / tau
        dv = float(np.clip(dv, -a_max, a_max))
        v = float(np.clip(v + dv * dt, 0.0, v_max))
        t[k + 1] = (k + 1) * dt
        vs[k + 1] = v
        us[k + 1] = u
    return {"t": t, "v": vs, "u": us, "target": np.full(n_steps + 1, target)}


def simulate_position_step(
    controller: PID,
    target: float = 1.0,
    *,
    tau: float = 0.05,
    dt: float = 0.02,
    n_steps: int = 300,
) -> dict[str, np.ndarray]:
    """位置环阶跃响应：对象是「速度指令 → 速度」的一阶环节，位置是速度的积分。

        dv/dt = (u - v) / tau
        dp/dt = v

    这是验证抗积分饱和的标准场景：位置还没到，积分项一路累加，等位置追上
    时输出已经顶在限幅上，车冲过头再拉回来。`anti_windup=False` 的对照组
    会明显冲过头。

    Args:
        controller: PID 实例（函数内部会 reset）。`out_limit` 决定速度上限。
        target: 目标位置（米）。
        tau: 速度环时间常数（秒）。
        dt: 步长（秒）。
        n_steps: 步数。

    Returns:
        dict，键：`t`、`p`（位置）、`v`（速度）、`u`（PID 输出）、`target`。
    """
    controller.reset()
    p, v = 0.0, 0.0
    t = np.zeros(n_steps + 1)
    ps = np.zeros(n_steps + 1)
    vs = np.zeros(n_steps + 1)
    us = np.zeros(n_steps + 1)
    for k in range(n_steps):
        u = controller.update(target - p, dt)
        v += (u - v) / tau * dt
        p += v * dt
        t[k + 1] = (k + 1) * dt
        ps[k + 1] = p
        vs[k + 1] = v
        us[k + 1] = u
    return {"t": t, "p": ps, "v": vs, "u": us, "target": np.full(n_steps + 1, target)}


def simulate_heading_loop(
    controller: PID,
    target: float = math.pi,
    *,
    bias: float = 0.04,
    w_lim: float = 0.60,
    dt: float = 0.02,
    n_steps: int = 500,
) -> dict[str, np.ndarray]:
    """航向环阶跃：让车原地从 0 转到 `target`（默认 π），带恒定偏航扰动。

    对象模型：

        dtheta/dt = clip(u, -w_lim, w_lim) + bias

    `bias` 模拟左右轮半径不一致造成的恒定偏航（真实底盘上很常见：左右轮
    直径差 1 mm 就能产生 0.03 rad/s 量级的偏航）。有 bias 时纯 P 控制必然
    留下稳态误差，这是积分项的用武之地；而 180° 的大转向会让角速度指令长
    时间顶在上限，于是又暴露了积分饱和 —— 一个场景讲清两件事。

    Args:
        controller: PID 实例（内部会 reset）。`out_limit` 应 >= w_lim。
        target: 目标航向（弧度）。
        bias: 恒定偏航角速度（rad/s）。
        w_lim: 角速度上限（rad/s），模拟电机与摩擦的物理极限。
        dt: 步长（秒）。
        n_steps: 步数。

    Returns:
        dict，键：`t`、`theta`、`omega`、`u`（PID 原始输出）、`err`（wrap 后
        的误差）、`target`。
    """
    controller.reset()
    th = 0.0
    t = np.zeros(n_steps + 1)
    ths = np.zeros(n_steps + 1)
    oms = np.zeros(n_steps + 1)
    us = np.zeros(n_steps + 1)
    errs = np.zeros(n_steps + 1)
    errs[0] = wrap_angle(target - th)
    for k in range(n_steps):
        err = wrap_angle(target - th)
        u = controller.update(err, dt)
        om = float(np.clip(u, -w_lim, w_lim)) + bias
        th = wrap_angle(th + om * dt)
        t[k + 1] = (k + 1) * dt
        ths[k + 1] = th
        oms[k + 1] = om
        us[k + 1] = u
        errs[k + 1] = wrap_angle(target - th)
    return {
        "t": t,
        "theta": ths,
        "omega": oms,
        "u": us,
        "err": errs,
        "target": np.full(n_steps + 1, target),
    }


def heading_metrics(
    err: np.ndarray,
    t: np.ndarray,
    *,
    tol_deg: float = 2.0,
) -> dict[str, float]:
    """从航向误差序列量出「首次进入 2° 带」与「最后离开 2° 带」的时刻。

    Args:
        err: (N,) wrap 后的航向误差（弧度）。
        t: (N,) 时间。
        tol_deg: 稳态带宽度（度）。

    Returns:
        dict，键：`first_enter`（秒）、`settle_time`（秒）、`final_err_deg`、
        `max_err_deg`。
    """
    e = np.abs(np.asarray(err, dtype=float))
    tol = math.radians(tol_deg)
    inside = e <= tol
    enter = float(t[int(np.argmax(inside))]) if inside.any() else float("nan")
    outside = np.nonzero(~inside)[0]
    settled = float(t[outside[-1] + 1]) if outside.size and outside[-1] + 1 < t.size else 0.0
    return {
        "first_enter": enter,
        "settle_time": settled,
        "final_err_deg": float(np.degrees(e[-1])),
        "max_err_deg": float(np.degrees(e.max())),
    }


def step_metrics(t: np.ndarray, y: np.ndarray, target: float, *, tol: float = 0.02) -> dict[str, float]:
    """从阶跃响应里量出超调、上升时间与稳态误差时间。

    Args:
        t: 时间序列。
        y: 响应序列。
        target: 目标值（非零）。
        tol: 稳态带宽度（相对目标值的比例）。

    Returns:
        dict，键：`overshoot`（相对目标的最大超调，%）、`rise_time`
        （10%→90% 用时，秒）、`settle_time`（最后一次离开 ±tol 带之后的时间，
        秒）、`ss_error`（末 10% 时间里的平均误差）。
    """
    y = np.asarray(y, dtype=float)
    t = np.asarray(t, dtype=float)
    peak = float(np.max(y))
    overshoot = max(0.0, peak - target) / abs(target) * 100.0

    # 上升时间：第一次到 10% 与第一次到 90% 的时间差
    def _first_cross(frac: float) -> float:
        idx = np.nonzero(y >= frac * target)[0]
        return float(t[idx[0]]) if idx.size else float("nan")

    t10, t90 = _first_cross(0.1), _first_cross(0.9)
    rise = t90 - t10 if np.isfinite(t10) and np.isfinite(t90) else float("nan")

    # 稳态时间：从后往前找第一个偏离 ±tol 的采样，它后面那个时刻即进入稳态
    band = np.abs(y - target) <= tol * abs(target)
    bad = np.nonzero(~band)[0]
    settle = float(t[bad[-1] + 1]) if bad.size and bad[-1] + 1 < t.size else 0.0

    tail = slice(max(0, int(0.9 * y.size)), y.size)
    ss_err = float(np.mean(np.abs(y[tail] - target)))
    return {
        "overshoot": overshoot,
        "rise_time": rise,
        "settle_time": settle,
        "ss_error": ss_err,
    }
