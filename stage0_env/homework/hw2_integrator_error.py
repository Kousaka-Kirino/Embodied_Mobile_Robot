"""
============================================================================
阶段 0 · 作业 2：欧拉 / RK4 / 解析解，在圆弧上扫 dt 拟合收敛阶
============================================================================

目标
----
「RK4 比欧拉准」是句废话。可判定的问题是：**误差随 dt 怎么缩？**
一阶方法把 dt 减半，误差减半；四阶方法把 dt 减半，误差降到 1/16。
这道题让你亲手跑出这两个斜率，并看到 RK4 在小 dt 上撞到浮点地板。

原理
----
    显式欧拉（先位移、后用旧朝向更新角度）::

        x' = x + v*cos(theta)*dt
        y' = y + v*sin(theta)*dt
        theta' = theta + omega*dt

    经典 RK4（状态 [x, y, theta]，v/omega 在区间内恒定）::

        k1 = f(s)
        k2 = f(s + dt/2 * k1)
        k3 = f(s + dt/2 * k2)
        k4 = f(s + dt   * k3)
        s' = s + dt/6 * (k1 + 2*k2 + 2*k3 + k4)

    圆弧的解析解（半径 r = v/omega，扫过 dtheta = omega*T）::

        x = r*(sin(theta0 + dtheta) - sin(theta0))
        y = -r*(cos(theta0 + dtheta) - cos(theta0))

    收敛阶的定义：误差 e(dt) ~ C*dt^p，于是 log e 对 log dt 的斜率就是 p。

运行
----
    python stage0_env/homework/hw2_integrator_error.py

产出
----
    终端：5 个 dt 下的终点误差表、欧拉/RK4 的 log-log 斜率、误差减半比
============================================================================
"""
from __future__ import annotations

import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]   # homework 是两级
sys.path.insert(0, str(ROOT))

import numpy as np

from stage0_env.config import SIM_DT
from stage0_env.kinematics import (
    STATE_DIM,
    STH,
    SV,
    SW,
    SX,
    SY,
    exact_step,
    wrap_angle,
)

OUT_DIR = pathlib.Path(__file__).resolve().parent / "outputs"
#: 测试圆弧：半径 0.5 m，与最小转弯半径同一个量级。
V_TEST = 0.40
W_TEST = 0.80
#: 积分时长（秒）。1 秒 = 0.8 rad，不到半圈，避免 wrap 干扰终点比较。
T_END = 1.0
#: 扫描的步长。最大的 0.1 s 正好是 CONTROL_DT，最小的是 SIM_DT 的 1/4。
DTS = (0.1, 0.05, 0.02, 0.01, 0.005)
#: 浮点地板：误差低于它的点不参与 RK4 的斜率拟合（那是舍入，不是截断）。
FLOOR = 1e-13


def euler_step(state: np.ndarray, v: float, omega: float, dt: float) -> np.ndarray:
    """显式欧拉一步：先用**旧**朝向算位移，再更新朝向。

    参数
    ----
    state: `[x, y, theta, v, omega]`，长度 5。
    v, omega: 区间内恒定的线速度/角速度。
    dt: 步长（秒），必须 > 0。

    返回
    ----
    新的 `(5,)` 状态；theta 已经 wrap 到 `(-pi, pi]`。
    """
    raise NotImplementedError("请先实现 euler_step()")


def rk4_step(state: np.ndarray, v: float, omega: float, dt: float) -> np.ndarray:
    """经典四阶 Runge-Kutta 一步，导数 `f = [v*cos(th), v*sin(th), omega]`。

    提示：v、omega 在区间内是常数，所以 k1..k4 只有 theta 分量不同；
    别把 v/omega 也当成状态去积分，否则你会得到 5 维的 RK4 和一份对不上的误差。

    返回
    ----
    新的 `(5,)` 状态；theta 已经 wrap 到 `(-pi, pi]`。
    """
    raise NotImplementedError("请先实现 rk4_step()")


def loglog_slope(dt: np.ndarray, err: np.ndarray) -> float:
    """对 `log(err) = p*log(dt) + b` 做最小二乘，返回收敛阶 p。

    边界行为：点数少于 2 时返回 `float('nan')`；err 里有 0 时先夹到 1e-300，
    否则 log(0) 会给你 -inf，polyfit 直接把整条拟合带废。
    """
    raise NotImplementedError("请先实现 loglog_slope()")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 78)
    print(" 作业 2：欧拉 / RK4 / 解析解 —— 扫 dt 拟合收敛阶")
    print("=" * 78)

    r = V_TEST / W_TEST
    s0 = np.array([0.0, 0.0, 0.0, V_TEST, W_TEST], dtype=np.float64)
    dth = W_TEST * T_END
    x_exact = r * (math.sin(dth) - math.sin(0.0))
    y_exact = -r * (math.cos(dth) - math.cos(0.0))
    print(f" 圆弧：v = {V_TEST:.2f} m/s、omega = {W_TEST:.2f} rad/s、半径 {r:.3f} m、"
          f"积分 {T_END:.1f} s")
    print(f" 解析终点：({x_exact:.9f}, {y_exact:.9f})，扫过 {dth:.3f} rad = {math.degrees(dth):.1f} 度")

    dts = np.asarray(DTS, dtype=np.float64)
    err_eul = np.zeros_like(dts)
    err_rk4 = np.zeros_like(dts)
    radial_eul = np.zeros_like(dts)

    try:
        for i, dt in enumerate(dts):
            n = int(round(T_END / dt))
            s_eul = s0.copy()
            s_rk4 = s0.copy()
            for _ in range(n):
                s_eul = euler_step(s_eul, V_TEST, W_TEST, dt)
                s_rk4 = rk4_step(s_rk4, V_TEST, W_TEST, dt)
            err_eul[i] = float(np.hypot(s_eul[SX] - x_exact, s_eul[SY] - y_exact))
            err_rk4[i] = float(np.hypot(s_rk4[SX] - x_exact, s_rk4[SY] - y_exact))
            # 圆心在 (0, r)：半径变长说明欧拉把车「甩」到圆外。
            radial_eul[i] = float(np.hypot(s_eul[SX] - 0.0, s_eul[SY] - r) - r)
    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        return 1

    # 解析解也走一遍逐段 exact_step，确认「公式」和「代码」是同一个数。
    s_ex = s0.copy()
    n_sim = int(round(T_END / SIM_DT))
    for _ in range(n_sim):
        s_ex = exact_step(s_ex, V_TEST, W_TEST, SIM_DT)
    d_formula = float(np.hypot(s_ex[SX] - x_exact, s_ex[SY] - y_exact))
    print(f" 解析公式 vs exact_step 逐步累加（{n_sim} 步 × {SIM_DT}s）：差 {d_formula:.1e} m")

    print()
    print(f" {'dt (s)':>8} {'步数':>5} {'欧拉误差 (m)':>14} {'欧拉/dt':>10}"
          f" {'RK4 误差 (m)':>14} {'RK4/dt^4':>11}")
    for i, dt in enumerate(dts):
        n = int(round(T_END / dt))
        print(f" {dt:8.3f} {n:5d} {err_eul[i]:14.3e} {err_eul[i] / dt:10.3e}"
              f" {err_rk4[i]:14.3e} {err_rk4[i] / dt ** 4:11.3e}")

    p_eul = loglog_slope(dts, err_eul)
    mask = err_rk4 > FLOOR
    p_rk4 = loglog_slope(dts[mask], err_rk4[mask])
    print()
    print(f" 欧拉：log-log 斜率 {p_eul:.3f}（理论 1.000），5 个点全部参与拟合")
    print(f" RK4 ：log-log 斜率 {p_rk4:.3f}（理论 4.000），"
          f"只用误差 > {FLOOR:.0e} 的 {int(mask.sum())} 个点（其余撞到浮点地板）")
    print(f" RK4 未过滤的 5 点斜率 {loglog_slope(dts, err_rk4):.3f} —— 被地板拖低是正常现象")

    print()
    print(" 相邻步长的误差比（dt 缩小 k 倍，误差应缩到 k^p 倍）")
    for i in range(1, len(dts)):
        k = dts[i - 1] / dts[i]
        ratio_e = err_eul[i - 1] / max(err_eul[i], 1e-300)
        ratio_r = err_rk4[i - 1] / max(err_rk4[i], 1e-300)
        print(f"   dt {dts[i - 1]:.3f} -> {dts[i]:.3f}（k = {k:.1f}）："
              f"欧拉 {ratio_e:6.2f}（理论 {k:.1f}）、RK4 {ratio_r:6.2f}（理论 {k ** 4:.1f}）")

    print()
    print(" 欧拉的径向误差（正数 = 被甩到圆外）")
    for i, dt in enumerate(dts):
        print(f"   dt {dt:5.3f} s：半径 {r + radial_eul[i]:.6f} m，径向误差 {radial_eul[i]:+.3e} m")

    ok = (
        abs(p_eul - 1.0) < 0.10
        and abs(p_rk4 - 4.0) < 0.30
        and d_formula < 1e-12
        and err_rk4[-1] < err_eul[-1]
    )
    print()
    print(" SELF CHECK（答案写在这里，别只写「是」）")
    print(f"  1. 欧拉是一阶吗？拟合斜率 {p_eul:.3f}，dt 从 0.1 到 0.005 误差降 "
          f"{err_eul[0] / err_eul[-1]:.0f} 倍（理论 20 倍）")
    print(f"  2. RK4 是四阶吗？拟合斜率 {p_rk4:.3f}，误差从 {err_rk4[0]:.1e} 降到 {err_rk4[-1]:.1e}")
    print(f"  3. 为什么最小 dt 上 RK4 不再变好？误差 {err_rk4[-1]:.1e} 已接近 1e-16 级舍入")
    print()
    print(f" [{'PASS' if ok else 'FAIL'}] 判据：|斜率-1| < 0.10、|斜率-4| < 0.30、"
          f"解析公式与代码差 < 1e-12、RK4 优于欧拉")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
