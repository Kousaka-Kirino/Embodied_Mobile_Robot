"""
============================================================================
阶段 0 · 作业 3：从一段阶跃响应里拟合电机时间常数 tau
============================================================================

目标
----
`config.MOTOR_TAU = 0.08 s` 是 `limit_twist` 里唯一没法「推」出来的参数，
它只能从实测数据里拟合。这道题给你两段**模拟的**阶跃响应（都带 1% 噪声）：

    A. 纯一阶惯性：      v(t) = v_cmd * (1 - exp(-t/tau))
    B. 一阶惯性 + 加速度限幅：用 `limit_twist` 推出来的真实曲线

你要用对数线性回归把 tau 拟合出来，然后回答：**为什么用 B 的数据拟合，
会得到一个偏大好几倍的 tau？** 这个偏差就是「用稳态数据标定动态参数」
的典型翻车现场，也是第 3 阶段调 PID 时最先撞上的墙。

原理
----
    一阶惯性::

        v(t) = v_cmd * (1 - exp(-t/tau))
        1 - v/v_cmd = exp(-t/tau)
        ln(1 - v/v_cmd) = -t/tau

    所以把 ln(1 - v/v_cmd) 对 t 做最小二乘，斜率 k = -1/tau，
    即 tau = -1/k。这就是「对数线性回归」这个名字的来历：
    因变量取了对数，模型就变成了直线。

    两个必须注意的边界：
        1. t 很大时 1 - v/v_cmd -> 0，log 会炸（噪声能把符号翻过来），
           所以只能取上升段的前 0.2 s；
        2. 有加速度限幅时曲线在起点是**直线**（斜率 = A_MAX），
           不是指数，回归出来的 tau 其实在拟合那条直线的等效时间常数。

运行
----
    python stage0_env/homework/hw3_motor_tau_fit.py

产出
----
    终端：两段响应的 tau 拟合值、相对误差、t95 上升时间、拟合残差
============================================================================
"""
from __future__ import annotations

import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]   # homework 是两级
sys.path.insert(0, str(ROOT))

import numpy as np

from stage0_env.config import A_MAX, MOTOR_TAU, SEED_MASTER, V_MAX
from stage0_env.kinematics import limit_twist

OUT_DIR = pathlib.Path(__file__).resolve().parent / "outputs"
#: 真值：来自 config，任何脚本都不许再写一遍 0.08。
TAU_TRUE = MOTOR_TAU
#: 阶跃的目标速度（m/s）。
V_CMD = V_MAX
#: 采样周期（秒）。200 Hz，比 50 Hz 的物理步长还细，方便看曲线形状。
DT = 0.005
#: 记录时长（秒）。0.8 s = 10 个 tau，足够到 99.99%。
T_END = 0.8
#: 噪声幅度（相对 v_cmd）：1%。
NOISE = 0.01
#: 回归窗口（秒）：只用 0 到 0.2 s 的上升段。
T_FIT_MAX = 0.20
#: 判定 tau 拟合成功的绝对误差（秒）。
TAU_TOL = 0.005


def ideal_step(t: np.ndarray, tau: float, v_cmd: float) -> np.ndarray:
    """纯一阶惯性的解析响应 `v_cmd * (1 - exp(-t/tau))`。

    参数
    ----
    t: 时间轴（秒），从 0 开始。
    tau: 时间常数（秒），必须 > 0。
    v_cmd: 阶跃目标速度（m/s）。

    返回
    ----
    与 t 同形状的速度数组；`t = 0` 时返回 0.0。
    """
    raise NotImplementedError("请先实现 ideal_step()")


def fit_tau(t: np.ndarray, v: np.ndarray, v_cmd: float) -> float:
    """对数线性回归拟合 tau：`ln(1 - v/v_cmd)` 对 t 的斜率为 `-1/tau`。

    参数
    ----
    t, v: 等长的 1 维数组，已经裁到上升段（调用方负责裁窗口）。
    v_cmd: 阶跃目标速度。

    返回
    ----
    拟合出的 tau（秒）。有效点少于 2 个时返回 `float('nan')`。
    """
    raise NotImplementedError("请先实现 fit_tau()")


def limited_response(t: np.ndarray, tau: float, v_cmd: float) -> np.ndarray:
    """给定数据：用 `limit_twist` 推「一阶惯性 + 加速度限幅」的真实曲线。

    要求 t 是**从 0 开始的等间隔网格**（dt = t[1] - t[0]），
    返回与 t 同形状的速度数组。这个函数已经写好，不用你改。
    """
    arr = np.asarray(t, dtype=np.float64)
    dt = float(arr[1] - arr[0])
    out = np.empty_like(arr)
    v = 0.0
    for i in range(arr.size):
        out[i] = v
        v, _ = limit_twist(v, 0.0, v_cmd, 0.0, dt, tau=tau)
    return out


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 78)
    print(" 作业 3：从阶跃响应拟合电机时间常数 tau")
    print("=" * 78)
    print(f" 真值 tau = {TAU_TRUE:.3f} s、v_cmd = {V_CMD:.2f} m/s、"
          f"采样 {1.0 / DT:.0f} Hz、噪声 {NOISE * 100:.0f}%")

    n = int(round(T_END / DT)) + 1
    t = np.arange(n, dtype=np.float64) * DT
    rng = np.random.default_rng(SEED_MASTER)
    noise = rng.standard_normal(n) * (NOISE * V_CMD)

    try:
        v_ideal = ideal_step(t, TAU_TRUE, V_CMD) + noise
        v_ideal = np.clip(v_ideal, 0.0, None)
        v_limited = limited_response(t, TAU_TRUE, V_CMD) + noise
        v_limited = np.clip(v_limited, 0.0, None)

        window = (t > 0.0) & (t <= T_FIT_MAX)
        tau_ideal = fit_tau(t[window], v_ideal[window], V_CMD)
        tau_limited = fit_tau(t[window], v_limited[window], V_CMD)
    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        return 1

    err_ideal = (tau_ideal - TAU_TRUE) / TAU_TRUE
    err_limited = (tau_limited - TAU_TRUE) / TAU_TRUE

    print()
    print(f" {'t (s)':>6} {'A 纯一阶':>10} {'B 惯性+限幅':>12} {'B/A':>7}")
    for ti in (0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64):
        idx = int(round(ti / DT))
        a = float(ideal_step(np.array([ti]), TAU_TRUE, V_CMD)[0])
        b = float(limited_response(t[: idx + 1], TAU_TRUE, V_CMD)[idx])
        print(f" {ti:6.2f} {a:10.4f} {b:12.4f} {b / a:7.2f}")

    print()
    print(" 拟合结果（回归窗口 0 < t <= "
          f"{T_FIT_MAX:.2f} s，共 {int(window.sum())} 个点）")
    print(f"   A 纯一阶：      tau = {tau_ideal:.4f} s，相对真值 {err_ideal * 100:+.2f}%")
    print(f"   B 惯性 + 限幅： tau = {tau_limited:.4f} s，相对真值 {err_limited * 100:+.2f}%")
    print(f"   比值 B/A = {tau_limited / tau_ideal:.2f} 倍")

    # 用拟合值反推曲线，算窗口内的残差，确认不是「蒙对了一个数」。
    pred_ideal = V_CMD * (1.0 - np.exp(-t[window] / tau_ideal))
    rmse_ideal = float(np.sqrt(np.mean((pred_ideal - v_ideal[window]) ** 2)))
    pred_limited = V_CMD * (1.0 - np.exp(-t[window] / tau_limited))
    rmse_limited = float(np.sqrt(np.mean((pred_limited - v_limited[window]) ** 2)))
    print(f"   窗口内 RMSE：A {rmse_ideal * 1000:.2f} mm/s、B {rmse_limited * 1000:.2f} mm/s")

    # t95：到 95% 目标速度所需时间。这是控制器调参时真正关心的数。
    def t95(v: np.ndarray) -> float:
        idx = np.flatnonzero(v >= 0.95 * V_CMD)
        return float(t[idx[0]]) if idx.size else float("nan")

    print()
    print(f" t95（到 {0.95 * V_CMD:.2f} m/s 的时间）")
    print(f"   A 纯一阶：      {t95(v_ideal):.3f} s（理论 3*tau = {3 * TAU_TRUE:.3f} s）")
    print(f"   B 惯性 + 限幅： {t95(v_limited):.3f} s（慢 {t95(v_limited) / t95(v_ideal):.2f} 倍）")
    print(f"   起点斜率：A 理论 {V_CMD / TAU_TRUE:.2f} m/s^2，B 被 A_MAX = {A_MAX:.2f} m/s^2 截断")

    ok = (
        abs(tau_ideal - TAU_TRUE) < TAU_TOL
        and tau_limited > 2.0 * tau_ideal
        and rmse_ideal < 0.02 * V_CMD
    )
    print()
    print(" SELF CHECK（答案写在这里，别只写「是」）")
    print(f"  1. A 的 tau 拟合到 {tau_ideal:.4f} s（真值 {TAU_TRUE:.3f}），"
          f"误差 {err_ideal * 100:+.2f}% —— 1% 噪声对上升段影响有多大？")
    print(f"  2. B 的 tau 被高估 {err_limited * 100:+.0f}%，因为前 "
          f"{V_CMD / A_MAX:.2f} s 是斜率 {A_MAX:.1f} 的直线，不是指数")
    print(f"  3. 若拿 B 的 tau 去算 PID 的积分时间，控制器会慢 {tau_limited / tau_ideal:.1f} 倍")
    print()
    print(f" [{'PASS' if ok else 'FAIL'}] 判据：|tau_A - {TAU_TRUE:.3f}| < {TAU_TOL:.3f} s、"
          f"tau_B > 2*tau_A、A 的 RMSE < {0.02 * V_CMD * 1000:.0f} mm/s")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
