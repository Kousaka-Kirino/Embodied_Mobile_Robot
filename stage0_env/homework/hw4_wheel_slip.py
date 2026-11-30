"""
============================================================================
阶段 0 · 作业 4：给差速底盘加打滑，算「指令 v/omega」与「真实 v/omega」的偏差
============================================================================

目标
----
仿真里轮子说 0.5 m/s 就是 0.5 m/s；真机上地毯、瓷砖、轮子磨损都会让它打折。
这道题给左右轮各加一个打滑系数 `s in [0.8, 1.0]`，推导并数值验证：

    指令 (v, omega) 与真实 (v, omega) 的偏差是多少？它为什么会把纯跟踪带偏？

结论会让你有点意外：**左右轮打滑不一样时，直线指令会变成圆弧**，
而且这个偏差在 20 秒后能到几米 —— 纯跟踪本身看不见它。

原理
----
    差速底盘反解（指令 -> 轮速）::

        v_l = v - omega*b/2
        v_r = v + omega*b/2

    打滑（轮子实际线速度 = 系数 × 指令轮速）::

        v_l' = s_l * v_l
        v_r' = s_r * v_r

    正解（轮速 -> 真实车体速度）::

        v'     = (v_r' + v_l') / 2
        omega' = (v_r' - v_l') / b

    把反解代进去，得到这道题要你记住的两条式子::

        v'     = v * (s_l + s_r)/2 + omega * b/4 * (s_r - s_l)
        omega' = omega * (s_l + s_r)/2 + v / b * (s_r - s_l)

    第二项就是「耦合」：线速度会漏进角速度，角速度也会漏进线速度。
    s_l == s_r 时退化成纯缩放（v 与 omega 同乘 s），**曲率半径一点不变**；
    只要左右不等，一条指令为直线的轨迹就会自己弯掉。

运行
----
    python stage0_env/homework/hw4_wheel_slip.py

产出
----
    终端：7 组打滑系数的 v/omega 偏差表、20 秒直线指令的跑偏量
============================================================================
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]   # homework 是两级
sys.path.insert(0, str(ROOT))

import numpy as np

from stage0_env.config import SEED_MASTER, SIM_DT, WHEEL_BASE
from stage0_env.kinematics import (
    STATE_DIM,
    STH,
    SX,
    SY,
    exact_step,
    twist_to_wheels,
    wheels_to_twist,
)

OUT_DIR = pathlib.Path(__file__).resolve().parent / "outputs"
#: 偏差表用的指令 twist。
V_TEST = 0.50
W_TEST = 0.60
#: 7 组打滑系数：前 5 组左右相同，后 2 组只有一侧打滑。
S_CASES = (
    (1.00, 1.00),
    (0.95, 0.95),
    (0.90, 0.90),
    (0.85, 0.85),
    (0.80, 0.80),
    (0.80, 1.00),
    (1.00, 0.80),
)
#: 纯跟踪跑偏实验：指令直行 20 秒，速度 0.4 m/s。
DRIFT_V = 0.40
DRIFT_T = 20.0
#: 判据阈值。
TOL = 1e-12


def apply_slip(
    v: float,
    omega: float,
    s_left: float,
    s_right: float,
) -> tuple[float, float]:
    """把指令 twist 经过「轮速 -> 打滑 -> 车体速度」两步，返回真实 twist。

    实现顺序必须和真机一致：先反解成左右轮速，再乘打滑系数，最后正解。
    直接给 v 乘一个系数是错的 —— 那样会漏掉 v 与 omega 的耦合项。

    返回
    ----
    `(v_real, omega_real)`，单位米/秒与弧度/秒。
    """
    raise NotImplementedError("请先实现 apply_slip()")


def simulate_slip(
    state: np.ndarray,
    v: float,
    omega: float,
    s_left: float,
    s_right: float,
    n_steps: int,
    dt: float,
) -> np.ndarray:
    """在恒定指令 twist 下推 `n_steps` 步，每步都先打滑再积分。

    返回
    ----
    `(n_steps + 1, 5)` 轨迹，第 0 行是初始状态。
    """
    raise NotImplementedError("请先实现 simulate_slip()")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 78)
    print(" 作业 4：轮子打滑如何改变真实 v/omega")
    print("=" * 78)
    print(f" 指令 twist：v = {V_TEST:.2f} m/s、omega = {W_TEST:.2f} rad/s、"
          f"轮距 b = {WHEEL_BASE:.2f} m")

    v_l, v_r = twist_to_wheels(V_TEST, W_TEST)
    print(f" 反解轮速：左 {v_l:.4f} m/s、右 {v_r:.4f} m/s")

    # 两个待实现的函数都先探一次：任一未实现就统一从这里退出，
    # 所以 main() 里只需要一个 except NotImplementedError 分支。
    try:
        apply_slip(V_TEST, W_TEST, 1.0, 1.0)
        simulate_slip(np.zeros(STATE_DIM), 0.0, 0.0, 1.0, 1.0, 1, SIM_DT)
    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        return 1

    # 1) 数值实现 vs 解析式：2000 组随机参数，确认推导没写错。
    rng = np.random.default_rng(SEED_MASTER)
    n = 2000
    vv = rng.uniform(0.0, 0.6, n)
    ww = rng.uniform(-1.2, 1.2, n)
    sl = rng.uniform(0.8, 1.0, n)
    sr = rng.uniform(0.8, 1.0, n)
    worst = 0.0
    for i in range(n):
        a, b = apply_slip(float(vv[i]), float(ww[i]), float(sl[i]), float(sr[i]))
        mean = 0.5 * (sl[i] + sr[i])
        a_ref = vv[i] * mean + ww[i] * WHEEL_BASE / 4.0 * (sr[i] - sl[i])
        b_ref = ww[i] * mean + vv[i] / WHEEL_BASE * (sr[i] - sl[i])
        worst = max(worst, abs(a - a_ref), abs(b - b_ref))

    print()
    print(f" 1) 数值实现 vs 解析式：{n} 组随机 (v, omega, s_l, s_r)，最大差 {worst:.1e}"
          f"（阈值 {TOL:.0e}）")

    # 2) 7 组打滑系数下的偏差表。
    print()
    print(" 2) 指令 v = 0.50、omega = 0.60 时，真实 twist 与偏差")
    print(f"    {'s_l':>5} {'s_r':>5} {'v_real':>8} {'omega_real':>11}"
          f" {'dv':>8} {'domega':>9} {'r_real':>8}")
    rows = []
    for s_l, s_r in S_CASES:
        v_t, w_t = apply_slip(V_TEST, W_TEST, s_l, s_r)
        dv = (v_t - V_TEST) / V_TEST
        dw = (w_t - W_TEST) / W_TEST
        r_real = v_t / w_t if abs(w_t) > 1e-12 else float("inf")
        rows.append((s_l, s_r, v_t, w_t, dv, dw, r_real))
        print(f"    {s_l:5.2f} {s_r:5.2f} {v_t:8.4f} {w_t:11.4f}"
              f" {dv * 100:7.2f}% {dw * 100:8.2f}% {r_real:8.4f}")

    # 3) 纯跟踪跑偏：指令直行，左右轮一个 0.8 一个 1.0。
    n_steps = int(round(DRIFT_T / SIM_DT))
    s0 = np.array([0.0, 0.0, 0.0, DRIFT_V, 0.0], dtype=np.float64)
    ideal = np.array([0.0, 0.0, 0.0, DRIFT_V, 0.0], dtype=np.float64)
    for _ in range(n_steps):
        ideal = exact_step(ideal, DRIFT_V, 0.0, SIM_DT)
    traj = simulate_slip(s0, DRIFT_V, 0.0, 0.80, 1.00, n_steps, SIM_DT)

    v_real, w_real = apply_slip(DRIFT_V, 0.0, 0.80, 1.00)
    print()
    print(f" 3) 纯跟踪跑偏：指令「直行 {DRIFT_V:.1f} m/s、omega = 0」{DRIFT_T:.0f} s，"
          f"s_l = 0.80、s_r = 1.00")
    print(f"    真实 twist：v = {v_real:.4f} m/s、omega = {w_real:.4f} rad/s"
          f"（指令 omega = 0，真实不是 0）")
    print(f"    理想的 20 s 终点：(x, y) = ({ideal[SX]:.4f}, {ideal[SY]:.4f})，朝向 {ideal[STH]:+.4f} rad")
    print(f"    打滑的 20 s 终点：(x, y) = ({traj[-1, SX]:.4f}, {traj[-1, SY]:.4f})，"
          f"朝向 {traj[-1, STH]:+.4f} rad")
    print(f"    纵向少走 {ideal[SX] - traj[-1, SX]:.4f} m、"
          f"横向偏移 {abs(traj[-1, SY]):.4f} m、最大横向 {np.max(np.abs(traj[:, SY])):.4f} m")
    print(f"    20 s 后朝向偏了 {abs(traj[-1, STH]) * 180.0 / np.pi:.1f} 度"
          f"（{abs(traj[-1, STH]) / np.pi:.2f} pi）")
    print(f"    轨迹的曲率半径 v/omega = {v_real / w_real:.3f} m —— 一条「直线」自己弯成了圆")

    # 对称打滑（前 5 组）的两个不变量：dv == domega，曲率半径不变。
    dv_sym = max(abs(rows[i][4] - rows[i][5]) for i in range(5))
    r_sym = max(abs(rows[i][6] - V_TEST / W_TEST) for i in range(5))
    dw_asym = abs(rows[5][5])
    ok = (
        worst < TOL
        and dv_sym < 1e-12
        and r_sym < 1e-12
        and dw_asym > 0.30
        and abs(traj[-1, SY]) > 0.5
    )
    print()
    print(" SELF CHECK（答案写在这里，别只写「是」）")
    print(f"  1. 左右同为 0.80 时 v 和 omega 都掉 {abs(rows[4][4]) * 100:.2f}%，"
          f"但曲率半径 {rows[4][6]:.4f} m 一点没变 —— 为什么对称打滑只改速度尺度？")
    print(f"  2. 只有左侧 0.80 时 omega 误差 {rows[5][5] * 100:+.2f}%：均值项 "
          f"{W_TEST * 0.9:+.4f} rad/s、差速项 {V_TEST / WHEEL_BASE * (1.00 - 0.80):+.4f} rad/s，"
          f"哪一项更大？")
    print(f"  3. 纯跟踪为什么看不见这个偏差？它用的是轮速里程计，而里程计也按打滑后的轮速算")
    print()
    print(f" [{'PASS' if ok else 'FAIL'}] 判据：解析/数值差 < {TOL:.0e}、"
          f"对称打滑 |dv-domega| 与曲率不变 < 1e-12、非对称 domega > 30%、横向偏移 > 0.5 m")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
