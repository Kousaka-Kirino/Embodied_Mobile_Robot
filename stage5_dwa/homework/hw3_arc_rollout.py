"""
============================================================================
阶段 5 · 作业 3：匀速圆弧闭式解，与 RK4 对拍（★★☆）
============================================================================
目标
----
DWA 每拍要推演 135 条轨迹、每条 21 个点。用 RK4 一条条积，单拍 13 ms；
用「匀速圆弧闭式解」一次算完一批，单拍 0.34 ms。这道题要回答三件事：

    1. 闭式解长什么样，为什么 `w → 0` 要单独判；
    2. 半圈轨迹的误差到底是 O(dt) 还是 O(dt²) —— 量出来，别猜；
    3. 误差的真正来源是「步数取整 n = round(H/dt)」，而不是积分精度。

做法：对 dt ∈ {0.05, 0.025, 0.0125, 0.00625} 各算一遍

    arc  : 闭式解从 0 走到 n*dt（n = round(H/dt)）
    ideal: 闭式解从 0 走到 H（H = π/ω，正好半圈）
    rk4  : RK4 以同一步长 dt 从 0 走到 n*dt

然后看 arc 与 ideal 的距离、rk4 与 arc 的距离各随 dt 怎么变。

原理
----
    恒定 (v, ω) 下，车走的是半径 r = v/ω 的圆弧，圆心在车的左侧
    （ω>0 逆时针）：

        x(t) = x0 + r*(sin(θ0+ωt) - sin θ0)
        y(t) = y0 - r*(cos(θ0+ωt) - cos θ0)
        θ(t) = θ0 + ωt

    ω→0 时 r→∞，两个 sin/cos 之差要化成直线，否则 0/0：
        x(t) = x0 + v*t*cos θ0,  y(t) = y0 + v*t*sin θ0

    半圈的时间是 H = π/ω = 3.14159265/0.6 = 5.235988 s。用 dt=0.01 走，
    n = round(523.5988) = 524，实际走了 5.24 s，比半圈多 0.004 s；
    多走的弧长 = v*0.004 = 1.20e-03 m —— 这就是阶段 5 报告里那个 1.20e-03。

运行
----
    python stage5_dwa/homework/hw3_arc_rollout.py

产出
----
    终端：4 档 dt 的 n、实际用时、与半圈理想点的距离、误差上界 v*dt/2、
          RK4 同刻自误差及其收敛比、w=0 的直线退化为 0 的证据
============================================================================
"""
from __future__ import annotations

import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]   # homework 是两级
sys.path.insert(0, str(ROOT))

import numpy as np

from stage0_env.kinematics import rk4_step

#: 半圈的工况：v=0.3 m/s、ω=0.6 rad/s → r = 0.5 m，从 (0,0,0) 出发。
V_TEST = 0.3
W_TEST = 0.6
#: 半圈用时 H = π/ω。
H_TEST = math.pi / W_TEST
#: 状态是 [x, y, yaw, v, w]，初值全 0。
STATE0 = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
#: 要对比的 4 档步长。
DTS: tuple[float, ...] = (0.05, 0.025, 0.0125, 0.00625)
#: 半圈终点的理想坐标（从 (0,0,0) 逆时针半圈，落在 (0, 1)）。
IDEAL = np.array([0.0, 2.0 * V_TEST / W_TEST])
#: 「ω 视为 0」的阈值（与 rollout.W_EPS 一致）。
W_EPS = 1e-9


def arc_endpoint(state: np.ndarray, v: float, w: float, t: float) -> np.ndarray:
    """匀速圆弧闭式解，返回 t 时刻的 [x, y, yaw]。

    提示
    ----
    - 先算 `th = state[2] + w * t`；
    - `abs(w) < W_EPS` 时走直线分支：`x + v*t*cos(th0)`、`y + v*t*sin(th0)`；
    - 否则 `r = v / w`，代入上面的两个 sin/cos 之差；
    - `t=0` 时应逐位返回初始位姿，别在这里做任何「近似」。

    返回
    ----
    shape (3,) 的 float 数组 `[x, y, yaw]`。
    """
    raise NotImplementedError("请先实现 arc_endpoint()")


def rk4_endpoint(
    state: np.ndarray, v: float, w: float, t: float, dt: float
) -> np.ndarray:
    """用 RK4 以固定步长 dt 从 0 积到 t，返回 [x, y, yaw]。

    提示
    ----
    - `n = int(round(t / dt))`，循环 n 次 `rk4_step(s, v, w, dt)`；
    - 注意 RK4 积分的是 [x,y,yaw,v,w] 五维状态，v/w 在 `step` 里不变；
    - 返回时只切前三维：`s[:3]`。

    返回
    ----
    shape (3,) 的 float 数组。
    """
    raise NotImplementedError("请先实现 rk4_endpoint()")


def error_table() -> list[dict[str, float]]:
    """4 档 dt 各算一遍，返回逐档的误差字典。"""
    rows: list[dict[str, float]] = []
    for dt in DTS:
        n = int(round(H_TEST / dt))
        t_eff = n * dt
        arc = arc_endpoint(STATE0, V_TEST, W_TEST, t_eff)
        ideal = arc_endpoint(STATE0, V_TEST, W_TEST, H_TEST)
        rk4 = rk4_endpoint(STATE0, V_TEST, W_TEST, t_eff, dt)
        rows.append(
            {
                "dt": dt,
                "n": float(n),
                "t_eff": t_eff,
                "delta": t_eff - H_TEST,
                "arc_err": float(np.linalg.norm(arc[:2] - ideal[:2])),
                "rk4_err": float(np.linalg.norm(rk4[:2] - arc[:2])),
                "bound": V_TEST * dt / 2.0,
            }
        )
    return rows


def main() -> int:
    try:
        rows = error_table()
        straight = arc_endpoint(STATE0, V_TEST, 0.0, 2.0)
    except NotImplementedError as exc:  # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        print(" 提示：先写 `abs(w) < W_EPS` 的直线分支，再写 r = v/w 的圆弧分支；")
        print("       RK4 那边只要一个 for 循环 + rk4_step(state, v, w, dt)。")
        return 1

    print(f" 工况：v={V_TEST:.2f} m/s，ω={W_TEST:.2f} rad/s，r={V_TEST / W_TEST:.2f} m，"
          f"半圈 H=π/ω={H_TEST:.6f} s")
    print(f" 理想终点 ({IDEAL[0]:.6f}, {IDEAL[1]:.6f})")
    print()
    print(" 1) 闭式解走 n*dt，与「正好半圈」的差距")
    print(f"    {'dt':>7}{'n':>6}{'n·dt':>10}{'Δ=t-H':>10}{'arc 误差':>12}"
          f"{'上界 v·dt/2':>12}{'误差/(vΔ)':>11}")
    worst_ratio = 0.0
    for row in rows:
        ratio = row["arc_err"] / (V_TEST * abs(row["delta"])) if row["delta"] else 0.0
        # 弦长比弧长略短，比值 0.999997 而不是 1.000000，差在 1e-6 量级
        worst_ratio = max(worst_ratio, abs(ratio - 1.0))
        print(
            f"    {row['dt']:7.5f}{int(row['n']):>6}{row['t_eff']:>10.6f}"
            f"{row['delta']:>+10.6f}{row['arc_err']:>12.3e}"
            f"{row['bound']:>12.3e}{ratio:>11.6f}"
        )
    print("    误差 / (v·|Δ|) ≈ 1（差 3e-6 来自弦长比弧长短）⇒ 误差就是")
    print("    「时间取整」乘速度，O(dt) 而非 O(dt²)")

    print()
    print(" 2) RK4 以同一个 dt 积到 n·dt，与闭式解的自误差（这一步才是积分精度）")
    print(f"    {'dt':>7}{'RK4 自误差':>14}{'比上一档':>10}")
    prev = None
    ratios = []
    for row in rows:
        ratio_txt = "—" if prev is None else f"{prev / row['rk4_err']:.2f}×"
        if prev is not None:
            ratios.append(prev / row["rk4_err"])
        print(f"    {row['dt']:7.5f}{row['rk4_err']:>14.3e}{ratio_txt:>10}")
        prev = row["rk4_err"]
    print("    每减半一次误差约降 16 倍 ⇒ RK4 是 O(dt⁴)，但它不是可见误差的来源")

    print()
    print(" 3) w=0 的退化：闭式解应与直线逐位相同")
    print(f"    t=2.0 s、v={V_TEST:.2f} → ({straight[0]:.9f}, {straight[1]:.9f})，"
          f"理论 ({V_TEST * 2.0:.9f}, 0.000000000)")
    print(f"    差 {abs(straight[0] - V_TEST * 2.0):.1e} m")

    ok = (
        all(row["arc_err"] <= row["bound"] + 1e-15 for row in rows)
        and worst_ratio <= 1e-4
        and all(row["rk4_err"] < 1e-9 for row in rows)
        and all(8.0 <= r <= 32.0 for r in ratios)
        and abs(straight[0] - V_TEST * 2.0) <= 1e-15
        and abs(rows[0]["delta"] - (rows[0]["t_eff"] - H_TEST)) <= 1e-15
    )
    print()
    print(" SELF CHECK（答案写在这里，别只写「是」）")
    print(f"  1. 误差是 O(dt) 还是 O(dt²)？看 ratio ≈ {1.0:.3f}（实测 0.999997）："
          f"误差 = v·|n·dt − H|，取整本身是 O(dt)")
    print(f"  2. 为什么 dt 再小也降不到 0？dt=0.00625 时 n={int(rows[-1]['n'])}、"
          f"n·dt={rows[-1]['t_eff']:.6f}，Δ 与上一档相同")
    print(f"  3. RK4 的 1e-10 和闭式解的 1e-3 差 7 个数量级，为什么还说闭式解更好？"
          f"因为 1e-3 来自时间取整，两条轨迹都少走了同样的时间")
    print()
    print(f" [{'PASS' if ok else 'FAIL'}] 判据：4 档 arc 误差 ≤ v·dt/2、"
          f"误差/(vΔ)≈1（±1e-4）、RK4 自误差 <1e-9 且逐档约 1/16、w=0 差 0")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
