"""
============================================================================
阶段 11 · 作业 3：rad/s、m/s、RPM 三种单位，错一次慢 20 倍
============================================================================

目标
----
我们的策略输出的是车体速度 ``(v, ω)``，单位 m/s 与 rad/s；Webots 的
``RotationalMotor.setVelocity()`` 要的是**轮子角速度** rad/s；而电机手册、
减速箱铭牌、调试界面常用 RPM。三套单位之间差一个轮半径 r=0.05 m 和一个
60/(2π)≈9.55，混一次就是 20 倍或 9.5 倍的静默错误 —— 车照跑，只是变慢或
冲过头，不会抛异常。

这道题要求你实现三个换算：``twist_to_wheels``、``wheels_to_twist``、
``rpm``，并打印直行与原地转时的轮速，最后算一遍「把 0.6 直接当 rad/s 填」
会慢多少。

原理
----
    差速运动学（b = 轮距 0.34 m，r = 轮半径 0.05 m）：

        v_l = v − ω·b/2          v_r = v + ω·b/2
        v   = (v_l + v_r)/2      ω   = (v_r − v_l)/b

    轮子角速度：  ω_wheel = v_wheel / r          [rad/s]
    转成转速：    RPM     = ω_wheel · 60/(2π)    [转/分]

    正 ω 在本项目里是逆时针（左转）：左轮慢、右轮快。

运行
----
    python stage11_webots/homework/hw3_wheel_units.py

产出
----
    终端：直行 v=0.60 的轮速（m/s、rad/s、RPM）、原地转 ω=1.20 的左右轮速、
          200 组往返误差，以及两种单位写错后的实际车速
============================================================================
"""
from __future__ import annotations

import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]   # homework 是两级
sys.path.insert(0, str(ROOT))

import numpy as np

from stage0_env.config import V_MAX, W_MAX, WHEEL_BASE, WHEEL_RADIUS


def twist_to_wheels(
    v: float, omega: float, *, half_base: float = WHEEL_BASE / 2.0
) -> tuple[float, float]:
    """车体速度 (m/s, rad/s) → 左右轮线速度 (m/s, m/s)；正 ω = 逆时针。"""
    raise NotImplementedError("请先实现 twist_to_wheels()")


def wheels_to_twist(
    v_left: float, v_right: float, *, wheel_base: float = WHEEL_BASE
) -> tuple[float, float]:
    """左右轮线速度 (m/s, m/s) → 车体速度 (m/s, rad/s)；``twist_to_wheels`` 的逆。"""
    raise NotImplementedError("请先实现 wheels_to_twist()")


def rpm(rad_s: float) -> float:
    """角速度 rad/s → 转速 转/分。"""
    raise NotImplementedError("请先实现 rpm()")


def main() -> int:
    print("=" * 78)
    print(" 作业 3：rad/s、m/s、RPM 三种单位，错一次慢 20 倍")
    print("=" * 78)

    try:
        vl, vr = twist_to_wheels(V_MAX, 0.0)
        spin_l, spin_r = twist_to_wheels(0.0, W_MAX)
        back_v, back_w = wheels_to_twist(vl, vr)
        rpm_straight = rpm(vl / WHEEL_RADIUS)

        rng = np.random.default_rng(0)
        vs = rng.uniform(-V_MAX, V_MAX, 200)
        ws = rng.uniform(-W_MAX, W_MAX, 200)
        errs = []
        for v, w in zip(vs, ws):
            l, r = twist_to_wheels(float(v), float(w))
            bv, bw = wheels_to_twist(l, r)
            errs.append(max(abs(bv - v), abs(bw - w)))
        roundtrip = float(np.max(errs))
    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        return 1

    wheel_rad_s = vl / WHEEL_RADIUS
    max_velocity = 20.0          # PROTO 里 RotationalMotor 的 maxVelocity，rad/s
    print()
    print(f" 1) 直行 v={V_MAX:.2f} m/s：左 {vl:.3f} / 右 {vr:.3f} m/s "
          f"= {wheel_rad_s:.3f} rad/s = {rpm_straight:.1f} RPM")
    print(f"    Webots maxVelocity {max_velocity:.0f} rad/s = "
          f"{max_velocity * WHEEL_RADIUS:.3f} m/s；直行只用到 "
          f"{V_MAX / (max_velocity * WHEEL_RADIUS) * 100:.0f}%")
    print(f"    往返回来：v={back_v:.3f} m/s，ω={back_w:+.3f} rad/s")

    print()
    print(f" 2) 原地转 ω={W_MAX:.2f} rad/s（逆时针）：左 {spin_l:.3f} / "
          f"右 {spin_r:+.3f} m/s = {spin_l / WHEEL_RADIUS:+.3f} / "
          f"{spin_r / WHEEL_RADIUS:+.3f} rad/s")
    print(f"    轮距 b={WHEEL_BASE:.2f} m，|v| = ω·b/2 = "
          f"{abs(spin_l):.3f} m/s（两轮等值反向）")

    print()
    print(f" 3) 200 组随机 (v, ω) 往返：最大误差 {roundtrip:.1e}")
    print(f"    （要精确到 1e-15 量级；如果到了 1e-3，多半是 b 与 b/2 混了）")

    wrong_slow = V_MAX * WHEEL_RADIUS
    wrong_fast = rpm_straight * WHEEL_RADIUS
    print()
    print(" 4) 单位写错的后果：")
    print(f"    把 {V_MAX:.2f} 当 rad/s 填进去 → 轮子 {wrong_slow:.3f} m/s，"
          f"比目标慢 {V_MAX / wrong_slow:.0f} 倍")
    print(f"    把 {rpm_straight:.1f}（RPM）当 rad/s 填 → 轮子 {wrong_fast:.3f} m/s，"
          f"是 maxVelocity 换算值 {max_velocity * WHEEL_RADIUS:.1f} m/s 的 "
          f"{wrong_fast / (max_velocity * WHEEL_RADIUS):.1f} 倍")

    ok = (
        abs(vl - V_MAX) < 1e-12
        and abs(vr - V_MAX) < 1e-12
        and abs(spin_l + W_MAX * WHEEL_BASE / 2.0) < 1e-12
        and abs(spin_r - W_MAX * WHEEL_BASE / 2.0) < 1e-12
        and abs(rpm_straight - 114.6) < 0.05
        and roundtrip < 1e-12
        and abs(wrong_slow - 0.03) < 1e-12
    )
    print()
    print(" SELF CHECK（答案写在这里，别只写「是」）")
    print("  1. 为什么是 v±ω·b/2，而不是 v±ω？b/2 的几何意义是什么？")
    print("  2. maxVelocity 20 rad/s 对应 1.0 m/s，比 V_MAX=0.6 大，"
          "为什么不干脆设成 12 rad/s？")
    print("  3. 如果左右轮在 PROTO 里装反了（转向相反），直行时车会怎样？")
    print()
    print(f" [{'PASS' if ok else 'FAIL'}] 判据：直行 12.000 rad/s、原地转 ±4.080 rad/s、"
          f"114.6 RPM、200 组往返 < 1e-12")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
