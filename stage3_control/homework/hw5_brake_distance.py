"""==== 阶段 3 · 作业 5：刹得住吗 —— 刹车距离与限速互逆 ====

目标
    实现一对互逆函数：
        brake_distance(v)      以减速度 a 从 v 刹到 0，要滑多远
        max_speed_for_gap(gap) 只剩 gap 米时，最高还能开多快
    验证二者严格互逆（误差 0.00e+00），再用欧拉积分这种笨办法独立对拍。

原理
    匀减速：v(t) = v0 − a·t，刹停时间 t = v0/a，
    距离 s = v0·t − ½a·t² = v0² / (2a)。反过来，给定距离 s，
    能刹住的最大初速度 v = √(2a·s)。安全层就是用后者把「还剩多少米」
    翻译成「这一步允许开多快」。

运行
    & D:\\Miniconda3\\envs\\emr\\python.exe stage3_control/homework/hw5_brake_distance.py

产出
    1) v → 刹车距离表
    2) 「距离 → 速度 → 距离」互逆误差
    3) 欧拉积分对拍
    4) 0.6 m/s 需要多少米、连 stop_dist 一起算总预留
    末尾 [PASS]/[FAIL]，退出码 0 表示通过。
"""
from __future__ import annotations

import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]  # homework 是两级
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stage0_env.config import A_MAX, ROBOT_RADIUS, V_MAX

#: 安全层留的停车余量，米
STOP_MARGIN = 0.10
#: 要检查的几个速度
V_GRID = (0.2, 0.4, 0.6)
#: 欧拉积分步长
EULER_DT = 1e-3


def brake_distance(v: float, a: float = A_MAX) -> float:
    """从 v 以匀减速度 a 刹到 0 所滑的距离，米。

    参数
        v  初速度，m/s
        a  减速度，m/s²，必须为正

    返回
        v² / (2a)。v ≤ 0 时返回 0.0。

    提示
        匀减速的位移公式是 s = v²/(2a)，不需要循环，也不需要开方。
    """
    raise NotImplementedError("请先实现 brake_distance()")


def max_speed_for_gap(gap: float, a: float = A_MAX) -> float:
    """只剩 gap 米时，仍然能刹住的最大速度，m/s。

    参数
        gap  可用距离（已经扣掉车半径和停车余量），米
        a    减速度，m/s²，必须为正

    返回
        √(2a·gap)。gap ≤ 0 时返回 0.0。

    提示
        这是 brake_distance 的反函数；注意先判 gap ≤ 0，否则 sqrt 会爆
        （或者得到 nan）。
    """
    raise NotImplementedError("请先实现 max_speed_for_gap()")


def main() -> int:
    print("=" * 78)
    print("阶段 3 · 作业 5：刹得住吗 —— 刹车距离与限速互逆")
    print("=" * 78)
    try:
        print(f"1) 减速度 a = {A_MAX:.2f} m/s²，v → 刹车距离")
        for v in V_GRID:
            print(f"   v={v:.1f} m/s → {brake_distance(v):.6f} m   "
                  f"（{(v * v) / (2 * A_MAX):.6f} m 是解析值）")

        # 2) 互逆：v → d → v，往返误差应当严格为 0
        err = 0.0
        print("2) 互逆检查：max_speed_for_gap(brake_distance(v))")
        for v in V_GRID:
            back = max_speed_for_gap(brake_distance(v))
            err = max(err, abs(back - v))
            print(f"   v={v:.1f} → d={brake_distance(v):.6f} → v'={back:.6f}   "
                  f"差 {abs(back - v):.2e}")

        # 3) 独立对拍：欧拉积分一步步减速度，累加走过的距离
        v0 = 0.6
        v, dist = v0, 0.0
        while v > 0.0:
            dist += v * EULER_DT
            v -= A_MAX * EULER_DT
        euler_err = abs(dist - brake_distance(v0))
        print(f"3) 欧拉积分（dt={EULER_DT * 1000:.0f} ms）从 {v0:.1f} m/s 刹到 0："
              f"走了 {dist:.6f} m，与解析值差 {euler_err:.2e} m")

        stop_dist = ROBOT_RADIUS + STOP_MARGIN
        need = stop_dist + brake_distance(v0)
        print(f"4) 0.6 m/s 的刹车距离 {brake_distance(v0):.3f} m；"
              f"stop_dist = 车半径 {ROBOT_RADIUS:.2f} + 余量 {STOP_MARGIN:.2f} "
              f"= {stop_dist:.2f} m")
        print(f"   也就是说，全速 {V_MAX:.2f} m/s 时，离墙 {need:.2f} m 就必须看见它，"
              "否则刹不住")

        ok = (
            abs(brake_distance(0.6) - 0.12) < 1e-12
            and abs(brake_distance(0.2) - 0.04 / 3.0) < 1e-12
            and abs(max_speed_for_gap(0.0)) < 1e-12
            and err < 1e-12
            and euler_err < 1e-3
        )
        print("-" * 78)
        print(f" [{'PASS' if ok else 'FAIL'}] 判据：brake_distance(0.6)=0.12 m；"
              "互逆误差 < 1e-12；欧拉对拍误差 < 1e-3 m")
        print(f" 结论：{'两个方向严格互逆，安全层可以直接拿 gap 反推限速' if ok else '公式或边界写错了'}")

        print("-" * 78)
        print("SELF CHECK（答案写在这里，别只写「是」）")
        print(f" 1) 为什么刹车距离和速度是平方关系，而不是和速度成正比？")
        print(f" 2) 互逆误差是 {err:.1e}，欧拉对拍误差是 {euler_err:.1e}，"
              "两者差在哪儿？")
        print(f" 3) 如果减速度只有 {A_MAX / 2:.2f} m/s²，0.6 m/s 的刹车距离会变成多少？"
              "安全层该改哪个常量？")
        return 0 if ok else 1
    except NotImplementedError as exc:  # 唯一允许的 try/except
        print(f"还没做完：{exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
