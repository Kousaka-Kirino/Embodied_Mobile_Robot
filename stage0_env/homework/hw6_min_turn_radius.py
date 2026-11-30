"""
============================================================================
阶段 0 · 作业 6：最小转弯半径 0.5 m，能不能在 0.8 m 走廊里掉头？
============================================================================
目标
----
`r_min = V_MAX / W_MAX = 0.5 m` 是这台车最紧的弯。0.8 m 宽的走廊听起来
「比车宽一倍」，但掉头要的是**直径**，不是半径。这道题让你算清楚三件事：

    1. 单段 180° 圆弧掉头，走廊至少要多宽？（含车体半径）
    2. 退一步用「前进 - 倒车 - 前进」的三段式掉头，又需要多宽？
    3. 结论落到规划层：什么情况下必须禁止掉头，用什么替代？

原理
----
    最小转弯半径（v 取最大、omega 取最大时）::

        r_min = V_MAX / W_MAX = 0.60 / 1.20 = 0.50 m

    掉头 = 车头转 180°，轨迹是半径 r_min 的半圆。**车心**的横向跨度是
    直径 2*r_min；再加上车体半径 R 在两侧各占一份::

        单段掉头所需走廊宽度 W_u = 2*r_min + 2*R

    三段式（前进 90° - 倒车直线 - 前进 90°）把半圆拆成两个四分之一圆，
    两个四分之一圆都落在同一条宽 r_min 的带子里，所以::

        W_3 = r_min + 2*R

    注意 W_3 只比 W_u 少一个 r_min：想再窄，就只能靠多次揉库，
    而本项目**不允许倒车**（`config.py` 的显式取舍），所以这条退路也封了。

运行
----
    python stage0_env/homework/hw6_min_turn_radius.py

产出
----
    终端：r_min、两种掉头的解析宽度与数值实测宽度、0.8 m 走廊的判定
============================================================================
"""
from __future__ import annotations

import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]   # homework 是两级
sys.path.insert(0, str(ROOT))

import numpy as np

from stage0_env.config import (
    MAPGEN_MIN_CORRIDOR,
    ROBOT_RADIUS,
    V_MAX,
    W_MAX,
)
from stage0_env.kinematics import STATE_DIM, STH, SX, SY, exact_step

OUT_DIR = pathlib.Path(__file__).resolve().parent / "outputs"
#: 要判定的走廊宽度（米）。取项目里最常见的窄走廊。
CORRIDOR = 0.80
#: 画/推圆弧时每 180° 切多少段。段数越多，弦长越接近弧长。
N_ARC = 720


def min_turn_radius(v_max: float, w_max: float) -> float:
    """最小转弯半径 `r_min = v_max / w_max`（米）。

    这个式子只在 v 与 omega 同时取到上限时成立，所以它给出的是**最紧**的弯，
    不是「任何速度下都能转这么紧」。
    """
    raise NotImplementedError("请先实现 min_turn_radius()")


def u_turn_width(r_min: float, robot_radius: float) -> float:
    """单段 180° 圆弧掉头所需的最小走廊宽度（米），含两侧车体半径。"""
    raise NotImplementedError("请先实现 u_turn_width()")


def three_point_width(r_min: float, robot_radius: float) -> float:
    """「前进 90° - 倒车直线 - 前进 90°」三段式掉头所需的最小走廊宽度（米）。"""
    raise NotImplementedError("请先实现 three_point_width()")


def measure_height(traj: np.ndarray, robot_radius: float) -> float:
    """数值实测一条轨迹扫过的走廊高度：车心 y 的极差 + 两侧车体半径。

    返回
    ----
    米。轨迹为空（0 行）时返回 `float('nan')`。
    """
    raise NotImplementedError("请先实现 measure_height()")


def run_segments(
    start: np.ndarray,
    segments: list[tuple[float, float, float]],
    n_per_rad: int = N_ARC,
) -> np.ndarray:
    """按 `[(v, omega, 转角), ...]` 顺序推轨迹，返回 `(N, 5)`。

    转角为 0 的段按「直线 + 给定时间」处理（用于倒车直线段）。
    这个函数已经写好，不用你改。
    """
    state = np.asarray(start, dtype=np.float64)
    traj = [state.copy()]
    for v, omega, sweep in segments:
        if abs(omega) < 1e-12:
            n = max(1, int(round(abs(sweep) / 0.01)))
            dt = sweep / n
        else:
            n = max(1, int(round(abs(sweep) * n_per_rad / math.pi)))
            dt = abs(sweep) / (abs(omega) * n)
            dt = math.copysign(dt, sweep / omega)
        for _ in range(n):
            state = exact_step(state, v, omega, dt)
            traj.append(state.copy())
    return np.vstack(traj)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 78)
    print(" 作业 6：最小转弯半径与 0.8 m 走廊里的掉头可行性")
    print("=" * 78)
    print(f" V_MAX = {V_MAX:.2f} m/s、W_MAX = {W_MAX:.2f} rad/s、车体半径 R = {ROBOT_RADIUS:.2f} m")
    print(f" 待判定走廊宽度 {CORRIDOR:.2f} m；地图生成器允许的最窄走廊 "
          f"{MAPGEN_MIN_CORRIDOR:.2f} m（= 2R + 0.10）")

    try:
        r_min = min_turn_radius(V_MAX, W_MAX)
        w_u = u_turn_width(r_min, ROBOT_RADIUS)
        w_3 = three_point_width(r_min, ROBOT_RADIUS)
        # 单段 180°：从 (0, R) 出发，左转半圈。
        s_u = np.array([0.0, ROBOT_RADIUS, 0.0, r_min * W_MAX, W_MAX])
        traj_u = run_segments(s_u, [(r_min * W_MAX, W_MAX, math.pi)])
        # 三段式：90° 左转 -> 直线倒车 r_min -> 90° 左转。
        s_3 = np.array([0.0, ROBOT_RADIUS, 0.0, r_min * W_MAX, W_MAX])
        # 中间段给的是**秒数**不是米数：要走 r_min 米，得开 r_min / V_MAX 秒。
        traj_3 = run_segments(
            s_3,
            [
                (r_min * W_MAX, W_MAX, 0.5 * math.pi),
                (-r_min * W_MAX, 0.0, r_min / V_MAX),
                (r_min * W_MAX, W_MAX, 0.5 * math.pi),
            ],
        )
        h_u = measure_height(traj_u, ROBOT_RADIUS)
        h_3 = measure_height(traj_3, ROBOT_RADIUS)
    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        return 1

    print()
    print(" 1) 最小转弯半径")
    print(f"    r_min = V_MAX / W_MAX = {r_min:.4f} m，直径 {2 * r_min:.4f} m")
    print(f"    曲率 kappa_max = W_MAX / V_MAX = {W_MAX / V_MAX:.4f} 1/m")

    print()
    print(" 2) 两种掉头所需的走廊宽度（解析 vs 数值实测）")
    print(f"    {'方式':<14}{'解析 (m)':>10}{'实测 (m)':>10}{'差 (m)':>10}")
    print(f"    {'单段 180°':<12}{w_u:10.4f}{h_u:10.4f}{abs(w_u - h_u):10.1e}")
    print(f"    {'三段式':<13}{w_3:10.4f}{h_3:10.4f}{abs(w_3 - h_3):10.1e}")
    print(f"    单段掉头的横向跨度（车心）：{np.ptp(traj_u[:, SY]):.4f} m；"
          f"三段式：{np.ptp(traj_3[:, SY]):.4f} m")
    print(f"    三段式的 x 跨度：{np.ptp(traj_3[:, SX]):.4f} m（车心安放区 {r_min:.2f} m + 两侧 R）")

    print()
    print(f" 3) 判定：{CORRIDOR:.2f} m 走廊")
    for name, need in (("单段 180° 掉头", w_u), ("三段式掉头", w_3)):
        gap = CORRIDOR - need
        verdict = "可行" if gap >= 0.0 else "不可行"
        print(f"    {name}：需要 {need:.4f} m，{verdict}，余量 {gap:+.4f} m"
              f"（{'富余' if gap >= 0 else '差'} {abs(gap):.4f} m）")
    print(f"    对照：地图生成器允许的最窄走廊 {MAPGEN_MIN_CORRIDOR:.2f} m，"
          f"比三段式还窄 {w_3 - MAPGEN_MIN_CORRIDOR:.2f} m")

    print()
    print(" 4) 规划层约束建议")
    print(f"    (a) 走廊宽 < {w_u:.2f} m 时，禁止 180° 掉头 —— 单段圆弧会顶到两侧墙")
    print(f"    (b) 走廊宽 < {w_3:.2f} m 时，连三段式也不行，只能「绕行」而不是「回头」")
    print("    (c) 若某张图必须掉头，先检查地图里有没有 >= "
          f"{w_3:.2f} m 的开阔区，没有就换目标点顺序")
    print("    (d) 不要靠「多揉几把」兜底：本项目 v >= 0，倒车动作根本不在动作空间里")

    ok = (
        abs(r_min - 0.5) < 1e-12
        and abs(h_u - w_u) < 1e-6
        and abs(h_3 - w_3) < 1e-6
        and w_u > CORRIDOR
        and w_3 > CORRIDOR
    )
    print()
    print(" SELF CHECK（答案写在这里，别只写「是」）")
    print(f"  1. 0.8 m 走廊为什么不够？需要 {w_u:.2f} m，是走廊宽度的 {w_u / CORRIDOR:.2f} 倍")
    print(f"  2. 三段式把需求从 {w_u:.2f} 压到 {w_3:.2f} m，省下的 {w_u - w_3:.2f} m 正好是多少？")
    print(f"  3. 既然三段式也进不去 0.8 m，规划器在死胡同里唯一正确的动作是什么？")
    print()
    print(f" [{'PASS' if ok else 'FAIL'}] 判据：r_min = 0.5、实测与解析差 < 1e-6 m、"
          f"两种掉头都放不进 {CORRIDOR:.2f} m")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
