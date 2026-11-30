"""==== 阶段 3 · 作业 3：纯跟踪的那条公式，自己推一遍 ====

目标
    1) 从几何关系推出 κ = 2·sin(α) / L，并在 r = 1 m 的圆弧上逐点验证，
       要求最大偏差 < 1e-3。
    2) 把前视距离 L 从 0.3 扫到 1.2，看「抄近路」和「收敛慢」怎么此消彼长。

原理
    车心 O 在圆上（曲率中心 C，半径 r），前视点 P 也在圆上，车头沿切线。
    三角形 O-C-P 是等腰的：OC = CP = r，OP = L，顶角 ∠OCP = 2α，
    其中 α 是前视方向相对车头的夹角。于是弦长 L = 2r·sin(α)，
    曲率 κ = 1/r = 2·sin(α)/L。α 从车头量起，用 atan2 算完再 wrap 到 ±π。

运行
    & D:\\Miniconda3\\envs\\emr\\python.exe stage3_control/homework/hw3_pure_pursuit_derive.py

产出
    1) 圆弧上 4 个点的 κ 实测值（都该是 1.0000x）
    2) 4 个前视距离的尾段 RMSE、收敛时间、峰值角速度
    末尾 [PASS]/[FAIL]，退出码 0 表示通过。
"""
from __future__ import annotations

import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]  # homework 是两级
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from stage0_env.kinematics import wrap_angle
from stage3_control.pursuit import (
    PurePursuit,
    cross_track_rmse,
    make_arc,
    make_line,
)

#: 验证用的圆弧半径
ARC_RADIUS = 1.0
#: 圆弧扫过的角度，半圆足够
ARC_SWEEP_DEG = 180.0
#: 圆弧离散点数，越多折线越贴近真圆
ARC_N = 400
#: 验证用的前视距离
LOOKAHEAD_DERIVE = 0.60
#: 在圆弧的哪些角度上取点验证
DEG_SAMPLES = (10.0, 30.0, 60.0, 90.0)
#: 前视距离扫描
LOOKAHEAD_GRID = (0.3, 0.6, 0.9, 1.2)
#: 直线路径长度
LINE_LENGTH = 6.0
#: 初始横向偏差
START_OFFSET = 0.30
#: 跟踪拍数与步长
N_STEPS = 600
DT = 0.02
#: 尾段拍数，200 拍 = 4 s
TAIL = 200
#: 收敛判据：横向偏差小于 5 cm
CONV_TOL = 0.05


def kappa_from_geometry(state: np.ndarray, target: np.ndarray) -> float:
    """由「车 + 前视点」两点几何算曲率 κ。

    参数
        state   车辆状态 (x, y, θ)，至少前三个分量
        target  前视点 (x, y)

    返回
        曲率 κ，单位 1/m。前视点与车重合时返回 0.0。

    提示
        1. dx, dy = target - state[:2]；dist = hypot(dx, dy)。
        2. α = wrap_angle(atan2(dy, dx) - state[2])。
        3. κ = 2·sin(α) / dist。
    """
    raise NotImplementedError("请先实现 kappa_from_geometry()")


def scan_lookahead(
    lookaheads: tuple[float, ...],
    *,
    n_steps: int = N_STEPS,
) -> list[dict[str, float]]:
    """对每个前视距离跑一次直线跟踪，返回一列表。

    返回的字典至少有这些键
        lookahead   前视距离
        tail_rmse   最后 4 s 的横向偏差 RMSE
        tail_max    最后 4 s 的横向偏差最大值
        conv_time   横向偏差最后一次大于 5 cm 的下一拍对应的时间，秒
        max_omega   整段里 |ω| 的最大值，rad/s

    提示
        1. 起点用 (0, 0.30, 0, 0, 0)，路径用 make_line(LINE_LENGTH)。
        2. `PurePursuit(lookahead=L).follow(start, path, n_steps, DT)` 返回的
           字典里有 t / d_cross / w。
        3. 尾段 RMSE 用 `cross_track_rmse(np.stack([traj["x"], traj["y"]], axis=1),
           path, skip=n_steps - TAIL)`：它吃 (N, 2) 数组，不是 follow 返回的字典。
    """
    raise NotImplementedError("请先实现 scan_lookahead()")


def main() -> int:
    print("=" * 78)
    print("阶段 3 · 作业 3：纯跟踪的那条公式，自己推一遍")
    print("=" * 78)
    try:
        # 1) 圆弧逐点验证
        arc = make_arc(ARC_RADIUS, ARC_SWEEP_DEG, n=ARC_N)
        pp = PurePursuit(lookahead=LOOKAHEAD_DERIVE)
        print(f"1) 圆弧 r = {ARC_RADIUS:.1f} m，前视 {LOOKAHEAD_DERIVE:.2f} m，"
              "逐点算 κ（真值 1.0）")
        print(f"   {'θ(°)':>6} {'α(°)':>9} {'弦长(m)':>9} {'κ':>12} {'偏差':>10}")
        errors = []
        for deg in DEG_SAMPLES:
            th = math.radians(deg)
            state = np.array(
                [ARC_RADIUS * math.sin(th), ARC_RADIUS * (1.0 - math.cos(th)), th, 0.0, 0.0]
            )
            tgt = pp.target_point(state, arc)
            dx, dy = tgt[0] - state[0], tgt[1] - state[1]
            alpha = wrap_angle(math.atan2(dy, dx) - state[2])
            kappa = kappa_from_geometry(state, tgt)
            errors.append(abs(kappa - 1.0 / ARC_RADIUS))
            print(f"   {deg:6.1f} {math.degrees(alpha):9.3f} {math.hypot(dx, dy):9.4f} "
                  f"{kappa:12.6f} {kappa - 1.0 / ARC_RADIUS:+10.2e}")
        max_err = max(errors)
        print(f"   最大偏差 {max_err:.2e}（判据 < 1e-3）")

        # 2) 前视距离扫描
        rows = scan_lookahead(LOOKAHEAD_GRID)
        print()
        print(f"2) 直线 {LINE_LENGTH:.0f} m，初始横偏 {START_OFFSET:.2f} m，"
              f"{N_STEPS} 拍 = {N_STEPS * DT:.0f} s")
        print(f"   {'前视(m)':>7} {'尾段RMSE':>10} {'尾段最大':>10} {'收敛(s)':>9} {'峰值|ω|':>9}")
        for r in rows:
            print(f"   {r['lookahead']:7.1f} {r['tail_rmse']:10.6f} {r['tail_max']:10.4f} "
                  f"{r['conv_time']:9.2f} {r['max_omega']:9.3f}")

        conv = [r["conv_time"] for r in rows]
        mono = all(conv[i] < conv[i + 1] for i in range(len(conv) - 1))
        row_06 = rows[1]
        ok = (
            max_err < 1e-3
            and mono
            and 5e-4 < row_06["tail_rmse"] < 2e-3
            and rows[0]["max_omega"] > rows[-1]["max_omega"]
        )
        print("-" * 78)
        print(f" [{'PASS' if ok else 'FAIL'}] 判据：圆弧上 |κ−1| < 1e-3；"
              "收敛时间随前视距离单调变长；前视 0.6 尾段 RMSE 在 5e-4~2e-3 m")
        best = min(rows, key=lambda r: r["tail_rmse"])
        print(f" 结论：{'公式对得上圆，前视越短收敛越快、打角越急' if ok else '有一项不达标，先查 wrap 和单位'}"
              f"；尾段最干净的是前视 {best['lookahead']:.1f} m")

        print("-" * 78)
        print("SELF CHECK（答案写在这里，别只写「是」）")
        print(f" 1) 为什么 κ 的偏差是 {max_err:.1e} 而不是 0？"
              "（提示：圆弧是怎么离散成折线的）")
        print(f" 2) 前视 0.3 m 收敛只用 {rows[0]['conv_time']:.2f} s，"
              f"前视 1.2 m 要 {rows[-1]['conv_time']:.2f} s，为什么？")
        print(f" 3) 前视 0.3 m 的峰值角速度 {rows[0]['max_omega']:.3f} rad/s，"
              f"1.2 m 只有 {rows[-1]['max_omega']:.3f}，这对真实车意味着什么？")
        return 0 if ok else 1
    except NotImplementedError as exc:  # 唯一允许的 try/except
        print(f"还没做完：{exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

