"""
============================================================================
阶段 2 · 作业 5：行人的「最近距离 + 相对方位」—— 方位为什么存 sin/cos
============================================================================

目标
----
``observation.PedFeatures.from_peds`` 只留两个数：最近那个行人的距离和方位。
这道题要你手写同样的两个数，然后回答一个问题：**方位为什么存 sin/cos，
而不是存角度本身**？第 2 段会把两个几乎重合的行人摆在 ±π 的两侧，
把「角度表示」的接缝量给你看（6.27 rad 的跳变）。

原理
----
    dx = px - x0,  dy = py - y0
    d   = hypot(dx, dy)                          取 argmin(d) 的那个行人
    ψ   = wrap(atan2(dy, dx) - θ)                ∈ (-π, π]
    观测：count/5、sin ψ、cos ψ                    （119..121 三格）

    为什么 sin/cos：角度在 ±π 处不连续（同一个位置，读数可以是 +3.13 或
    -3.13），网络看到的是一个 6.27 的跳变；sin/cos 是圆到平面的连续嵌入，
    两个读数给出几乎相同的向量。「先 wrap 到 (-π, π]」解决不了接缝，
    只是把接缝挪到 ±π —— 本来就在那儿。

运行
----
    python stage2_perception/homework/hw5_ped_features.py

产出
----
    终端：恒定场景下三个行人的距离/方位与官方实现逐项对比；±π 接缝那对
    行人（角度跳 6.27、sin/cos 只差 0.01）；200 组随机行人的最大误差；
    与 ``ObservationBuilder.build()`` 的 119..121 三格对拍；判据与结论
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
    LIDAR_R_MAX,
    OBS_DIM,
    OBS_IDX_PED_BEARING,
    OBS_IDX_PED_COUNT,
    OBS_PED_COUNT_SCALE,
    PED_RADIUS,
)
from stage0_env.kinematics import STH, SX, SY, wrap_angle
from stage1_maps.mapgen import make_map
from stage2_perception import lidar
from stage2_perception.observation import ObservationBuilder, PedFeatures

#: 地图种子：test 区的 2100，和验收脚本同一张图。
SEED = 2100
DIFFICULTY = "medium"
#: 随机组数与种子。
N_CASES = 200
RNG_SEED = 11
#: 判据：特征误差、观测格误差。
TOL_FEAT = 1e-9
TOL_OBS = 1e-6


def ped_at(pose: tuple[float, float, float], fwd: float, left: float) -> np.ndarray:
    """车体系 ``(前, 左)`` 偏移 -> 世界坐标（给定的辅助函数）。

    注意这里用的是运动学的**右手系**（车体 y 轴指向左），和 BEV 图像
    「列 0 = 左侧」是两套写法。行人特征只关心方位角，用右手系更省事。
    """
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return np.array([pose[0] + c * fwd - s * left, pose[1] + s * fwd + c * left])


def ped_features(
    peds: np.ndarray | None, state: np.ndarray
) -> tuple[int, float, float]:
    """返回 ``(行人数, 最近距离 m, 相对方位 rad)``；没有行人时 ``(0, LIDAR_R_MAX, 0.0)``。

    步骤提示：
        ``d = np.hypot(px-x0, py-y0)``，``k = int(np.argmin(d))``，
        ``psi = wrap_angle(np.arctan2(dy[k], dx[k]) - th)``。
        别忘了空数组要返回 ``(0, LIDAR_R_MAX, 0.0)`` —— 和官方实现保持一致，
        否则训练时「没有行人」这一格会在 0 和 8.0 之间跳。
    """
    raise NotImplementedError("请先实现 ped_features()")


def ped_to_obs(peds: np.ndarray | None, state: np.ndarray) -> np.ndarray:
    """返回观测里的 3 格 ``[count/5, sin ψ, cos ψ]``（float32）。

    步骤提示：``min(count / OBS_PED_COUNT_SCALE, 1.0)``；方位存 sin 和 cos
    两格，**不存角度**。dtype 用 ``np.float32``，和 ``build()`` 一致。
    """
    raise NotImplementedError("请先实现 ped_to_obs()")


def main() -> int:
    print("=" * 78)
    print(" 作业 5：行人的「最近距离 + 相对方位」—— 方位为什么存 sin/cos")
    print("=" * 78)
    try:
        spec = make_map(SEED, DIFFICULTY)
        pose = (float(spec.start[0]), float(spec.start[1]), float(spec.start_yaw))
        state = np.array([pose[0], pose[1], pose[2], 0.0, 0.0], dtype=np.float64)
        print(f"  0. 车在 ({pose[0]:.3f}, {pose[1]:.3f})，航向 {pose[2]:+.4f} rad；"
              f"行人在观测里占 {OBS_IDX_PED_COUNT}..{OBS_IDX_PED_BEARING + 1} 共 3 格"
              f"（总数 {OBS_DIM}）；行人半径 {PED_RADIUS} m、数量尺度 {OBS_PED_COUNT_SCALE:g}")

        # ---- 1. 手搭 3 个行人：逐项和 PedFeatures 比 ----
        peds = np.vstack([ped_at(pose, 3.0, 0.0), ped_at(pose, 1.2, 1.5),
                          ped_at(pose, 2.0, -2.0)])
        cnt, dist, psi = ped_features(peds, state)
        ref = PedFeatures.from_peds(peds, state)
        print("  1. 3 个行人（车体系 前/左）：最近的那个是 #1，距离 1.92 m、方位 +0.896")
        print(f"     我  ：count={cnt}  dist={dist:.6f} m  bearing={psi:+.6f} rad")
        print(f"     官方：count={ref.count}  dist={ref.dist:.6f} m  bearing={ref.bearing:+.6f} rad")
        print(f"     逐项差：{abs(cnt - ref.count)}、{abs(dist - ref.dist):.2e}、"
              f"{abs(psi - ref.bearing):.2e}")
        empty = ped_features(None, state)
        print(f"     没有行人时：count={empty[0]}、dist={empty[1]:.1f}（= LIDAR_R_MAX）、"
              f"bearing={empty[2]:+.1f} -> 观测 (0.000, +0.000, +1.000)")

        # ---- 2. ±π 接缝：两个人站在同一处，角度读数差 6.27 ----
        eps = 0.01
        a = np.arctan2(math.sin(pose[2] + math.pi - eps), math.cos(pose[2] + math.pi - eps))
        two = np.vstack([ped_at(pose, 3.0 * math.cos(math.pi - eps),
                                3.0 * math.sin(math.pi - eps)),
                         ped_at(pose, 3.0 * math.cos(-math.pi + eps),
                                3.0 * math.sin(-math.pi + eps))])
        raw = [wrap_angle(float(np.arctan2(p[1] - pose[1], p[0] - pose[0])) - pose[2])
               for p in two]
        print(f"  2. 两个行人（半径 3 m、方位差 0.02 rad、实际相距 6 cm）：")
        print(f"     方位角 {raw[0]:+.4f} / {raw[1]:+.4f} rad -> 相差 "
              f"{abs(raw[0] - raw[1]):.4f} rad（角度表示在这里断成两半）")
        print(f"     sin    {math.sin(raw[0]):+.4f} / {math.sin(raw[1]):+.4f} ｜ "
              f"cos    {math.cos(raw[0]):+.4f} / {math.cos(raw[1]):+.4f} ｜ "
              f"最大分量差 {max(abs(math.sin(raw[0]) - math.sin(raw[1])), abs(math.cos(raw[0]) - math.cos(raw[1]))):.4f}")
        print(f"     （附带一行：a={a:+.4f} 是 arctan2 复用取值，说明 ±π 两边本来就同一点）")

        # ---- 3. 200 组随机行人：和官方实现比 ----
        rng = np.random.default_rng(RNG_SEED)
        e_d = e_p = e_c = 0.0
        for _ in range(N_CASES):
            n = int(rng.integers(0, 6))
            pts = np.column_stack([pose[0] + rng.uniform(-6, 6, n),
                                   pose[1] + rng.uniform(-6, 6, n)])
            c1, d1, p1 = ped_features(pts if n else None, state)
            r1 = PedFeatures.from_peds(pts if n else None, state)
            e_c = max(e_c, abs(c1 - r1.count))
            e_d = max(e_d, abs(d1 - r1.dist))
            e_p = max(e_p, abs(wrap_angle(p1 - r1.bearing)))
        print(f"  3. {N_CASES} 组随机行人（0..5 个/组）：count 差 {e_c:.0f}、"
              f"dist 差 {e_d:.2e} m、bearing 差 {e_p:.2e} rad")

        # ---- 4. 与 ObservationBuilder 的 119..121 对拍 ----
        ranges = lidar.scan(spec.grid, pose, rng=np.random.default_rng(RNG_SEED + 1))
        builder = ObservationBuilder()
        builder.reset(ranges)
        obs = builder.build(state, spec.goal, np.zeros(2), ranges, peds=peds)
        got = np.asarray(obs[OBS_IDX_PED_COUNT:OBS_IDX_PED_BEARING + 2])
        mine = ped_to_obs(peds, state)
        print(f"  4. 观测 {OBS_IDX_PED_COUNT}..{OBS_IDX_PED_BEARING + 1}："
              f"官方 {np.array2string(got, precision=6)} ｜ 我 {np.array2string(mine, precision=6)}")
        print(f"     最大差 {np.abs(got - mine).max():.2e}（阈值 {TOL_OBS:g}）")

        ok = (e_c == 0 and e_d <= TOL_FEAT and e_p <= TOL_FEAT
              and float(np.abs(got - mine).max()) <= TOL_OBS
              and abs(dist - ref.dist) <= TOL_FEAT and abs(psi - ref.bearing) <= TOL_FEAT)
    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        print("  提示：argmin(hypot) 找最近的 -> wrap_angle(atan2 - θ) -> sin/cos 两格")
        return 1

    print("-" * 78)
    print(f"  判据：特征误差 ≤ {TOL_FEAT:g}、观测三格误差 ≤ {TOL_OBS:g}、±π 两侧的 sin/cos 必须接近")
    print("  结论：" + ("[PASS] 行人特征与官方实现一致，方位用 sin/cos 抹掉了 ±π 接缝"
                       if ok else "[FAIL] 有检查未通过"))
    print(" SELF CHECK（答案写在这里，别只写「是」）")
    print("  1. 为什么存 sin/cos 而不是「角度 / π」？只做 wrap 为什么不够？")
    print("  2. 没有行人时为什么返回 (0, 8.0, 0.0) 而不是 (0, 0, 0)？两种写法各教会策略什么？")
    print("  3. 只用「最近的那个」行人，会漏掉什么场景？代价换来了什么？")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
