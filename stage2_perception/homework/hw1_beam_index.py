"""
============================================================================
阶段 2 · 作业 1：角度 ↔ 光束下标，1° 一束，正后是第 0 束
============================================================================

目标
----
激光雷达给你的是 360 个距离，**不是角度**。想知道「正左方 3 米处有没有
东西」，你要先会算「正左方是第几束」。这一步换算错了，整张观测图就会
整体转一个角度 —— 而这种 bug 在训练曲线上表现为「策略总是贴着右边墙走」，
你会去查奖励函数，查两天。

这道题要你手写双向换算，并用 1000 个随机角证明往返误差不超过 1 束。

原理
----
    光束角度（机体系，逆时针为正，-pi .. pi）：

        angle(i) = -pi + i * 2pi / n_beams          i = 0 .. n_beams-1

    所以 i = 0 是正后方（-180°），i = n_beams/2 是正前方（0°），
    末束是 +179°。-pi 与 +pi 是同一个方向，本项目的约定是
    **(-pi, pi]**：-pi 被搬成 +pi，再由取模落回第 0 束。

    反算（角度 -> 下标）：

        k = round((wrap(angle) + pi) / (2pi / n_beams))  mod n_beams

    round 之后每束的覆盖范围是「±半束」，所以往返误差的上界是半束
    （0.5°），判据放宽到 1 束是为了容忍 ±pi 边界上的取整。

运行
----
    python stage2_perception/homework/hw1_beam_index.py

产出
----
    终端：360 个下标与 lidar.beam_angles() 的最大差、4 个关键方向、
          1000 个随机角的往返误差（度 / 束）、4 个真实光束的单束对拍、
          ±pi 边界表、判据与结论
============================================================================
"""
from __future__ import annotations

import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]   # homework 是两级
sys.path.insert(0, str(ROOT))

import numpy as np

from stage0_env.config import LIDAR_BEAMS
from stage0_env.kinematics import wrap_angle
from stage1_maps.mapgen import make_map
from stage2_perception import lidar

#: 真实光束对照用的地图。和阶段 2 验收脚本同一张（seed=2100, medium）。
SEED = 2100
DIFFICULTY = "medium"
#: 往返测试的随机角个数。1000 个足够覆盖 1° 的格子 1000 次。
N_RANDOM = 1000
#: 随机角种子。作业也要可复现，否则「我这里是 0.5°」没法讨论。
RNG_SEED = 3
#: 逐束详细打印的 4 个方向（度）：正前 / 左前 30° / 正后 / 右后 45°。
DEMO_ANGLES_DEG = (0.0, 30.0, 180.0, -135.0)
#: 判据：往返误差不超过 1 束（1 束 = 360/360 = 1.000°）。
TOL_BEAMS = 1.0


def angle_to_index(angle: float, n_beams: int = LIDAR_BEAMS) -> int:
    """机体系角度（弧度）-> 光束下标 ``0 .. n_beams-1``。

    步骤提示：
        1. 先用 ``wrap_angle`` 把角度归一化到 ``(-pi, pi]``。不要自己写
           ``%``：真源在 ``-pi`` 处返回 ``+pi``，这半束的差别会让正后方
           落到最后一束而不是第 0 束。
        2. 加上 ``pi`` 平移成 ``[0, 2pi)``，除以角间隔（``2pi/n_beams``），
           再 ``round`` 到最近整数。用 ``round`` 而不是 ``int``：``int``
           是向下取整，会让每一束整体偏半束（系统性偏差，不是随机误差）。
        3. 最后对 ``n_beams`` 取模，把 ``+pi`` 那一端（算出来等于 n_beams）
           收回第 0 束。

    自检：``angle_to_index(0.0)`` 应该是 180（正前），``angle_to_index(-pi)``
    应该是 0（正后）。
    """
    raise NotImplementedError("请先实现 angle_to_index()")


def index_to_angle(index: int, n_beams: int = LIDAR_BEAMS) -> float:
    """光束下标 -> 机体系角度（弧度），与 :func:`lidar.beam_angles` 逐位一致。

    步骤提示：
        1. 先 ``index % n_beams``，允许调用方传 -1 表示「最后一束」。
        2. 公式就是 ``-pi + i * 2pi/n``，别写成 ``i * 2pi/n - pi/n``
           （那是把「束心」写成了「束的左边界」）。

    自检：``index_to_angle(0)`` 应该是 -3.141592653589793，``index_to_angle(180)``
    应该是 0.0（浮点上是 2.4e-16 还是 0.0 取决于求值顺序，都算对）。
    """
    raise NotImplementedError("请先实现 index_to_angle()")


def range_at_angle(ranges: np.ndarray, angle: float) -> float:
    """从一帧扫描里取「某个方向」的距离（米）。

    步骤提示：
        1. 用 ``angle_to_index`` 换成下标，直接索引。
        2. 不要在这个函数里做插值 —— 激光是离散的，插值会造出一个
           原始数据里不存在的距离，后面和 ``scan_static(angles=...)``
           对拍时你会以为是下标算错了。

    自检：``range_at_angle(r, 0.0)`` 必须等于 ``r[LIDAR_BEAMS // 2]``。
    """
    raise NotImplementedError("请先实现 range_at_angle()")


def main() -> int:
    print("=" * 78)
    print(" 作业 1：角度 ↔ 光束下标，1° 一束，正后是第 0 束")
    print("=" * 78)
    step_deg = 360.0 / LIDAR_BEAMS
    try:
        # ---- 1. 360 个下标逐一对拍 lidar.beam_angles() ----
        ref = lidar.beam_angles()
        err_rad = max(abs(index_to_angle(i) - float(ref[i])) for i in range(LIDAR_BEAMS))
        print(f"  1. 360 个下标 -> 角度，与 lidar.beam_angles() 最大差 {err_rad:.1e} rad")
        print(f"     角间隔 {step_deg:.3f}°，首束 {math.degrees(index_to_angle(0)):+.1f}°、"
              f"中束 {math.degrees(index_to_angle(LIDAR_BEAMS // 2)):+.1f}°、末束 "
              f"{math.degrees(index_to_angle(LIDAR_BEAMS - 1)):+.1f}°")

        # ---- 2. 四个关键方向：下标 <-> 角度 双向 ----
        print("  2. 四个关键方向")
        for name, deg in (("正前", 0.0), ("正左", 90.0), ("正后", 180.0), ("正右", -90.0)):
            idx = angle_to_index(math.radians(deg))
            back = math.degrees(index_to_angle(idx))
            print(f"     {name} {deg:+6.1f}° -> 第 {idx:3d} 束 -> 回算 {back:+7.3f}°")

        # ---- 3. 1000 个随机角的往返 ----
        rng = np.random.default_rng(RNG_SEED)
        angs = rng.uniform(-math.pi, math.pi, size=N_RANDOM)
        worst_deg = 0.0
        n_over = 0
        n_idx_bad = 0
        for a in angs:
            k = angle_to_index(float(a))
            back = index_to_angle(k)
            d = abs(float(wrap_angle(back - float(a))))
            worst_deg = max(worst_deg, math.degrees(d))
            n_over += int(math.degrees(d) / step_deg > TOL_BEAMS)
            n_idx_bad += int(angle_to_index(back) != k)
        print(f"  3. {N_RANDOM} 个随机角往返：最大误差 {worst_deg:.4f}° = "
              f"{worst_deg / step_deg:.3f} 束（判据 ≤ {TOL_BEAMS:.3f} 束）")
        print(f"     超判据 {n_over} 个 ｜ 下标再往返不一致 {n_idx_bad} 个 ｜ "
              f"理论界 = 半束 = {0.5 * step_deg:.3f}°")

        # ---- 4. 真实扫描：range_at_angle 与单束 scan_static 对拍 ----
        spec = make_map(SEED, DIFFICULTY)
        grid = spec.grid
        pose = (spec.start[0], spec.start[1], spec.start_yaw)
        ranges = lidar.scan_static(grid, pose)
        print(f"  4. 真实扫描（{DIFFICULTY}, seed={SEED}, 起点 "
              f"({pose[0]:.2f}, {pose[1]:.2f}), yaw {math.degrees(pose[2]):+.1f}°）")
        worst_single = 0.0
        for deg in DEMO_ANGLES_DEG:
            a = math.radians(deg)
            k = int(np.argmin(np.abs(wrap_angle(ref - a))))     # 暴力找最近束
            exact = float(ranges[k])
            mine = range_at_angle(ranges, a)
            one = float(lidar.scan_static(grid, pose, angles=np.array([a]))[0])
            worst_single = max(worst_single, abs(mine - exact))
            print(f"     {deg:+7.1f}° -> 第 {angle_to_index(a):3d} 束  "
                  f"range_at_angle {mine:6.3f} m  暴力 argmin {exact:6.3f} m  "
                  f"差 {abs(mine - exact):.1e} m ｜ 单束重扫 {one:6.3f} m（差 {abs(mine - one):.1e}）")

        # ---- 5. ±pi 边界：同一个方向，两个名字 ----
        k_neg = angle_to_index(-math.pi)
        k_pos = angle_to_index(math.pi)
        print(f"  5. 边界：angle_to_index(-pi) = {k_neg}，angle_to_index(+pi) = {k_pos}"
              f" ｜ 同一束={k_neg == k_pos}")

        ok = (
            err_rad <= 1e-12
            and n_over == 0
            and n_idx_bad == 0
            and worst_single <= 1e-12
            and k_neg == 0
            and k_pos == 0
        )
    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        print("  提示：angle_to_index 用 wrap_angle + round + 取模；"
              "index_to_angle 就是 -pi + i*2pi/n")
        return 1

    print("-" * 78)
    print(f"  判据：往返最大误差 ≤ {TOL_BEAMS:.3f} 束（实测 {worst_deg / step_deg:.3f} 束）、"
          f"下标往返不一致 0 个、与暴力 argmin 逐位一致（{worst_single:.0e} m）、±pi 都落第 0 束")
    print(f"  结论：{'[PASS] 360 束的角度-下标换算与真源一致' if ok else '[FAIL] 有检查未通过'}")
    print(" SELF CHECK（答案写在这里，别只写「是」）")
    print("  1. 为什么第 0 束是正后方，而不是正前方？这个约定和 ROS 的哪条一致？")
    print("  2. 1000 个随机角的最大误差为什么不超过半束？什么情况下会整整差 1 束？")
    print("  3. 如果 n_beams 改成 361（角间隔不再是整 1°），angle_to_index 还要改哪里？")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
