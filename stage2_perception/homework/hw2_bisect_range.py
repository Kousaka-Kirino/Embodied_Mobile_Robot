"""
============================================================================
阶段 2 · 作业 2：给定「这一点在障碍里吗」，二分 12 次量出一束的距离
============================================================================

目标
----
``lidar.scan_static`` 里最关键的一步是最后那段 **在 [prev_t, t] 上二分 5 次**：
它把距离从「2 厘米步长的落脚点」压回格子边界。这道题要你自己写一遍二分，
只用一个谓词「这一点在障碍里吗」，完全不碰距离场，再和 ``scan_static`` 对拍。
对拍会露出两件事：批量扫描差 1.1 厘米且方向固定（第 4 段解释）；单束只差 0.03 厘米。

原理
----
    距离 = 沿光线第一个「障碍格」的入口：t* = min{ t : cell(p0+t*d) 是障碍格 }

    二分要先有合法括起来（lo 自由、hi 障碍）。方房间 8 米外已经出墙、墙外又是
    空地，所以 8 米本身是自由格、不能当 hi —— 必须先粗扫找第一个 blocked：

        bracket = [lo + (hi-lo)*(k-1)/n, lo + (hi-lo)*k/n]

    n=64 时括起来宽 12.3 cm，二分 12 次 = 30 um，剩下那 1 厘米不是二分造成的。

运行
----
    python stage2_perception/homework/hw2_bisect_range.py

产出
----
    终端：4 个方向的括起来 / 二分值 / scan_static / 解析值；360 束统计；判据与结论
============================================================================
"""
from __future__ import annotations

import math
import pathlib
import sys
from typing import Callable

ROOT = pathlib.Path(__file__).resolve().parents[2]   # homework 是两级
sys.path.insert(0, str(ROOT))

import numpy as np

from stage0_env.config import (
    GRID_RES, LIDAR_BEAMS, LIDAR_R_MAX, LIDAR_R_MIN, SEM_EMPTY, SEM_WALL, WALL_THICKNESS,
)
from stage1_maps.grid import GridMap
from stage2_perception import lidar

#: 方房间：车心到四面墙内侧的距离（米），与验收脚本同一个房间，便于对数字。
ROOM_INNER = 3.3
N_MARCH = 64          # 粗扫等分：7.9/64 = 12.3 cm，必须小于墙厚 0.20 m
N_ITER = 12           # 二分次数：把括起来压细 4096 倍
DEMO_ANGLES_DEG = (0.0, 30.0, 180.0, -135.0)   # 逐束详细打印的方向
TOL_CM = 2.0          # 与 scan_static 的差 ≤ 2 cm（2 厘米步长能残留的最大值）


def box_room(
    inner: float = ROOM_INNER, size: float = 20.0, thick: float = WALL_THICKNESS
) -> tuple[GridMap, tuple[float, float, float]]:
    """一间正方形房间，车在中心、车头朝 +x。返回 ``(grid, pose)``。

    给定的辅助函数：只把四面墙填成 ``SEM_WALL``。``inner`` 是车心到墙**内侧**
    的距离，也就是射线要走的距离。
    """
    n = int(round(size / GRID_RES))
    free = np.ones((n, n), dtype=bool)
    c = size / 2.0
    x0, x1, y0, y1 = c - inner, c + inner, c - inner, c + inner
    for ax, ay, bx, by in (
        (x0 - thick, y0 - thick, x0, y1 + thick),
        (x1, y0 - thick, x1 + thick, y1 + thick),
        (x0 - thick, y0 - thick, x1 + thick, y0),
        (x0 - thick, y1, x1 + thick, y1 + thick),
    ):
        ix0, ix1 = max(int(round(ax / GRID_RES)), 0), int(round(bx / GRID_RES))
        iy0, iy1 = max(int(round(ay / GRID_RES)), 0), int(round(by / GRID_RES))
        free[iy0:iy1, ix0:ix1] = False
    kind = np.where(free, SEM_EMPTY, SEM_WALL).astype(np.uint8)
    return GridMap(free=free, kind=kind), (c, c, 0.0)


def is_obstacle(grid: GridMap, x: float, y: float) -> bool:
    """点 ``(x, y)`` 在障碍里吗？**地图外也算障碍**。

    步骤提示：用 ``grid.is_free_xy(x, y)``，不要自己 ``floor(x/res)`` 再索引 ——
    越界索引在 numpy 里不报错，会从对面绕回来（``-1`` 是最后一列），于是
    「墙外」被读成「另一侧的墙」。返回值记得取反（自由格的 is_free 是 True）。
    """
    raise NotImplementedError("请先实现 is_obstacle()")


def find_bracket(
    blocked: Callable[[float], bool],
    lo: float = LIDAR_R_MIN,
    hi: float = LIDAR_R_MAX,
    n_march: int = N_MARCH,
) -> tuple[float, float] | None:
    """粗扫一遍，找到第一个「前一点自由、这一点障碍」的区间。

    步骤提示：从 ``lo`` 出发按 ``(hi-lo)/n_march`` 往外走，**记住上一个点的
    t**；第 k 个点第一次 ``blocked`` 时返回 ``(上一个 t, 当前 t)``。走到 ``hi``
    都没撞上就返回 ``None``（这束没回波），别让调用方去猜默认值。也不要从
    ``k=0`` 开始判：``lo`` 本身应该已经是自由格。
    自检：方房间里返回的两个数之差应该正好是 12.3 cm 左右。
    """
    raise NotImplementedError("请先实现 find_bracket()")


def bisect_range(
    blocked: Callable[[float], bool],
    bracket: tuple[float, float],
    n_iter: int = N_ITER,
) -> tuple[float, int]:
    """在括起来里二分 ``n_iter`` 次，返回 ``(距离中点, 谓词调用次数)``。

    步骤提示：``lo`` 一直是自由、``hi`` 一直是障碍；每次取中点，``blocked(mid)``
    为真就把 ``hi`` 挪到 mid，否则把 ``lo`` 挪到 mid。调用次数用局部变量数，
    **不要**用全局计数器 —— 第 3 段会用闭包自己数一遍来交叉验证。返回
    ``0.5 * (lo + hi)`` 而不是 ``lo``：后者永远是自由侧，偏近半格。
    """
    raise NotImplementedError("请先实现 bisect_range()")


def angle_index(angle: float, n_beams: int = LIDAR_BEAMS) -> int:
    """角度 -> 光束下标（给定的辅助函数，就是作业 1 的答案）。"""
    return int(round(math.degrees(angle) + 180.0)) % n_beams


def main() -> int:
    print("=" * 78)
    print(" 作业 2：给定「这一点在障碍里吗」，二分 12 次量出一束的距离")
    print("=" * 78)
    try:
        grid, pose = box_room()
        x0, y0, th = pose
        r_static = lidar.scan_static(grid, pose)
        w = (LIDAR_R_MAX - LIDAR_R_MIN) / N_MARCH
        print(f"  0. 场景：{ROOM_INNER:.1f} m 方房间、{GRID_RES * 100:.0f} cm 格子；粗扫 "
              f"{N_MARCH} 格 -> 括起来 {w * 100:.2f} cm，{N_ITER} 次二分 -> "
              f"{w / 2 ** N_ITER * 1e6:.1f} um")

        # ---- 1. 360 束各跑一遍，顺手记下括起来与调用次数 ----
        t_all = np.full(LIDAR_BEAMS, np.nan)
        lo_all = np.zeros(LIDAR_BEAMS)
        hi_all = np.zeros(LIDAR_BEAMS)
        n_seen: set[int] = set()
        for i in range(LIDAR_BEAMS):
            a = -math.pi + i * 2.0 * math.pi / LIDAR_BEAMS

            def blocked(t: float, a: float = a) -> bool:
                return is_obstacle(grid, x0 + math.cos(th + a) * t, y0 + math.sin(th + a) * t)

            bracket = find_bracket(blocked)
            if bracket is None:
                continue
            lo_all[i], hi_all[i] = bracket
            t_all[i], n_calls = bisect_range(blocked, bracket)
            n_seen.add(n_calls)

        errs = t_all - r_static
        n_over = int((np.abs(errs) * 100.0 > TOL_CM).sum())
        print(f"  1. 360 束：误差 最大 {np.nanmax(np.abs(errs)) * 100:.2f} cm / "
              f"平均 {np.nanmean(errs) * 100:+.2f} cm（负 = 我比 scan_static 近）")
        print(f"     超 {TOL_CM:.0f} cm 的 {n_over} 束 ｜ 没括起来的 "
              f"{int(np.isnan(t_all).sum())} 束 ｜ 二分调用次数 {sorted(n_seen)}")

        # ---- 2. 四个方向逐束 ----
        print("  2. 逐束（解析值 = 3.3 / max(|cos|,|sin|)，这四个方向的墙都跟车身平行）")
        print("      角度   括起来(m)          二分(m)   scan_static   解析(m)  误差(cm)")
        for deg in DEMO_ANGLES_DEG:
            i = angle_index(math.radians(deg))
            truth = ROOM_INNER / max(abs(math.cos(math.radians(deg))),
                                     abs(math.sin(math.radians(deg))))
            print(f"   {deg:+7.1f}°  [{lo_all[i]:.3f}, {hi_all[i]:.3f}]   {t_all[i]:7.4f}"
                  f"     {r_static[i]:6.4f}     {truth:6.4f}"
                  f"   {(t_all[i] - r_static[i]) * 100:+6.2f}")

        # ---- 3. 交叉验证调用次数：闭包自己数一遍 ----
        counter = {"n": 0}

        def blocked_counted(t: float) -> bool:
            counter["n"] += 1
            return is_obstacle(grid, x0 + t, y0)

        bracket = find_bracket(blocked_counted)
        t_front, n_ret = bisect_range(blocked_counted, bracket)
        n_march = counter["n"] - n_ret
        print(f"  3. 闭包计数：粗扫 {n_march} 次 + 二分 {n_ret} 次 = {counter['n']} 次谓词调用，"
              f"返回值说二分用了 {n_ret} 次")

        # ---- 4. 同一束：批量扫描与单束扫描差多少 ----
        i0 = angle_index(0.0)
        one = float(lidar.scan_static(grid, pose, angles=np.array([0.0]))[0])
        print(f"  4. 正前方：二分 {t_front:.4f} m ｜ 批量 scan_static {r_static[i0]:.4f} m ｜ "
              f"单束 scan_static {one:.4f} m ｜ 解析 {ROOM_INNER:.4f} m")
        print(f"     批量差 {abs(r_static[i0] - t_front) * 100:.2f} cm、单束差 "
              f"{abs(one - t_front) * 100:.2f} cm")
        print("     原因：批量版里 prev_t 对所有光束一起推进，先命中的束下一轮就被覆盖成 t，"
              "二分括起来退化成 [t, t]")

        ok = (
            np.nanmax(np.abs(errs)) * 100.0 <= TOL_CM
            and n_over == 0
            and n_seen == {N_ITER}
            and n_ret == N_ITER
        )
    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        print("  提示：is_obstacle 用 not grid.is_free_xy；find_bracket 记住上一个 t；"
              "二分每次只挪一侧")
        return 1

    print("-" * 78)
    print(f"  判据：360 束与 scan_static 最大差 ≤ {TOL_CM:.1f} cm、每束二分调用次数 = {N_ITER}")
    print("  结论：" + ("[PASS] 手写二分落在格子边界上" if ok else "[FAIL] 有检查未通过"))
    print(" SELF CHECK（答案写在这里，别只写「是」）")
    print("  1. 为什么二分之前必须先粗扫？直接拿 [0.1, 8.0] 当括起来会错在哪？")
    print("  2. 12 次二分把括起来压到 30 um，为什么最终误差还有 1.95 cm？")
    print("  3. 如果粗扫步长取 30 cm（大于墙厚 20 cm），最坏会发生什么？")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
