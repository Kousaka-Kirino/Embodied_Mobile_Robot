"""
============================================================================
阶段 1 · 作业 4：沿着路径找最窄的地方，并解释 2r + 0.1
============================================================================

目标
----
``mapgen`` 的第 5 条约束是「路径上每一处的通道宽度 >= 2r + 0.1 = 0.54 m」。
这句话里的 2r + 0.1 不是拍脑袋：它在两个地方同时出现，而且必须自洽。

这道题要你沿着 Dijkstra 求出的路径，把每一格的通道宽度算出来，找到最窄
那一处，然后用数字回答：**为什么阈值是 2r + 0.1，而不是 2r？**

原理
----
    距离场 d(c) 是格 c 的格心到最近障碍的距离。若一处通道宽 w，走中线
    的格子满足 d ≈ w/2，于是

        通道宽度 w(c) = 2 · d(c)

    整条路径的最窄处：

        w_min = min over c in path of 2 · d(c)

    生成器筛起终点时用的是 ``traversable(r + margin)``，``margin = 0.05``：

        d(c) >= r + 0.05   <=>   2·d(c) >= 2r + 0.10 = 0.54 m

    所以「2r+0.1」正好等于「掩码留 5 cm 余量」的两倍。0.05 m 又是一个
    格子的边长 —— 余量小于一格时，栅格化本身就能把 0.54 的通道抹成 0.44。

运行
----
    python stage1_maps/homework/hw4_narrowest_corridor.py

产出
----
    终端：easy/hard 两张图 × 两种掩码（留余量 / 不留）的路径长、
          最窄宽度、最窄处世界坐标、宽度 < 0.54 m 的格数、宽度分位数
============================================================================
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]   # homework 是两级
sys.path.insert(0, str(ROOT))

import numpy as np

from stage0_env.config import MAPGEN_MIN_CORRIDOR, ROBOT_RADIUS
from stage1_maps.graph import dijkstra
from stage1_maps.grid import GridMap
from stage1_maps.mapgen import CLEARANCE_MARGIN, make_map

#: 两张不同难度的图：easy 的通道 1.60 m，hard 的 0.80 m。
CASES: tuple[tuple[int, str], ...] = ((2000, "easy"), (2200, "hard"))
#: 判据：留余量的掩码上，最窄通道必须 >= MAPGEN_MIN_CORRIDOR = 0.54 m。
MIN_W = MAPGEN_MIN_CORRIDOR


def path_widths(grid: GridMap, path: list[tuple[int, int]]) -> np.ndarray:
    """沿路径逐格取 ``2 * grid.dist[iy, ix]``，返回米制宽度数组。

    步骤提示：
        1. ``grid.dist`` 是 (ny, nx) 的 float32，单位已经是米（源码里乘过 res）。
        2. 路径是 ``[(ix, iy), ...]``，注意下标顺序是 (iy, ix)，反了会取到
           转置后的位置 —— 400×400 方阵不会报错，只会给你一张错的曲线。
        3. 空路径要返回空数组，别让调用方炸在 min() 上。

    自检：路径只有一个格子且 ``clearance`` 是 0.3 m 时，返回 ``[0.6]``。
    """
    raise NotImplementedError("请先实现 path_widths()")


def narrowest(
    grid: GridMap, path: list[tuple[int, int]]
) -> tuple[float, tuple[int, int]]:
    """返回 ``(最窄宽度 m, 该格的格下标 (ix, iy))``；空路径返回 ``(0.0, (-1,-1))``。

    步骤提示：
        1. 先算 ``path_widths``，再用 ``np.argmin`` 拿到位置，索引回 path。
        2. 返回的是**格下标**，不是世界坐标 —— 打印时再调 ``grid.world_of``。

    自检：最窄处就是 2·dist 最小的那格；如果路径上所有格等宽，argmin 给第一个。
    """
    raise NotImplementedError("请先实现 narrowest()")


def main() -> int:
    print("=" * 78)
    print(" 作业 4：沿着路径找最窄的地方，并解释 2r + 0.1")
    print("=" * 78)
    print(f" 契约：r = {ROBOT_RADIUS} m，2r = {2*ROBOT_RADIUS:.2f} m，"
          f"2r + 0.1 = {MIN_W:.2f} m，余量 {CLEARANCE_MARGIN} m")
    try:
        ok_all = True
        for seed, difficulty in CASES:
            spec = make_map(seed, difficulty)
            grid = spec.grid
            s_cell = grid.cell_of(*spec.start)
            g_cell = grid.cell_of(*spec.goal)
            print(f"\n {difficulty} 图 seed={seed}（风格 {spec.style}，"
                  f"起终点直线 {spec.start_goal_dist:.2f} m）")
            print("   掩码阈值      路径长    最窄宽度   最窄处(世界)         "
                  "<0.54格数   p5     中位")
            for margin in (0.0, CLEARANCE_MARGIN):
                mask = grid.traversable(ROBOT_RADIUS, margin)
                length, path = dijkstra(mask, s_cell, g_cell, grid.res)
                widths = path_widths(grid, path)
                w_min, (ix, iy) = narrowest(grid, path)
                wx, wy = grid.world_of(ix, iy)
                n_narrow = int(np.sum(widths < MIN_W - 1e-9))
                print(f"   r+{margin:.2f}={ROBOT_RADIUS+margin:.2f}  {length:8.2f}m"
                      f"  {w_min:8.3f}m  ({wx:6.2f}, {wy:6.2f})  "
                      f"{n_narrow:8d}  {np.percentile(widths, 5):6.3f}m "
                      f"{np.median(widths):6.3f}m")
                if margin > 0:
                    ok = w_min >= MIN_W - 1e-9
                    ok_all = ok_all and ok
                    print(f"     判据（留余量掩码）最窄 >= {MIN_W:.2f} m ｜ "
                          f"{'[PASS]' if ok else '[FAIL]'}  （实测 {w_min:.3f} m，"
                          f"余量 {w_min - MIN_W:+.3f} m）")
        if not ok_all:
            return 1
    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        print("  提示：dist[iy, ix] 别忘了顺序；空路径要单独返回")
        return 1

    print("-" * 78)
    print(" SELF CHECK（答案写在这里，别只写「是」）")
    print("  1. 为什么阈值是 2r+0.1 而不是 2r？0.1 分到每边是多少个格？")
    print("  2. 「最窄宽度」是路径经过的那一格的值，它一定等于真实通道宽度吗？")
    print("  3. 如果只要求最窄 >= 2r，机器人贴着中线走还剩多少余量？够不够抑制定位误差？")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
