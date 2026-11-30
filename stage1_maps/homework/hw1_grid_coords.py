"""
============================================================================
阶段 1 · 作业 1：世界 ↔ 栅格，误差不许超过半格
============================================================================

目标
----
后面 11 个阶段里，每一次「这个点能不能走」「这个格子在哪」都要过这两个
函数。它们只有两行，但错了就是 2.5 厘米的系统偏差 —— 而「离墙 0.25 米
算不算撞」这种判据，2.5 厘米就是 10%。

这道题要你手写一遍，并且**用数字证明**：往返误差的上界是半个格子，
不是一格；以及「格心」与「格角」这两种约定差在哪里。

原理
----
    世界 -> 格下标（向下取整，格子是左闭右开区间）：

        ix = floor((x - origin_x) / res)
        iy = floor((y - origin_y) / res)

    格下标 -> 格心世界坐标（+0.5 是格心，不是格角）：

        x = origin_x + (ix + 0.5) * res
        y = origin_y + (iy + 0.5) * res

    往返误差的上界：格心到格内任意一点的距离 <= 半格对角线，
    沿单轴看则 <= res/2 = 25 mm。所以「最大误差 24.996 mm」不是巧合，
    是这条上界被 2000 个点逼近到了。

运行
----
    python stage1_maps/homework/hw1_grid_coords.py

产出
----
    终端：2000 个随机点的往返误差（最大/平均/超标数）、5 个边界点、
          与 GridMap 的对拍结果、「格角约定」和「int() 截断」两种错法的代价
============================================================================
"""
from __future__ import annotations

import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]   # homework 是两级
sys.path.insert(0, str(ROOT))

import numpy as np

from stage0_env.config import GRID_RES
from stage1_maps.grid import GridMap

#: 对拍用的随机点个数。2000 个足以把 24.999 mm 逼出来。
N_POINTS = 2000
#: 随机点种子。作业也要可复现，否则「我这里是 24.9」没法讨论。
SEED = 0
#: 判据：半格（毫米）。
TOL_MM = 0.5 * GRID_RES * 1000.0
#: 边界点：地图四角、越界一点点、正好落在格线上。
EDGE_CASES: tuple[tuple[float, float], ...] = (
    (0.0, 0.0),
    (0.999, 0.999),
    (19.999, 19.999),
    (20.0, 20.0),
    (-0.001, -0.001),
)


def world_to_cell(
    x: float,
    y: float,
    res: float = GRID_RES,
    origin: tuple[float, float] = (0.0, 0.0),
) -> tuple[int, int]:
    """世界坐标 -> 格下标 ``(ix, iy)``。越界不报错，返回负数或 >= n 的下标。

    步骤提示：
        1. 先减 origin，再除 res —— 顺序反了在 origin=(0,0) 时看不出错，
           换一张原点不在 0 的地图就会整体偏移。
        2. 用 ``math.floor`` 而不是 ``int``：``int(-0.02) == 0``，
           而 ``floor(-0.02) == -1``。地图外左边的点必须落在 -1 号格，
           否则会被当成「左下角那一格」，而那一格是外墙。

    自检：``world_to_cell(0.05, 0.0)`` 应该返回 ``(1, 0)`` —— 格线属于右边那格。
    """
    raise NotImplementedError("请先实现 world_to_cell()")


def cell_to_world(
    ix: int,
    iy: int,
    res: float = GRID_RES,
    origin: tuple[float, float] = (0.0, 0.0),
) -> tuple[float, float]:
    """格下标 -> 格心世界坐标 ``(x, y)``。

    步骤提示：
        1. 加 0.5 再乘 res。忘了 +0.5 就是「格角约定」，系统偏差半格。
        2. 顺序：先乘再加 origin。

    自检：``cell_to_world(0, 0)`` 应该返回 ``(0.025, 0.025)``。
    """
    raise NotImplementedError("请先实现 cell_to_world()")


def main() -> int:
    print("=" * 78)
    print(" 作业 1：世界 ↔ 栅格，误差不许超过半格")
    print("=" * 78)
    try:
        # ---- 1. 2000 个随机点的往返误差 ----
        rng = np.random.default_rng(SEED)
        pts = rng.uniform(0.0, 20.0, size=(N_POINTS, 2))
        err_mm = np.empty(N_POINTS, dtype=np.float64)
        for k, (x, y) in enumerate(pts):
            ix, iy = world_to_cell(float(x), float(y))
            wx, wy = cell_to_world(ix, iy)
            err_mm[k] = max(abs(wx - x), abs(wy - y)) * 1000.0
        n_bad = int(np.sum(err_mm > TOL_MM + 1e-9))
        print(f"  1. {N_POINTS} 个随机点，往返误差 最大 {err_mm.max():.3f} mm / "
              f"平均 {err_mm.mean():.3f} mm")
        print(f"     判据：最大误差 <= 半格 {TOL_MM:.1f} mm ｜ 超标 {n_bad} 个 ｜ "
              f"{'[PASS]' if n_bad == 0 else '[FAIL]'}")

        # ---- 2. 与 GridMap 对拍（两条独立实现必须给同一答案）----
        grid = GridMap.empty()
        mismatch = 0
        for x, y in pts[:200]:
            mine = world_to_cell(float(x), float(y))
            ref = grid.cell_of(float(x), float(y))
            mismatch += int(mine != ref)
        print(f"  2. 与 GridMap.cell_of 对拍 200 个点：不一致 {mismatch} 个 ｜ "
              f"{'[PASS]' if mismatch == 0 else '[FAIL]'}")

        # ---- 3. 边界点：格线、地图内最后一格、越界 ----
        print("  3. 边界点（x, y）-> (ix, iy) -> 格心（x, y）")
        for x, y in EDGE_CASES:
            ix, iy = world_to_cell(x, y)
            wx, wy = cell_to_world(ix, iy)
            inside = grid.in_bounds(ix, iy)
            print(f"     ({x:7.3f}, {y:7.3f}) -> ({ix:4d}, {iy:4d}) -> "
                  f"({wx:7.3f}, {wy:7.3f})  在地图内={inside}")

        # ---- 4. 错法 A：格角约定（cell_to_world 忘了 +0.5）----
        err_corner = 0.0
        for x, y in pts:
            ix, iy = world_to_cell(float(x), float(y))
            wx, wy = ix * GRID_RES, iy * GRID_RES
            err_corner = max(err_corner, abs(wx - x), abs(wy - y))
        print(f"  4. 错法 A（写成 ix*res，格角）：最大误差 {err_corner*1000:.3f} mm ｜ "
              f"判据 {'不' if err_corner * 1000 > TOL_MM else ''}通过")

        # ---- 5. 错法 B：int() 截断，在负坐标上把「地图外」判成「左下角」----
        print("  5. 错法 B（用 int 代替 floor）在负坐标上的表现：")
        for x in (-0.001, -0.05, -0.11):
            print(f"     x={x:6.3f}  int(x/res)={int(x / GRID_RES):3d}   "
                  f"floor(x/res)={math.floor(x / GRID_RES):3d}")

        ok = n_bad == 0 and mismatch == 0
    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        print("  提示：world_to_cell 用 math.floor；cell_to_world 别忘 +0.5")
        return 1

    print("-" * 78)
    print(" SELF CHECK（答案写在这里，别只写「是」）")
    print("  1. 往返误差的上界为什么是半格，而不是一格？用一句话证明。")
    print("  2. 如果 cell_to_world 写成 ix*res，最大误差变成多少毫米？为什么它一定超标？")
    print("  3. x=20.0 时 world_to_cell 返回什么？这算 bug 还是「调用方的责任」？")
    print(f" 判据：最大误差 <= {TOL_MM:.1f} mm 且对拍不一致 == 0")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
