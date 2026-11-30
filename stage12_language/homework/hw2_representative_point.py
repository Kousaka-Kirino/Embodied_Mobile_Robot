"""
============================================================================
阶段 12 · 作业 2：代表点为什么不是象限中心（★★☆）
============================================================================

目标
----
`zones.py` 拿「离质心最近的可通行格」当区域代表点，而不是直接用质心。
这道题把两种取法摆在一起，用两张地图回答同一个问题：

    **直接取质心，会不会把目标指到墙里？**

- 地图 #2001：四块的质心恰好都落在空地上 —— 看起来「质心就够了」；
- 地图 #2003：卧室的质心落在墙里（净空 0.000 m），
  代表点却在它 0.300 m 外，净空 0.250 m。

这正是「2×2 规则划分」的代价：房间形状不规则、家具偏在一侧时，
面积重心不等于「能站人的地方」。

原理
----
    cells     = {(ix, iy) | traversable[iy, ix] 且 (ix, iy) ∈ q}
    centroid  = (mean(ix), mean(iy))            —— 单位是格，可以是小数
    rep       = argmin_{(ix,iy) ∈ cells} (ix − centroid.x)² + (iy − centroid.y)²
    world     = origin + (格 + 0.5) × res

    代表点一定在 cells 里，所以一定落在可通行格上 —— 这是它和质心的唯一区别，
    也是它值得多写五行的原因。

运行
----
    python stage12_language/homework/hw2_representative_point.py

产出
----
    终端 1) #2001 四块各两行：质心 / 净空 / 在墙里？  代表点 / 净空 / 两点差
         2) #2003 卧室的三行对照（质心在墙里）
         3) 三行 SELF CHECK + 一行 [PASS]/[FAIL]；没实现时退出码 1
============================================================================
"""
from __future__ import annotations

import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]  # homework 是两级
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from stage0_env.config import LINE_WIDTH, ROBOT_RADIUS
from stage1_maps.grid import GridMap
from stage1_maps.mapgen import make_map
from stage12_language.zones import ZONE_SPECS

# ==== 1. 常量 ====

#: 主图：与 verify_stage12.py 同一张
SEED = 2001

#: 对照图：这张图上「卧室」的质心正好被一段家具墙吞掉
HARD_SEED = 2003

DIFFICULTY = "easy"
STYLE = "rooms"

#: 只看「卧室」这一块
ZONE_NAME = "卧室"

ZONE_NAMES: tuple[str, ...] = tuple(spec[0] for spec in ZONE_SPECS)


# ==== 2. 给定的小工具 ====


def traversable(grid: GridMap) -> np.ndarray:
    """可通行掩码（作业 1 里你自己写过一遍）：净空 ≥ 车半径记 True。"""
    return grid.dist >= ROBOT_RADIUS


def quadrant_bounds(grid: GridMap) -> list[tuple[int, int, int, int]]:
    """四块的格坐标范围 ``(x0, y0, x1, y1)``，顺序：左上、右上、左下、右下。"""
    mx, my = grid.nx // 2, grid.ny // 2
    return [(0, my, mx, grid.ny), (mx, my, grid.nx, grid.ny),
            (0, 0, mx, my), (mx, 0, grid.nx, my)]


# ==== 3. 待实现 ====


def free_cells(mask: np.ndarray, bounds: tuple[int, int, int, int]) -> np.ndarray:
    """这一块里所有可通行格的**全局**格坐标，形状 ``(N, 2)``，列序 ``(ix, iy)``。

    ``mask`` 按 ``[iy, ix]`` 索引，所以 `np.nonzero` 返回的是 ``(ys, xs)``，
    要倒过来堆，别忘了加回象限的偏移 ``x0``、``y0``。
    """
    raise NotImplementedError("请先实现 free_cells()")


def centroid(cells: np.ndarray) -> tuple[float, float]:
    """可通行格的质心，单位是「格」，可以是小数（不要取整）。

    这和 `zones.py` 里的写法一致：``xs.mean(), ys.mean()``。
    """
    raise NotImplementedError("请先实现 centroid()")


def nearest_cell(cells: np.ndarray, cx: float, cy: float) -> tuple[int, int]:
    """离 ``(cx, cy)`` 最近的可通行格，返回整数格坐标 ``(ix, iy)``。

    距离用平方比较就够（不用开根号）；距离相同时取先出现的那个，
    所以结果对 ``cells`` 的顺序敏感 —— 这里刚好给了一个确定性答案。
    """
    raise NotImplementedError("请先实现 nearest_cell()")


def cell_to_world(grid: GridMap, cell: tuple[float, float]) -> tuple[float, float]:
    """格坐标 → 世界坐标（格心）：``世界 = origin + (格 + 0.5) × res``。

    ``+0.5`` 不能省：格 ``(0, 0)`` 的中心是 ``(0.025, 0.025)``，不是 ``(0, 0)``。
    """
    raise NotImplementedError("请先实现 cell_to_world()")


# ==== 4. 主流程 ====


def _pair(grid: GridMap, cells: np.ndarray) -> tuple[tuple[float, float], tuple[float, float]]:
    """返回 ``(质心的世界坐标, 代表点的世界坐标)``。给定的小工具，不用改。"""
    cx, cy = centroid(cells)
    rx, ry = nearest_cell(cells, cx, cy)
    return cell_to_world(grid, (cx, cy)), cell_to_world(grid, (rx, ry))


def main() -> int:
    print("=" * LINE_WIDTH)
    print(" 作业 2：代表点为什么不是象限中心")
    print("=" * LINE_WIDTH)
    try:
        grid = make_map(SEED, DIFFICULTY, STYLE).grid
        mask = traversable(grid)
        print(f"\n 地图 #{SEED}（{DIFFICULTY} / {STYLE}）")
        max_gap = 0.0
        for name, (x0, y0, x1, y1) in zip(ZONE_NAMES, quadrant_bounds(grid)):
            cw, rw = _pair(grid, free_cells(mask, (x0, y0, x1, y1)))
            gap = math.hypot(rw[0] - cw[0], rw[1] - cw[1])
            max_gap = max(max_gap, gap)
            print(
                f" {name}  质心 ({cw[0]:>6.3f}, {cw[1]:>6.3f})"
                f"  净空 {grid.clearance(*cw):.3f} m"
                f"  在墙里：{'是' if not grid.is_free_xy(*cw) else '否'}"
            )
            print(
                f"       代表点 ({rw[0]:>6.3f}, {rw[1]:>6.3f})"
                f"  净空 {grid.clearance(*rw):.3f} m"
                f"  在墙里：{'是' if not grid.is_free_xy(*rw) else '否'}"
                f"  两点差 {gap:.3f} m"
            )

        g2 = make_map(HARD_SEED, DIFFICULTY, STYLE).grid
        m2 = traversable(g2)
        bi = ZONE_NAMES.index(ZONE_NAME)
        cw2, rw2 = _pair(g2, free_cells(m2, quadrant_bounds(g2)[bi]))
        gap2 = math.hypot(rw2[0] - cw2[0], rw2[1] - cw2[1])

        print(f"\n 地图 #{HARD_SEED}（同一套难度，家具位置不同）")
        print(
            f" {ZONE_NAME}  质心 ({cw2[0]:>6.3f}, {cw2[1]:>6.3f})"
            f"  净空 {g2.clearance(*cw2):.3f} m"
            f"  在墙里：{'是' if not g2.is_free_xy(*cw2) else '否'}"
        )
        print(
            f"       代表点 ({rw2[0]:>6.3f}, {rw2[1]:>6.3f})"
            f"  净空 {g2.clearance(*rw2):.3f} m"
            f"  在墙里：{'是' if not g2.is_free_xy(*rw2) else '否'}"
            f"  两点差 {gap2:.3f} m"
        )

        print("\n  SELF CHECK（答案写在这里，别只写「是」）")
        print("  " + "-" * 74)
        print(
            f"  1) #2001 上两种取法最大差 {max_gap:.3f} m，四个质心都在空地上。"
            f"那为什么还要多写五行？"
        )
        print(
            f"  2) #2003 的卧室质心在墙里，代表点离它 {gap2:.3f} m。"
            f"如果 TaskRunner 拿到的是质心坐标，它会怎么补救？代价是几格？"
        )
        print(
            f"  3) 代表点不是「象限中心」：{ZONE_NAME} 的代表点净空只有 "
            f"{g2.clearance(*rw2):.3f} m，是车半径 {ROBOT_RADIUS} m 的 "
            f"{g2.clearance(*rw2) / ROBOT_RADIUS:.1f} 倍。这说明房间的哪一部分在缩水？"
        )

        ok = (
            max_gap < 0.03
            and not g2.is_free_xy(*cw2)
            and g2.is_free_xy(*rw2)
            and g2.clearance(*rw2) >= ROBOT_RADIUS
            and abs(gap2 - 0.300) < 5e-3
        )
        print(
            f"\n  [{'PASS' if ok else 'FAIL'}] 判据：#2001 两点差 < 0.03 m；"
            f"#2003 质心在墙里、代表点在空地且净空 ≥ {ROBOT_RADIUS} m、"
            f"两点差 = 0.300 ± 0.002 m"
        )
        return 0 if ok else 1
    except NotImplementedError as exc:  # 唯一允许的 try/except
        print(f"\n 还没做完：{exc}")
        print(" 提示：`zones.py` 的 `zone_map()` 里就是这四步，对照着看；")
        print("       质心的单位是格，别在算距离时混进米。")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
