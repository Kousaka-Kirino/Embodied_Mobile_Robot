"""
============================================================================
阶段 11 · 作业 2：10214 个格子 → 19 个 Solid
============================================================================

目标
----
2D 地图里一格是一个 bool；搬进 Webots 时一格不能真的生成一个 Solid ——
2001_easy 有 10214 个占用格，一块一个节点就是 10214 个 Solid + 10214 个
Box，Webots 光建场景图就要几秒，渲染和物理都会拖慢。真实做法是先把格子
压成矩形：8944 个墙格 → 13 个矩形，1270 个家具格 → 6 个矩形。

这道题要求你实现 ``merge_rectangles(mask)``：先逐行压成连续段，再把
「端点完全相同的开放矩形」向下一行延伸。合并前后必须逐格验证覆盖率 ——
每个占用格恰好被盖 1 次，一个不多、一个不少。

原理
----
    第 y 行的连续段：  runs(y) = [(x0, x1), …]   # 左闭右开
    开放矩形表：      open = {(x0, x1): 起始行 y_start}

    对每一行 y、每个段 (x0, x1)：
        若 (x0, x1) 在 open 里        → 继续延伸，什么都不做
        否则                          → 新开一个，记 y_start = y
    对 open 里本行没出现的矩形：
        收口成 (x0, y_start, x1, y)，从 open 删除

    面积守恒：  Σ (x1−x0)·(y1−y0) == mask.sum()
    覆盖检查：  covered[y0:y1, x0:x1] += 1，要求 max == 1 且无漏格

运行
----
    python stage11_webots/homework/hw2_rect_merge.py

产出
----
    终端：墙 / 家具各自的格数、矩形数、面积、压缩比，最大覆盖率、漏格数，
          前三个墙矩形，以及一个人造 3×6 图形的合并结果
============================================================================
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]   # homework 是两级
sys.path.insert(0, str(ROOT))

import numpy as np

from stage1_maps.mapgen import make_map
from stage11_webots import scene as S


def row_runs(row: np.ndarray) -> list[tuple[int, int]]:
    """把一行 bool 压成左闭右开的连续段：``[F,T,T,F,T]`` → ``[(1,3),(4,5)]``。

    提示：从左到右扫一遍，记住「进入 True 的位置」和「离开 True 的位置」；
    行尾仍是 True 时要补一个 ``len(row)`` 收口，否则最后一段会丢。
    """
    raise NotImplementedError("请先实现 row_runs()")


def merge_rectangles(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    """把 bool 掩码压成矩形列表，每个矩形是 ``(x0, y0, x1, y1)``（左闭右开）。

    提示：维护一个 ``{(x0, x1): y_start}`` 的开放表；每行先算出本行的段，
    表里没有的段新开；表里有、本行没出现的段收口。行序遍历完再把剩下的
    全部收口。返回顺序不做要求，但同一份输入必须每次一样。
    """
    raise NotImplementedError("请先实现 merge_rectangles()")


def rect_area(rect: tuple[int, int, int, int]) -> int:
    """矩形的格数：``(x1−x0)·(y1−y0)``。"""
    x0, y0, x1, y1 = rect
    return (x1 - x0) * (y1 - y0)


def main() -> int:
    print("=" * 78)
    print(" 作业 2：10214 个格子 → 19 个 Solid")
    print("=" * 78)

    spec = make_map(2001, "easy")
    grid = spec.grid
    wall = grid.kind == 1
    furniture = grid.kind == 2
    n_cells = int(wall.sum() + furniture.sum())

    # 人造图形：3 行 × 6 列，两块「L 形」——上面一块跨两行，下面一块只跨一行
    small = np.zeros((3, 6), dtype=bool)
    small[0:2, 1:3] = True          # 左上 2×2
    small[1:3, 4:5] = True          # 右下 1×2

    try:
        rects_wall = merge_rectangles(wall)
        rects_furniture = merge_rectangles(furniture)
        rects_small = merge_rectangles(small)
    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        return 1

    # ---- 1) 墙与家具：格数、矩形数、面积、压缩比 ----
    area_wall = sum(rect_area(r) for r in rects_wall)
    area_furniture = sum(rect_area(r) for r in rects_furniture)
    n_rects = len(rects_wall) + len(rects_furniture)
    ratio = n_cells / max(1, n_rects)
    print()
    print(f" 1) 2001_easy：{grid.nx}×{grid.ny} 格，占地 {n_cells} 格")
    print(f"    墙  {int(wall.sum())} 格 → {len(rects_wall)} 个矩形，面积 {area_wall}")
    print(f"    家具 {int(furniture.sum())} 格 → {len(rects_furniture)} 个矩形，"
          f"面积 {area_furniture}")
    print(f"    合计 {n_cells} 格 → {n_rects} 个 Solid，压缩 {ratio:.1f} 倍")
    print(f"    （一格一块要 {n_cells} 个 Solid，Webots 建场景图会明显卡）")

    # ---- 2) 面积守恒：逐格覆盖，不许漏也不许多 ----
    covered = np.zeros(grid.kind.shape, dtype=np.int16)
    for x0, y0, x1, y1 in rects_wall + rects_furniture:
        covered[y0:y1, x0:x1] += 1
    max_cover = int(covered.max())
    missing = int((covered[wall | furniture] == 0).sum())
    extra = int((covered[~(wall | furniture)] > 0).sum())
    print()
    print(f" 2) 逐格覆盖：最大 {max_cover} 次，漏格 {missing}，多盖 {extra}")
    print(f"    前三个墙矩形 (x0,y0,x1,y1)：{rects_wall[:3]}")

    # ---- 3) 人造图形：验证「跨行合并」和「不同端点不合并」 ----
    small_area = sum(rect_area(r) for r in rects_small)
    print()
    print(f" 3) 人造 3×6 图形：{int(small.sum())} 格 → {len(rects_small)} 个矩形，"
          f"面积 {small_area}")
    for rect in rects_small:
        print(f"    {rect} 面积 {rect_area(rect)}")

    # ---- 4) 与库实现比对 + 判据 ----
    same = (
        sorted(rects_wall) == sorted(S.merge_rectangles(wall))
        and sorted(rects_furniture) == sorted(S.merge_rectangles(furniture))
    )
    ok = (
        len(rects_wall) == 13
        and len(rects_furniture) == 6
        and area_wall == int(wall.sum())
        and area_furniture == int(furniture.sum())
        and max_cover == 1
        and missing == 0
        and extra == 0
        and len(rects_small) == 2
        and small_area == int(small.sum())
        and same
    )
    print()
    print(f" 4) 与 scene.merge_rectangles 逐矩形一致：{same}")
    print(" SELF CHECK（答案写在这里，别只写「是」）")
    print("  1. 为什么面积守恒还不够，还要检查「最大覆盖次数 == 1」？")
    print("  2. 相邻两行的段一样长但起点差 1 格（(1,3) 与 (2,4)）能合并吗？为什么？")
    print("  3. 这种贪心合并在什么形状上会明显不是最优？举个地图里的例子。")
    print()
    print(f" [{'PASS' if ok else 'FAIL'}] 判据：13 + 6 个矩形、面积守恒、逐格覆盖恰好 1 次、"
          f"人造图形 2 个矩形")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
