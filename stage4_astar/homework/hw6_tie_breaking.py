"""
============================================================================
阶段 4 · 作业 6：把邻居顺序反过来，为什么代价没变、路径变了？
============================================================================
目标
----
`astar_cells` 的邻居顺序是固定的：右、上、左、下、右上、右下、左上、左下。
这道题要求你把顺序**倒过来**再跑一遍，验证两件事：

  1) 代价完全相同（差 ≤ 1e-12 m）——最优性不依赖遍历顺序；
  2) 路径（逐点）可能不同——因为 f 相等时，谁先进堆谁先出队。

然后再解释：既然顺序会影响路径，为什么 `verify_stage4.py` 的
「两次运行结果相同」检查仍然应该通过？

原理
----
    A* 的堆里，很多格子的 f 完全相同（八邻接 + 八角距离，平地上一大片
    格子的 f 都等于最优代价）。堆的排序键是 ``(f, tie, k)``：

        tie 是自增计数器，先压入的 tie 小 → 先出队（FIFO）

    所以「先压入谁」由邻居遍历顺序决定。顺序一换，同代价的路径就换一条。
    但所有路径的代价都等于最优值，所以代价不变。

    确定性（determinism）说的是另一件事：

        同样的输入 + 同样的代码 + 同样的顺序 → 同样的输出

    它不要求「不同顺序也给同样路径」。`verify_stage4.py` 的两次运行
    用的是同一个进程、同一个顺序，所以必须逐点相同。

运行
----
    python stage4_astar/homework/hw6_tie_breaking.py

产出
----
    终端：
      1) 9 张地图上，正序 / 逆序的代价、展开数、路径是否相同
      2) 代价最大差、路径不同的地图数
      3) 同一顺序跑两遍的逐点一致性（模拟 verify 的确定性检查）
============================================================================
"""
from __future__ import annotations

import heapq
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]   # homework 是两级
sys.path.insert(0, str(ROOT))

import numpy as np

from stage0_env.config import GRID_RES
from stage1_maps.mapgen import make_map
from stage4_astar.astar import inflation_mask, octile

SQRT2 = math.sqrt(2.0)
#: 与 astar.py 相同的「正序」。
STEPS: tuple[tuple[int, int, float], ...] = (
    (1, 0, 1.0),
    (0, 1, 1.0),
    (-1, 0, 1.0),
    (0, -1, 1.0),
    (1, 1, SQRT2),
    (1, -1, SQRT2),
    (-1, 1, SQRT2),
    (-1, -1, SQRT2),
)
#: 逆序：只改遍历顺序，不改任何代价。
STEPS_REVERSED: tuple[tuple[int, int, float], ...] = tuple(reversed(STEPS))
#: 9 张地图：三档难度各 3 张。
MAP_SEEDS: tuple[tuple[str, int], ...] = (
    *(("easy", s) for s in range(2300, 2303)),
    *(("medium", s) for s in range(2310, 2313)),
    *(("hard", s) for s in range(2320, 2323)),
)
TOL = 1e-12


# ============================================================================
# 1. 可换顺序的 A*
# ============================================================================
def search_ordered(
    mask: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
    res: float = GRID_RES,
    reversed_order: bool = False,
) -> tuple[float, list[tuple[int, int]], int]:
    """A*，邻居顺序可换：返回 ``(代价[米], 路径格子, 展开数)``。

    要求
    ----
    - 结构照抄作业 3，唯一区别是 ``steps = STEPS_REVERSED if reversed_order
      else STEPS``；
    - 堆元素 ``(f, tie, k)``，FIFO；
    - 对角检查两个正交邻居；
    - 出队终点的 g 就是答案，回溯 parent 得到路径。

    提示：除了 ``steps`` 这一行，其余代码必须与作业 3 一字不差——
    否则你比较的就不是「顺序」这一个变量了。
    """
    raise NotImplementedError("请先实现 search_ordered()")


# ============================================================================
# 2. 主流程
# ============================================================================
def main() -> int:
    print("=" * 78)
    print(" 作业 6：邻居顺序 → 路径；最优性 → 不变")
    print("=" * 78)
    print(f" 图：{len(MAP_SEEDS)} 张；顺序：正序 {STEPS[0]}, ... / 逆序 {STEPS_REVERSED[0]}, ...")

    rows: list[tuple[str, int, float, float, int, int, bool]] = []
    same_cost = True
    n_diff_path = 0
    all_det = True
    try:
        for diff, seed in MAP_SEEDS:
            spec = make_map(seed, diff)
            mask = inflation_mask(spec.grid)
            s = spec.grid.cell_of(*spec.start)
            g = spec.grid.cell_of(*spec.goal)
            c1, p1, e1 = search_ordered(mask, s, g, spec.grid.res, False)
            c2, p2, e2 = search_ordered(mask, s, g, spec.grid.res, True)
            c1b, p1b, e1b = search_ordered(mask, s, g, spec.grid.res, False)
            det = p1 == p1b and e1 == e1b
            all_det = all_det and det
            differ = p1 != p2
            n_diff_path += int(differ)
            same_cost = same_cost and abs(c1 - c2) <= TOL
            rows.append((diff, seed, c1, c2, e1, e2, differ))
            print(f"    {diff:<7}{seed:>5}  正序 {c1:8.4f} m / {e1:6d} 格   "
                  f"逆序 {c2:8.4f} m / {e2:6d} 格   路径{'不同' if differ else '相同'}"
                  f"   确定性 {'是' if det else '否'}")
    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        return 1

    print()
    print(f" 1) 代价最大差：{max(abs(r[2] - r[3]) for r in rows):.1e} m"
          f"（判据 ≤ {TOL:g}）")
    print(f" 2) 路径不同的地图：{n_diff_path}/{len(rows)} 张"
          f"（代价相同，说明最优路径不唯一）")
    print(f" 3) 展开数：正序 {sum(r[4] for r in rows)}，"
          f"逆序 {sum(r[5] for r in rows)}"
          f"（顺序变了，堆里同 f 的格子换了一批先出队）")
    print(f" 4) 同一顺序跑两遍逐点相同：{'是' if all_det else '否'}"
          f" —— 这正是 verify 的确定性检查通过的原因")

    ok = (
        bool(rows)
        and same_cost
        and all_det
        and n_diff_path >= 1
        and all(math.isfinite(r[2]) for r in rows)
    )
    print()
    print(" SELF CHECK（答案写在这里，别只写「是」）")
    print(f"  1. 顺序为什么只改路径不改代价？所有最优路径代价相同，顺序只决定"
          f"同 f 时先走哪条")
    print(f"  2. tie 计数器有什么用？把「先压入」变成全序，避免堆比较到格子下标"
          f"甚至抛 TypeError")
    print(f"  3. 为什么 verify 的两次运行必须逐点相同？同顺序 + 同输入 = 同一次"
          f"搜索，与「换顺序」是两回事")
    print()
    print(f" [{'PASS' if ok else 'FAIL'}] 判据：代价一致、至少 1 张图路径不同、"
          f"同顺序两次相同")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
