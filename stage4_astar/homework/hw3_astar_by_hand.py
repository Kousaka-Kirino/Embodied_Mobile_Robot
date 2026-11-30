"""
============================================================================
阶段 4 · 作业 3：30×30 的小图上，自己写一遍 A*
============================================================================

目标
----
把 `astar_cells` 当黑盒调用一百次，不如自己写一次。这道题给你 30×30 的
小栅格（900 格），要求：

  1) 用 `heapq` 自己写 A*，八邻接、对角不许穿墙角、启发式用八角距离；
  2) 与 `stage4_astar.astar_cells` 的**代价逐位比对**（必须一致）；
  3) 数一数各自展开了多少格，理解「出队即最优」是怎么省掉重复展开的。

原理
----
    A* 的核心只有两行：

        f(n) = g(n) + h(n)
        每次从堆里弹出 f 最小的节点；它第一次出队时，g 就是最优代价

    第二行的前提是 **h 可采纳且一致**（见作业 1）。八邻接 + 八角距离
    正好满足：h 恰好等于空地上的真实剩余代价。

    实现上必须防住三个坑：

        1. 对角移动要检查两个正交邻居，否则会从墙角「挤」过去；
        2. 堆里同一个格子可能被压入多次，出队时用 closed 跳过旧条目；
        3. 邻居顺序会影响 f 相等时谁先出队（路径会变，代价不变）。

运行
----
    python stage4_astar/homework/hw3_astar_by_hand.py

产出
----
    终端：
      1) 6 张 30×30 小图（3 种墙密度）上，手写 A* 与 astar_cells 的
         代价、路径点数、展开格数对照表
      2) 代价最大差（应为 0 或 1e-15 量级）
      3) 结论：展开数差多少、为什么路径可能不同但代价相同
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
from stage4_astar.astar import astar_cells, octile

SQRT2 = math.sqrt(2.0)
#: 与 astar.py 相同的八邻接顺序。顺序一致，展开数才好对比。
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
#: 判定「代价一致」的阈值（米）。
TOL = 1e-12


# ============================================================================
# 1. 造 30×30 的小测试图
# ============================================================================
def make_small_grid(n: int, seed: int, wall_pct: float) -> np.ndarray:
    """造一张 ``n × n`` 的布尔掩码，``True`` = 可通行。

    要求
    ----
    - 用 ``np.random.default_rng(seed)``，同 seed 稳定；
    - 每格以 ``wall_pct`` 的概率变成墙；
    - **保证连通**：把第 1 行整行、第 ``n-2`` 列整列强制设为可通行，
      这样 ``(1, 1) -> (n-2, n-2)`` 一定有一条「先横后竖」的路；
    - 起点 ``(1, 1)``、终点 ``(n-2, n-2)`` 必须可通行。

    提示：``rng.random((n, n)) < wall_pct`` 一次生成整张墙图，
    再用切片 ``free[1, :] = True``、``free[:, n - 2] = True`` 清出走廊。
    """
    raise NotImplementedError("请先实现 make_small_grid()")


# ============================================================================
# 2. 手写 A*
# ============================================================================
def astar_by_hand(
    mask: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
    res: float = GRID_RES,
) -> tuple[float, list[tuple[int, int]], int]:
    """A*：返回 ``(代价[米], 路径格子列表, 展开格数)``；不可达返回 ``(inf, [], n)``。

    要求
    ----
    - 用 ``heapq``，堆元素 ``(f, tie, k)``，``tie`` 是自增计数器，
      保证 f 相等时先进先出（可复现）；
    - ``k = iy * nx + ix``，``g`` 用 ``list[float]`` 初始化成 ``math.inf``；
    - ``closed = bytearray(nx * ny)``，出队时跳过 ``closed[k]`` 的旧条目；
    - 对角移动前检查两个正交邻居都可通行，否则 ``continue``；
    - 启发式直接用 ``octile(ix, iy, gx, gy) * res``（单位换成米）；
    - 起点 = 终点时返回 ``(0.0, [start], 1)``；
    - 弹出终点即返回，不要等堆空。

    返回
    ----
    ``cost`` 是路径总长（米），``path`` 是从起点到终点的格子坐标，
    ``expanded`` 是真正出队并展开的格子数。
    """
    raise NotImplementedError("请先实现 astar_by_hand()")


# ============================================================================
# 3. 主流程
# ============================================================================
def main() -> int:
    print("=" * 78)
    print(" 作业 3：30×30 上手写 A*，与 astar_cells 对拍")
    print("=" * 78)
    n = 30
    start = (1, 1)
    goal = (n - 2, n - 2)
    cases: tuple[tuple[int, float], ...] = (
        (7001, 0.10),
        (7002, 0.10),
        (7003, 0.18),
        (7004, 0.18),
        (7005, 0.26),
        (7006, 0.26),
    )
    print(f" 图：{n}×{n} = {n * n} 格，起点 {start}，终点 {goal}，共 {len(cases)} 张")
    print(f" 判据：手写代价与 astar_cells 的差 ≤ {TOL:g} m")

    rows: list[tuple[int, float, float, float, int, int, int, int]] = []
    try:
        for seed, pct in cases:
            mask = make_small_grid(n, seed, pct)
            cost, path, expanded = astar_by_hand(mask, start, goal, GRID_RES)
            ref_cost, ref_path, ref_expanded, reason = astar_cells(
                mask, start, goal, GRID_RES)
            rows.append((seed, pct, cost, ref_cost, expanded, ref_expanded,
                         len(path), len(ref_path)))
            print(f"    seed={seed} 墙={pct:.0%}  手写 {cost:9.6f} m / {len(path):3d} 点 / "
                  f"{expanded:4d} 格   astar_cells {ref_cost:9.6f} m / {len(ref_path):3d} 点 / "
                  f"{ref_expanded:4d} 格  reason={reason}")
    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        return 1

    diffs = [abs(r[2] - r[3]) for r in rows]
    n_exp_diff = [r[5] - r[4] for r in rows]
    print()
    print(f" 1) 代价最大差：{max(diffs):.1e} m（判据 ≤ {TOL:g}）")
    print(f" 2) 展开格数：手写 {sum(r[4] for r in rows)}，"
          f"astar_cells {sum(r[5] for r in rows)}，"
          f"最大差 {max(abs(d) for d in n_exp_diff)} 格")
    print(f" 3) 路径点数：手写 {sum(r[6] for r in rows)}，"
          f"astar_cells {sum(r[7] for r in rows)}（拉直是作业 4 的事）")
    worst_pct = max(abs(d) / max(r[4], 1) * 100 for d, r in zip(n_exp_diff, rows))
    print(f" 4) 展开数相对差最大 {worst_pct:.1f}%：邻居顺序和 FIFO tie 规则一致时，"
          f"两次搜索逐步相同；换了顺序代价不变、路径会变（见作业 6）")

    ok = (
        bool(rows)
        and all(math.isfinite(r[2]) and math.isfinite(r[3]) for r in rows)
        and max(diffs) <= TOL
        and all(r[4] > 0 for r in rows)
    )
    print()
    print(" SELF CHECK（答案写在这里，别只写「是」）")
    print(f"  1. 为什么出队即最优？h 可采纳 + 一致，第一次弹出终点的 g 不可能再被改进")
    print(f"  2. 为什么要 closed 数组？同一格可能被压入多次，旧条目再出队必须跳过")
    print(f"  3. 两个实现展开数一模一样，说明什么？说明搜索完全确定性：同样的邻居顺序 + "
          f"同样的 FIFO tie 规则（换顺序见作业 6）")
    print()
    print(f" [{'PASS' if ok else 'FAIL'}] 判据：6 张图代价全部一致（最大差 "
          f"{max(diffs):.1e} m）")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
