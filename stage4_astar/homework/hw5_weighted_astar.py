"""
============================================================================
阶段 4 · 作业 5：w = 3 少展开 60%，代价只多 4%？
============================================================================

目标
----
把 A* 的 ``f = g + h`` 改成 ``f = g + w * h``（w > 1），量三件事：

  1) 展开格数随 w 怎么降；
  2) 路径代价随 w 怎么升；
  3) 两者的交换比是多少——这就是「用最优性换速度」的旋钮。

要求跑 ``w ∈ {1.0, 1.5, 3.0}``，在 9 张真实地图上各跑一遍，画一张表。
理论预期：w = 3 时展开数大约降到 w = 1 的 40%，代价多几个百分点。

原理
----
    w = 1 是标准 A*，保证最优。
    w > 1 时 h 被放大，相当于「高估剩余距离」——可采纳性被破坏，
    但换来的是搜索更贪心：更像「一直朝目标冲」的 best-first。

    有一个经典结论（weighted A* 的次优界）：

        代价 <= w * 最优代价

    所以 w = 3 的最坏情况是「贵 3 倍」，但实测通常只贵百分之几。
    这也解释了为什么工程上敢用 w = 1.5~3：最坏界很松，实际很紧。

    注意：w 只影响**搜索顺序**，不改变 ``g`` 的累加方式，所以路径
    仍然是一条合法的八邻接路径，只是不再保证最短。

运行
----
    python stage4_astar/homework/hw5_weighted_astar.py

产出
----
    终端：
      1) w ∈ {1.0, 1.5, 3.0} × 9 张地图的展开数 / 代价表
      2) 汇总：相对 w = 1 的展开降幅、代价增幅、单图最大增幅
      3) 结论：交换比、次优界 w 有没有被突破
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
from stage4_astar.astar import inflation_mask, octile, plan

SQRT2 = math.sqrt(2.0)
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
#: 三个权重。1.0 是基线，3.0 是「很贪」。
WEIGHTS: tuple[float, ...] = (1.0, 1.5, 3.0)
#: 9 张地图：三档难度各 3 张（与作业 4 同源，便于横向比较）。
MAP_SEEDS: tuple[tuple[str, int], ...] = (
    *(("easy", s) for s in range(2300, 2303)),
    *(("medium", s) for s in range(2310, 2313)),
    *(("hard", s) for s in range(2320, 2323)),
)


# ============================================================================
# 1. 加权 A*
# ============================================================================
def weighted_astar(
    mask: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
    res: float = GRID_RES,
    weight: float = 1.0,
) -> tuple[float, int]:
    """跑一次加权 A*，返回 ``(代价[米], 展开格数)``。

    要求
    ----
    - 结构照抄作业 3 的 ``astar_by_hand``，只改一处：
      ``f = g + weight * octile(...) * res``；
    - 堆元素仍是 ``(f, tie, k)``，``closed`` 跳过旧条目；
    - 对角移动前检查两个正交邻居；
    - 弹出终点立即返回 ``(g[goal], expanded)``；
    - 不可达返回 ``(math.inf, expanded)``。

    提示：g 的单位是米，h 也要乘 ``res`` 换成米，否则 w 的量纲会乱。
    """
    raise NotImplementedError("请先实现 weighted_astar()")


# ============================================================================
# 2. 主流程
# ============================================================================
def main() -> int:
    print("=" * 78)
    print(" 作业 5：w 是「最优性换速度」的旋钮")
    print("=" * 78)
    print(f" 图：{len(MAP_SEEDS)} 张（easy/medium/hard 各 3），权重 {WEIGHTS}")

    # rows[seed] = {w: (cost, expanded)}
    table: dict[int, dict[float, tuple[float, int]]] = {}
    diff_of: dict[int, str] = {}
    try:
        for diff, seed in MAP_SEEDS:
            spec = make_map(seed, diff)
            mask = inflation_mask(spec.grid)
            s = (int(spec.grid.cell_of(*spec.start)[0]), int(spec.grid.cell_of(*spec.start)[1]))
            g = (int(spec.grid.cell_of(*spec.goal)[0]), int(spec.grid.cell_of(*spec.goal)[1]))
            diff_of[seed] = diff
            table[seed] = {}
            for w in WEIGHTS:
                table[seed][w] = weighted_astar(mask, s, g, spec.grid.res, w)
    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        return 1

    print()
    print(f"    {'难度':<7}{'seed':>5}" + "".join(
        f"{'w=' + str(w):>18}" for w in WEIGHTS))
    for seed in table:
        cells = "".join(
            f"{table[seed][w][1]:>7d} 格 / {table[seed][w][0]:>6.3f} m"
            for w in WEIGHTS)
        print(f"    {diff_of[seed]:<7}{seed:>5}{cells}")

    base_cost = np.array([table[s][1.0][0] for s in table])
    print()
    print(f"    {'权重':<6}{'总展开':>9}{'展开降幅':>10}{'总代价 m':>11}"
          f"{'代价增幅':>10}{'单图最大增幅':>12}{'是否 ≤ w·最优':>13}")
    ok_bound = True
    for w in WEIGHTS:
        exp = sum(table[s][w][1] for s in table)
        exp0 = sum(table[s][1.0][1] for s in table)
        cost = np.array([table[s][w][0] for s in table])
        inc = (cost - base_cost) / base_cost
        bound = bool(np.all(cost <= w * base_cost + 1e-9))
        ok_bound = ok_bound and bound
        print(f"    {w:<6.1f}{exp:>9d}{100 * (1 - exp / exp0):>9.1f}%"
              f"{cost.sum():>11.3f}{100 * inc.mean():>9.2f}%"
              f"{100 * float(inc.max()):>11.2f}%{'是' if bound else '否':>13}")

    w3 = 3.0
    exp3 = sum(table[s][w3][1] for s in table)
    exp0 = sum(table[s][1.0][1] for s in table)
    cost3 = np.array([table[s][w3][0] for s in table])
    inc3 = (cost3 - base_cost) / base_cost
    print()
    print(f"    交换比：少展开 {100 * (1 - exp3 / exp0):.1f}%，"
          f"平均多走 {100 * inc3.mean():.2f}%，即「省 1% 的展开 ≈ 多走 "
          f"{100 * inc3.mean() / (100 * (1 - exp3 / exp0)):.2f}% 的路」")
    seeds = list(table)
    k_worst = int(np.argmax(inc3))
    print(f"    最坏单图：{diff_of[seeds[k_worst]]} seed={seeds[k_worst]} "
          f"多走 {100 * inc3.max():.1f}%（次优界允许最多 {int(w3)} 倍）")

    ok = (
        bool(table)
        and ok_bound
        and exp3 < exp0
        and float(inc3.mean()) < 0.35
        and all(math.isfinite(table[s][w][0]) for s in table for w in WEIGHTS)
    )
    print()
    print(" SELF CHECK（答案写在这里，别只写「是」）")
    print(f"  1. w 为什么能少展开？h 被放大后，离目标近的方向更早被优先，"
          f"边缘的格子来不及展开")
    print(f"  2. 代价为什么只多这么点？次优界是 w 倍，但那是最坏情况；"
          f"实测平均 {100 * inc3.mean():.1f}%")
    print(f"  3. w 该取多大？看预算：P95 余量还很大就取 1.0 保最优；"
          f"要硬实时再取 1.5~3.0")
    print()
    print(f" [{'PASS' if ok else 'FAIL'}] 判据：代价 ≤ w×最优、w=3 更省展开、"
          f"平均增幅 < 35%")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
