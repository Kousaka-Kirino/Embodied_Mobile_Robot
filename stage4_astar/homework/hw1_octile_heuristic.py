"""
============================================================================
阶段 4 · 作业 1：三种启发式，谁在骗 A*？
============================================================================

目标
----
自己写一遍 `octile`，并用几条不等式说清它「既不会高估、又足够紧」：

    可采纳（admissible）：h(n) <= 真实剩余代价      → 保证 A* 出队即最优
    一致性（consistent）：h(n) <= c(n,n') + h(n')   → 保证每个点只展开一次

然后拿 20 张真实地图，比较「曼哈顿 / 欧氏 / 八角」三种启发式各展开多少格、
算出的路径贵多少。你会看到一个反直觉的结果：**展开最少的那个启发式，
往往给出最贵的路径。**

原理
----
    以「格」为单位，起点 (ix, iy)、终点 (gx, gy)，dx = |ix-gx|，dy = |iy-gy|：

        曼哈顿：h = dx + dy                      只允许四邻接时的精确值
        欧氏  ：h = sqrt(dx^2 + dy^2)            连续平面上的下界，对八邻接偏松
        八角  ：h = (dx + dy) + (sqrt(2) - 2)·min(dx, dy)
                = max(dx, dy) + (sqrt(2) - 1)·min(dx, dy)

    必须能自己推出来的四条不等式（设 dx >= dy >= 0，不失一般性）：

        (1) 最少步数：max(dx, dy) <= h_octile
            斜着走一步同时消掉一个 dx 和一个 dy，所以至少要 max(dx, dy) 步。

        (2) 不小于欧氏距离：h_octile >= sqrt(dx^2 + dy^2)
            欧氏是连续平面上的最短距离；八邻接路径是一条折线，
            折线不可能比直线更短。两者只在「纯直」或「纯斜」时相等。

        (3) 不大于曼哈顿：h_octile <= dx + dy
            斜走一步的代价是 sqrt(2) ≈ 1.414，比「两段直走」的 2 便宜，
            所以允许斜走只会让最短路更短。等号只在 dx 或 dy 为 0 时成立。

        (4) 上界：h_octile <= sqrt(2) * 欧氏
            最坏情况是「几乎纯直但差一格」，折线比直线多绕约 41%。

    **注意 (2) 的方向**：octile 不是「≤ 欧氏」，而是「≥ 欧氏」。
    octile 是**离散网格上真正的最短路长度**，欧氏是它的下界。
    这也正是 octile 可采纳的原因：空地上的真实剩余代价就等于 h_octile，
    有障碍时只会更大。

运行
----
    python stage4_astar/homework/hw1_octile_heuristic.py

产出
----
    终端：
      1) 1681 个 (dx, dy) 上四条不等式的最大违例与取等条件
      2) 与 stage4_astar.octile 的逐点差
      3) 20 张地图 × 3 种启发式的展开数 / 代价 / 耗时对照表
      4) 结论：谁可采纳、谁展开最少、谁最贵
============================================================================
"""
from __future__ import annotations

import heapq
import math
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]   # homework 是两级
sys.path.insert(0, str(ROOT))

import numpy as np

from stage1_maps.graph import OFFSETS
from stage1_maps.mapgen import make_map
from stage4_astar.astar import cell_of_xy, inflation_mask, octile as octile_ref

SQRT2 = math.sqrt(2.0)

#: 参与比较的地图：easy 7 张、medium 7 张、hard 6 张，共 20 张。
MAP_SEEDS: tuple[tuple[str, int], ...] = (
    *(("easy", s) for s in range(2000, 2007)),
    *(("medium", s) for s in range(2010, 2017)),
    *(("hard", s) for s in range(2020, 2026)),
)
#: 判定「数值一致」的阈值（米）。A* 的加法顺序不同，最后一位可能差 1e-16。
TOL = 1e-12


# ============================================================================
# 1. 三种启发式（单位：格）
# ============================================================================
def manhattan(ix: int, iy: int, gx: int, gy: int) -> float:
    """曼哈顿距离：``|dx| + |dy|``。

    提示：四邻接网格上它是精确值；八邻接网格上它**高估**了，
    因为斜走一步能同时消掉一个 dx 和一个 dy，而曼哈顿记成了两步。

    返回
    ----
    非负浮点数，单位是格。
    """
    raise NotImplementedError("请先实现 manhattan()")


def euclid_cells(ix: int, iy: int, gx: int, gy: int) -> float:
    """欧氏距离：``hypot(dx, dy)``。

    提示：它是连续平面上的最短距离，一定 **不会高估** 网格上的剩余代价，
    所以可采纳；但它假设「可以走任意方向」，对八邻接来说偏松，
    于是 A* 会被引着多展开一些「看起来更近」的格子。

    返回
    ----
    非负浮点数，单位是格。
    """
    raise NotImplementedError("请先实现 euclid_cells()")


def octile_cells(ix: int, iy: int, gx: int, gy: int) -> float:
    """八角距离：``(dx + dy) + (sqrt(2) - 2) * min(dx, dy)``。

    提示：先写 ``dx = abs(ix - gx)``、``dy = abs(iy - gy)``，
    再按上面的式子算。别用 ``hypot`` —— 这个式子的意义就是
    「斜走的 sqrt(2) 步 + 直走的 1 步」，写成 hypot 就退化成欧氏了。

    返回
    ----
    非负浮点数，单位是格；它恰好等于八邻接网格上的最短路长度。
    """
    raise NotImplementedError("请先实现 octile_cells()")


# ============================================================================
# 2. 给定代码：用任意启发式跑一遍 A*，只数「展开了多少格」
# ============================================================================
def _astar_expand(
    mask: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
    res: float,
    hfun,
) -> tuple[float, int]:
    """用 ``hfun`` 当启发式跑 A*，返回 ``(代价[米], 展开格数)``。

    这里刻意写成最朴素的形式：二维展平 + 越界判断 + 每步 divmod，
    因为这道题比较的是**启发式**，不是常数因子。stage4 的 `astar_cells`
    用的是补边 + 整数增量版本，数字会略小，但排序不会变。
    """
    ny, nx = mask.shape
    sx, sy = start
    gx, gy = goal
    if not mask[sy, sx] or not mask[gy, gx]:
        return math.inf, 0
    n = nx * ny
    g = [math.inf] * n
    closed = bytearray(n)
    sk = sy * nx + sx
    gk = gy * nx + gx
    g[sk] = 0.0
    heap: list[tuple[float, int, int]] = [(hfun(sx, sy, gx, gy) * res, 0, sk)]
    tie = 1
    expanded = 0
    while heap:
        _, _, k = heapq.heappop(heap)
        if closed[k]:
            continue
        closed[k] = 1
        expanded += 1
        if k == gk:
            return float(g[gk]), expanded
        iy, ix = divmod(k, nx)
        gk_cost = g[k]
        for dx, dy, step in OFFSETS:
            jx, jy = ix + dx, iy + dy
            if not (0 <= jx < nx and 0 <= jy < ny):
                continue
            jk = jy * nx + jx
            if not mask[jy, jx] or closed[jk]:
                continue
            if dx and dy and (not mask[iy, jx] or not mask[jy, ix]):
                continue                      # 斜穿墙角：两个正交邻居都要通
            tentative = gk_cost + step * res
            if tentative < g[jk]:
                g[jk] = tentative
                heapq.heappush(heap, (tentative + hfun(jx, jy, gx, gy) * res, tie, jk))
                tie += 1
    return math.inf, expanded


# ============================================================================
# 3. 主流程
# ============================================================================
def main() -> int:
    print("=" * 78)
    print(" 作业 1：曼哈顿 / 欧氏 / 八角 —— 谁在骗 A*？")
    print("=" * 78)

    # ---- 3a. 四条不等式：在 0..40 的所有 (dx, dy) 上逐点验证 ----
    pairs = np.array([(dx, dy) for dx in range(41) for dy in range(41)], dtype=np.int64)
    dxs = pairs[:, 0].astype(np.float64)
    dys = pairs[:, 1].astype(np.float64)
    try:
        h_man = np.array([manhattan(0, 0, int(a), int(b)) for a, b in pairs])
        h_euc = np.array([euclid_cells(0, 0, int(a), int(b)) for a, b in pairs])
        h_oct = np.array([octile_cells(0, 0, int(a), int(b)) for a, b in pairs])
    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        return 1

    euc = np.hypot(dxs, dys)
    euc_under = float(np.min(h_oct - euc))          # 应 >= 0
    upper_gap = float(np.max(h_oct - SQRT2 * euc))  # 应 <= 0
    steps_gap = float(np.max(np.maximum(dxs, dys) - h_oct))   # 应 <= 0
    man_gap = float(np.max(h_oct - h_man))          # 应 <= 0
    man_over = float(np.max(h_man - h_oct))         # 应 >= 0（高估）
    tie = (dxs == 0) | (dys == 0) | (dxs == dys)
    n_tie = int(np.sum(np.abs(h_oct - euc) < 1e-12))
    print()
    print(f" 1) {len(pairs)} 个 (dx, dy)（0 ≤ dx, dy ≤ 40）上的四条不等式")
    print(f"    octile − 欧氏       最小 {euc_under:+.3e}  （应 ≥ 0：折线不比直线短）")
    print(f"    octile − √2·欧氏    最大 {upper_gap:+.3e}  （应 ≤ 0：最坏多绕 41%）")
    print(f"    最少步数 − octile   最大 {steps_gap:+.3e}  （应 ≤ 0：至少要 max(dx,dy) 步）")
    print(f"    octile − 曼哈顿     最大 {man_gap:+.3e}  （应 ≤ 0：斜走比两段直走便宜）")
    print(f"    octile = 欧氏 的格子：{n_tie}/{len(pairs)} 个"
          f"（判据 dx=0 或 dy=0 或 dx=dy，实际吻合 {int(np.sum(tie))} 个）")
    k_straight = 40 * 41            # dx=40, dy=0
    k_diag = 41 * 41 - 1            # dx=dy=40
    print(f"    纯直 dx=40,dy=0：曼哈顿 {h_man[k_straight]:.1f}、八角 {h_oct[k_straight]:.1f} 格"
          f"（相等，斜走没用上）")
    print(f"    纯斜 dx=dy=40：曼哈顿 {h_man[k_diag]:.1f} 格，"
          f"八角 / 欧氏 {h_oct[k_diag]:.4f} 格（相等，曼哈顿高估 23.4 格）")

    # ---- 3b. 与真源逐点对拍（防止把公式记成另一个） ----
    rng = np.random.default_rng(20261129)
    rx = rng.integers(0, 400, 2000)
    ry = rng.integers(0, 400, 2000)
    rgx = rng.integers(0, 400, 2000)
    rgy = rng.integers(0, 400, 2000)
    worst_ref = max(
        abs(octile_cells(int(a), int(b), int(c), int(d)) - octile_ref(int(a), int(b), int(c), int(d)))
        for a, b, c, d in zip(rx, ry, rgx, rgy)
    )
    print()
    print(f" 2) 与 stage4_astar.astar.octile 对拍 2000 组随机格子：最大差 {worst_ref:.1e}")

    # ---- 3c. 20 张地图 × 3 种启发式 ----
    names = ("曼哈顿", "欧氏", "八角")
    funcs = (manhattan, euclid_cells, octile_cells)
    stats: dict[str, dict[str, list[float]]] = {
        name: {"expanded": [], "cost": [], "ms": []} for name in names
    }
    print()
    print(f" 3) {len(MAP_SEEDS)} 张地图（easy 7 / medium 7 / hard 6），共 {len(MAP_SEEDS)} × 3 次搜索")
    print(f"    {'难度':<7}{'seed':>5}  {'曼哈顿 展开/代价':>22}  {'欧氏 展开/代价':>22}"
          f"  {'八角 展开/代价':>22}")
    t_all = time.perf_counter()
    for diff, seed in MAP_SEEDS:
        spec = make_map(seed, diff)
        mask = inflation_mask(spec.grid)
        s = cell_of_xy(*spec.start, spec.grid.res)
        g = cell_of_xy(*spec.goal, spec.grid.res)
        cells: list[str] = []
        for name, fn in zip(names, funcs):
            t0 = time.perf_counter()
            cost, n_exp = _astar_expand(mask, s, g, spec.grid.res, fn)
            ms = (time.perf_counter() - t0) * 1e3
            st = stats[name]
            st["expanded"].append(float(n_exp))
            st["cost"].append(cost)
            st["ms"].append(ms)
            cells.append(f"{n_exp:>6d} / {cost:>7.3f} m")
        print(f"    {diff:<7}{seed:>5}  " + "  ".join(f"{c:>20}" for c in cells))
    total_s = time.perf_counter() - t_all

    # ---- 3d. 汇总 ----
    print()
    print(f" 4) 汇总（{len(MAP_SEEDS)} 张地图，3 种启发式，总耗时 {total_s:.2f} s）")
    print(f"    {'启发式':<8}{'平均展开':>10}{'中位展开':>10}{'最大展开':>10}"
          f"{'平均代价 m':>12}{'比八角贵':>10}{'可采纳？':>9}")
    base_cost = np.array(stats["八角"]["cost"])
    for name in names:
        exp = np.array(stats[name]["expanded"])
        cost = np.array(stats[name]["cost"])
        worse = float(np.mean(cost - base_cost))
        # 可采纳的判据：从不比最优（八角）贵。曼哈顿会贵 → 它高估了
        admissible = bool(np.all(cost <= base_cost + TOL))
        print(f"    {name:<8}{exp.mean():>10.0f}{np.median(exp):>10.0f}{exp.max():>10.0f}"
              f"{cost.mean():>12.3f}{worse:>+10.3f}{'是' if admissible else '否':>9}")

    man_exp = np.array(stats["曼哈顿"]["expanded"])
    euc_exp = np.array(stats["欧氏"]["expanded"])
    oct_exp = np.array(stats["八角"]["expanded"])
    man_cost = np.array(stats["曼哈顿"]["cost"])
    n_man_worse = int(np.sum(man_cost > base_cost + TOL))
    print()
    print(f"    曼哈顿展开比八角少 {100 * (1 - man_exp.mean() / oct_exp.mean()):.1f}%，"
          f"但在 {n_man_worse}/{len(MAP_SEEDS)} 张图上路径更贵（最多贵 "
          f"{float(np.max(man_cost - base_cost)):.3f} m）")
    print(f"    欧氏展开比八角多 {100 * (euc_exp.mean() / oct_exp.mean() - 1):.1f}%，"
          f"代价与八角最大差 {float(np.max(np.abs(np.array(stats['欧氏']['cost']) - base_cost))):.1e} m")
    print("    八角：在两个可采纳的启发式里展开最少，代价与最优一致")

    ok = (
        euc_under >= -1e-12
        and upper_gap <= 1e-12
        and steps_gap <= 1e-12
        and man_gap <= 1e-12
        and man_over > 0.0
        and worst_ref < 1e-12
        and oct_exp.mean() < euc_exp.mean()
        and n_man_worse >= 1
    )
    print()
    print(" SELF CHECK（答案写在这里，别只写「是」）")
    print(f"  1. octile 为什么可采纳？octile 比欧氏多出的最小量 {euc_under:+.0e}，"
          f"空地上它就是真实剩余代价")
    print(f"  2. 曼哈顿为什么在八邻接下不能用？平均高估 {man_over:.3f} 格，"
          f"{n_man_worse} 张图上真的走贵了")
    print(f"  3. 展开数与代价为什么反向？曼哈顿展开少 "
          f"{100 * (1 - man_exp.mean() / oct_exp.mean()):.0f}%，"
          f"代价却最多贵 {float(np.max(man_cost - base_cost)):.2f} m")
    print()
    print(f" [{'PASS' if ok else 'FAIL'}] 判据：octile ≥ 欧氏、≥ 最少步数、≤ 曼哈顿、"
          f"与真源一致、曼哈顿确实更贵")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
