"""
============================================================================
阶段 4 · 作业 2：不用 EDT，硬算一遍膨胀
============================================================================

目标
----
把 `stage4_astar.inflation_mask` 当成黑盒用久了，很容易忘记它其实只做了
一件事：**问每个格子「离最近的墙有多远」**。这道题要求你绕开
`scipy.ndimage.distance_transform_edt`，用最笨的办法——对每个格子，
把半径内的所有格子看一遍——把同一张掩码再算一次，然后：

  1) 与 `inflation_mask` 逐格比对，必须 0 个不一致；
  2) 量两者的耗时，看清「O(格子数 × 圆盘面积)」和「O(格子数)」的差距。

原理
----
    设栅格分辨率 res（本项目 0.05 m），机器人半径 r（0.22 m），
    规划余量 m（0.05 m），则「可通行」的判据是

        格子中心到最近障碍的距离 >= r + m = 0.27 m

    暴力法把这句话直译成循环：

        对每个格子 (ix, iy)：
            for dx in -R..R:
                for dy in -R..R:
                    if dx^2 + dy^2 <= R^2 and 该格是墙:
                        标记 (ix, iy) 不可通行

    其中 R = ceil((r + m) / res) = ceil(0.27 / 0.05) = 6 格，而「挡住」的精确
    判据是**距离的平方**小于 ``(r + m)^2``（别写成 ``dx^2 + dy^2 <= R^2``，
    那等于把阈值放宽到 0.30 m，会多挡掉一圈格子，和 EDT 对不上）。

    复杂度对比（N = 400×400 = 160000 格，圆盘内约 113 格）：

        暴力：160000 × 113 ≈ 1.8e7 次「查一个 bool」+ Python 循环开销
        EDT ：两遍一维距离变换，O(N)，且全在 C 里跑

    所以差距不是「算法聪明一点」，而是**两个数量级**。这也是为什么
    `GridMap.dist` 只在第一次访问时算一次，之后一直缓存。

运行
----
    python stage4_astar/homework/hw2_inflation_by_bruteforce.py

产出
----
    终端：
      1) 100×100 测试图上，暴力掩码 vs EDT 掩码：不一致格数、最大距离差
      2) 200×200 测试图上两者的耗时（各跑 3 次取中位数）与倍数
      3) 结论：慢在哪、为什么工程上仍然要缓存
============================================================================
"""
from __future__ import annotations

import math
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]   # homework 是两级
sys.path.insert(0, str(ROOT))

import numpy as np

from stage0_env.config import GRID_RES, ROBOT_RADIUS
from stage1_maps.grid import GridMap
from stage4_astar.astar import PLANNING_MARGIN, inflation_mask

#: 比对用的图大小（格）。100×100 = 5 m × 5 m，跑暴力约 0.1 s。
SMALL_N = 100
#: 计时用的图大小。200×200 = 10 m × 10 m，暴力约 0.4 s，倍数看得清。
TIMING_N = 200
#: 计时重复次数，取中位数，避开系统抖动。
REPEATS = 3


# ============================================================================
# 1. 造一张「有墙、有窄道」的测试图
# ============================================================================
def make_test_grid(n: int, seed: int) -> GridMap:
    """造一张 ``n × n`` 的随机障碍图（四周一圈墙，保证不漏边界）。

    要求
    ----
    - 用 ``np.random.default_rng(seed)``，同 seed 结果稳定；
    - 四周一圈必须是墙（``free=False``），否则「图外」会被当成自由空间；
    - 内部随机撒 8~12 个矩形障碍，尺寸 5~20 格，别把整张图堵死；
    - 用 ``GridMap.from_free(free)`` 构造并返回。

    提示：先用 ``np.ones((n, n), dtype=bool)`` 表示全自由，
    再把第 0 行/列、最后一行/列置 False；矩形用切片一次赋值即可。
    """
    raise NotImplementedError("请先实现 make_test_grid()")


# ============================================================================
# 2. 暴力膨胀
# ============================================================================
def brute_force_mask(
    grid: GridMap,
    radius: float = ROBOT_RADIUS,
    margin: float = PLANNING_MARGIN,
) -> np.ndarray:
    """纯 Python 双重循环版膨胀掩码，返回 ``bool`` 数组，形状 ``(ny, nx)``。

    要求
    ----
    - **不许**调用 ``grid.dist``、``scipy.ndimage`` 或任何距离变换；
    - 只允许用 ``grid.free``（布尔墙图）和 ``grid.res``；
    - ``R = int(math.ceil((radius + margin) / grid.res))``；
    - 对每个格子，遍历 ``dx, dy ∈ [-R, R]``，若 ``dx*dx + dy*dy`` 严格小于
      ``((radius + margin) / res) ** 2`` 且该邻居是墙，就把当前格标成不可通行；
    - 返回的掩码里 ``True`` 表示「可通行」。

    提示：初始化 ``mask = grid.free.copy()``，然后只把「墙附近」的格子改 False。
    注意越界要当成墙处理（本图的边界本来就有墙，但循环仍要判越界，
    因为 R 可能大于 1）。

    返回
    ----
    ``np.ndarray``，dtype 为 ``bool``，``True`` = 机器人中心可以在这里。
    """
    raise NotImplementedError("请先实现 brute_force_mask()")


# ============================================================================
# 3. 主流程
# ============================================================================
def main() -> int:
    print("=" * 78)
    print(" 作业 2：暴力圆盘膨胀 vs 距离变换")
    print("=" * 78)
    print(f" 参数：ROBOT_RADIUS={ROBOT_RADIUS} m，PLANNING_MARGIN={PLANNING_MARGIN} m，"
          f"GRID_RES={GRID_RES} m")
    r_cells = (ROBOT_RADIUS + PLANNING_MARGIN) / GRID_RES
    print(f" 判据：格心到最近墙 >= {ROBOT_RADIUS + PLANNING_MARGIN:.2f} m "
          f"= {r_cells:.2f} 格，即看半径 {math.ceil(r_cells)} 格以内的邻居")

    try:
        small = make_test_grid(SMALL_N, seed=424242)
        big = make_test_grid(TIMING_N, seed=424243)
        t0 = time.perf_counter()
        mine_small = brute_force_mask(small)
        t_brute_small = time.perf_counter() - t0
        t0 = time.perf_counter()
        ref_small = inflation_mask(small)
        t_edt_small = time.perf_counter() - t0
        t0 = time.perf_counter()
        mine_big = brute_force_mask(big)
        t_brute_big = time.perf_counter() - t0
        t0 = time.perf_counter()
        ref_big = inflation_mask(big)
        t_edt_big = time.perf_counter() - t0
    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        return 1

    # ---- 3a. 逐格比对 ----
    diff = np.argwhere(mine_small != ref_small)
    n_diff = int(diff.shape[0])
    print()
    print(f" 1) {SMALL_N}×{SMALL_N} 图逐格比对")
    print(f"    暴力：{int(mine_small.sum())} 个可通行格（{mine_small.mean() * 100:.1f}%）")
    print(f"    EDT ：{int(ref_small.sum())} 个可通行格（{ref_small.mean() * 100:.1f}%）")
    print(f"    不一致：{n_diff} 格")
    if n_diff:
        iy, ix = diff[0]
        print(f"    第一处：({ix}, {iy}) 暴力={bool(mine_small[iy, ix])} "
              f"EDT={bool(ref_small[iy, ix])}，dist={small.dist[iy, ix]:.4f} m")
    # 距离场本身的差：暴力只给 0/1，这里用 EDT 的 dist 说明「差一点就翻面」的格子
    near = np.abs(small.dist - (ROBOT_RADIUS + PLANNING_MARGIN)) < GRID_RES
    print(f"    距判据线不到 1 格的格子：{int(near.sum())} 个"
          f"（这些是最容易被浮点误差翻面的）")

    # ---- 3b. 计时 ----
    def timed(fn, reps: int = REPEATS) -> float:
        ts: list[float] = []
        for _ in range(reps):
            t = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t)
        return float(np.median(ts)) * 1e3

    tb = timed(lambda: brute_force_mask(big))
    # 每次都换一张新图：inflation_mask 读的是缓存好的 dist，复用同一张图会
    # 只测到「读缓存」，把 EDT 测成 0.00 ms（这是个真会踩的坑）。
    te = timed(lambda: inflation_mask(GridMap.from_free(big.free)))
    print()
    print(f" 2) {TIMING_N}×{TIMING_N} 图（{TIMING_N * TIMING_N} 格），各跑 {REPEATS} 次取中位数")
    print(f"    暴力圆盘：{tb:8.1f} ms")
    print(f"    EDT     ：{te:8.2f} ms（每次新建 GridMap，含首次距离变换）")
    print(f"    倍数    ：{tb / te:8.1f}×（约 {math.log10(max(tb / te, 1.0)):.1f} 个数量级）")
    print(f"    每格平均：暴力 {tb * 1e3 / (TIMING_N ** 2):6.2f} µs，"
          f"EDT {te * 1e3 / (TIMING_N ** 2):6.3f} µs")
    print(f"    若对 200 张地图各算一次：暴力 {tb * 200 / 1e3:.1f} s，"
          f"EDT {te * 200 / 1e3:.2f} s")

    ok = (
        n_diff == 0
        and mine_small.shape == ref_small.shape
        and mine_big.shape == ref_big.shape
        and tb > te * 20
    )
    print()
    print(" SELF CHECK（答案写在这里，别只写「是」）")
    print(f"  1. 为什么两种实现必须逐格相等？判据是同一条不等式，"
          f"差的是算法不是定义")
    print(f"  2. 暴力慢在哪？每格要看 {(2 * math.ceil(r_cells) + 1) ** 2} 个方形邻居，"
          f"实测 {tb:.0f} ms")
    print(f"  3. 工程上为什么还敢用 EDT？因为结果是缓存的一次性开销："
          f"{te:.2f} ms ÷ {tb:.0f} ms = 1/{tb / te:.0f}")
    print()
    print(f" [{'PASS' if ok else 'FAIL'}] 判据：与 EDT 掩码 0 格不一致，"
          f"且暴力慢 20 倍以上")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
