"""
============================================================================
阶段 1 · 作业 2：自己写一遍距离场（多源 BFS 与倒角变换）
============================================================================

目标
----
``grid.dist`` 一行 ``distance_transform_edt(self.free) * self.res`` 就出来了，
正因为太短，很容易把它当成魔法。这道题用两种最朴素的办法重算一遍：

* 多源 BFS（breadth-first search）：只在 4 个正交方向走，每步代价 1；
* 倒角变换（chamfer distance transform）：允许斜着走，斜步代价 √2。

然后和 scipy 的结果逐格对比，你要亲手量出「欧氏距离的近似为什么一定会
偏大」，以及偏大多少。

原理
----
    欧氏距离：      d = min_p ||c - p||₂              （p 取所有障碍格）
    4 邻域 BFS：    d ≈ res · (|dx| + |dy|)           （曼哈顿距离）
    8 邻域倒角：    d ≈ res · (max(|dx|,|dy|) + (√2-1)·min(|dx|,|dy|))

    三者在对角线上差得最明显。取偏移 (2,1) 格（dx=2, dy=1）：

        欧氏   √5            = 2.2361 格 = 0.1118 m
        4 邻域 2+1           = 3.0000 格 = 0.1500 m   （+34%）
        倒角   2+1·(√2-1)?   实际走 1 直 + 1 斜 = 1+√2 = 2.4142 格 = 0.1207 m（+8%）

    「近似」的方向是固定的：格上的路径长度永远 >= 直线距离，所以两种
    近似都只会**高估**净空 —— 对安全是好事（保守），对难度统计是坏事
    （会把窄通道算得比实际宽，让地图看起来更容易通过）。

运行
----
    python stage1_maps/homework/hw2_edt_by_floodfill.py

产出
----
    终端：单格解析检验、hard 图上两种近似与 scipy 的逐格误差、
          最大误差出现的位置、耗时对比
============================================================================
"""
from __future__ import annotations

import math
import pathlib
import sys
import time
from collections import deque

ROOT = pathlib.Path(__file__).resolve().parents[2]   # homework 是两级
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy import ndimage

from stage0_env.config import GRID_RES
from stage1_maps.mapgen import make_map

#: 用哪张图做误差统计。hard 档的通道最窄，误差最容易暴露。
DEMO_SEED = 2200
DEMO_DIFFICULTY = "hard"
#: 判据一：倒角变换的平均误差上限（米）= 0.3 个格子。它是两种近似里更好的那个。
TOL_CHAMFER_MEAN = 0.015
#: 判据二：4 邻域 BFS 的平均误差上限（米）= 1 个格子。曼哈顿距离天生粗糙，
#: 它的误差量级就是「一个格子」，这条线只是防止你把它写成了别的算法。
TOL_BFS_MEAN = 0.050
#: 判据三：倒角至少要比 BFS 准 3 倍，否则「多花一遍扫描换 √2」不值得。
MIN_IMPROVE = 3.0
#: 无穷大。用 np.inf 而不是 1e9，算错了会立刻出 nan 而不是悄悄变成 1e9。
INF = float("inf")


def floodfill_dist(free: np.ndarray, res: float) -> np.ndarray:
    """4 邻域多源 BFS：返回每格到最近障碍的**步数 × res**（米）。

    障碍格自身为 0，地图外视为不存在的格子（不要从边界外扩散）。

    步骤提示：
        1. 先把队列塞满所有障碍格的展平下标，d[障碍] = 0。
        2. 出队一格，看它的上/下/左/右四个邻居：如果邻居是自由格且还没
           被访问过，d[邻居] = d[当前] + res，然后入队。
        3. 用 ``deque`` 而不是 ``list.pop()``：BFS 要先进先出，用栈就变成
           深度优先，算出来的不是最短步数。
        4. 用展平下标（``iy * nx + ix``）进出队列，比存 (iy, ix) 元组快。

    自检：一张全空的 5×5 图（没有障碍）应该返回全 inf —— 没有源就没有距离。
    """
    raise NotImplementedError("请先实现 floodfill_dist()")


def chamfer_dist(free: np.ndarray, res: float) -> np.ndarray:
    """8 邻域倒角变换：两遍扫描（前向 + 后向），斜步代价 √2。

    步骤提示：
        1. 前向：从左上往右下扫，每格看左、上、左上、右上四个邻居，
           直邻居 +res，对角邻居 +√2·res，取代价最小的。
        2. 后向：从右下往左上扫，看右、下、右下、左下四个邻居，规则同上。
        3. 两遍是必需的：前向只能把「左上方向的障碍」影响传下去，来自
           右下的影响要等后向那遍。只做一遍会得到一张方向性很强的图。
        4. 纯 Python 双循环在 400×400 上实测约 0.27 秒，够用；想快就把它改成
           按行的小循环 + ``np.minimum.accumulate``，那是可选的加分项。

    自检：一张只有正中一格障碍的图，(2,1) 偏移处应该得到 (1+√2)·res。
    """
    raise NotImplementedError("请先实现 chamfer_dist()")


def err_stats(mine: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    """只在有限值（有障碍可达）的格子上统计误差。"""
    ok = np.isfinite(ref) & np.isfinite(mine)
    diff = mine[ok] - ref[ok]
    return {
        "n": float(ok.sum()),
        "mean_abs": float(np.abs(diff).mean()),
        "max_abs": float(np.abs(diff).max()),
        "mean_signed": float(diff.mean()),
        "over_frac": float((diff > 1e-9).mean()),
    }


def main() -> int:
    print("=" * 78)
    print(" 作业 2：自己写一遍距离场（多源 BFS 与倒角变换）")
    print("=" * 78)
    try:
        # ---- 1. 单格解析检验：偏移 (2, 1) 格 ----
        tiny = np.ones((9, 9), dtype=bool)
        tiny[4, 4] = False
        d_ref = ndimage.distance_transform_edt(tiny) * GRID_RES
        d_bfs = floodfill_dist(tiny, GRID_RES)
        d_chf = chamfer_dist(tiny, GRID_RES)
        iy, ix = 4 + 2, 4 + 1
        ideal = math.sqrt(5.0) * GRID_RES
        print("  1. 单格解析检验：障碍在中心，看偏移 (dx=2, dy=1) 那一格")
        print(f"     解析值 sqrt(5)*res = {ideal:.4f} m")
        print(f"     scipy  = {d_ref[iy, ix]:.4f} m")
        print(f"     4 邻域 = {d_bfs[iy, ix]:.4f} m  "
              f"误差 {d_bfs[iy, ix] - ideal:+.4f} m")
        print(f"     倒角   = {d_chf[iy, ix]:.4f} m  "
              f"误差 {d_chf[iy, ix] - ideal:+.4f} m")

        # ---- 2. 真实地图上的逐格误差 ----
        spec = make_map(DEMO_SEED, DEMO_DIFFICULTY)
        free = spec.grid.free
        ref = spec.grid.dist.astype(np.float64)
        t0 = time.perf_counter()
        bfs = floodfill_dist(free, spec.grid.res)
        t_bfs = time.perf_counter() - t0
        t0 = time.perf_counter()
        chf = chamfer_dist(free, spec.grid.res)
        t_chf = time.perf_counter() - t0
        print(f"  2. {DEMO_DIFFICULTY} 图 seed={DEMO_SEED}："
              f"{free.shape[1]}×{free.shape[0]} 格，障碍 {int((~free).sum())} 格")
        rows = (("4 邻域 BFS", err_stats(bfs, ref)), ("8 邻域倒角", err_stats(chf, ref)))
        print("     近似        平均|误差|   最大|误差|   平均有符号误差   偏高格占比")
        for name, st in rows:
            print(f"     {name:<12}{st['mean_abs']*1000:8.3f}mm "
                  f"{st['max_abs']*1000:9.3f}mm {st['mean_signed']*1000:+14.3f}mm "
                  f"{st['over_frac']*100:13.1f}%")

        # ---- 3. 最大误差出现在哪：一定是斜着走的地方 ----
        for name, mine in (("4 邻域 BFS", bfs), ("8 邻域倒角", chf)):
            diff = np.where(np.isfinite(mine) & np.isfinite(ref), mine - ref, -np.inf)
            iy, ix = np.unravel_index(int(np.argmax(diff)), diff.shape)   # (行, 列)
            wx, wy = spec.grid.world_of(int(ix), int(iy))
            print(f"  3. {name} 最大误差 {diff[iy, ix]*1000:+.1f} mm 在格 "
                  f"({ix}, {iy}) ≈ 世界 ({wx:.2f}, {wy:.2f})："
                  f"近似 {mine[iy, ix]:.4f} m vs 真值 {ref[iy, ix]:.4f} m")

        # ---- 4. 耗时：为什么工程上直接用 scipy ----
        t0 = time.perf_counter()
        _ = ndimage.distance_transform_edt(free) * GRID_RES
        t_scipy = time.perf_counter() - t0
        print(f"  4. 耗时：BFS {t_bfs*1000:.0f} ms ｜ 倒角 {t_chf*1000:.0f} ms ｜ "
              f"scipy {t_scipy*1000:.1f} ms（慢 {t_bfs/t_scipy:.0f}× / {t_chf/t_scipy:.0f}×）")

        ratio = rows[0][1]["mean_abs"] / max(rows[1][1]["mean_abs"], 1e-12)
        ok = (rows[0][1]["mean_abs"] <= TOL_BFS_MEAN
              and rows[1][1]["mean_abs"] <= TOL_CHAMFER_MEAN
              and ratio >= MIN_IMPROVE)
        print(f"  判据：BFS 平均误差 <= {TOL_BFS_MEAN*1000:.0f} mm、倒角 <= "
              f"{TOL_CHAMFER_MEAN*1000:.0f} mm、倒角比 BFS 准 >= {MIN_IMPROVE:.0f}× ｜ "
              f"{'[PASS]' if ok else '[FAIL]'}（实测 {ratio:.2f}×）")

        if not ok:
            return 1
    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        print("  提示：BFS 用 deque 从所有障碍格同时出发；倒角扫描两遍别只做一遍")
        return 1

    print("-" * 78)
    print(" SELF CHECK（答案写在这里，别只写「是」）")
    print("  1. 两种近似的误差为什么一定是正数（只会高估净空）？")
    print("  2. 4 邻域的最大误差出现在什么方向？倒角把它压到了多少？")
    print("  3. 如果拿这张「偏大的距离场」去判可通行，地图会变松还是变严？为什么？")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
