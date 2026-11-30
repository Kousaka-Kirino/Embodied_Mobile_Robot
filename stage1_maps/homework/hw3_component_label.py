"""
============================================================================
阶段 1 · 作业 3：手写连通块标记，看清 4 连通与 8 连通差在哪
============================================================================

目标
----
``graph.connected()`` 之所以能一秒判完 200 张图的起终点连通性，是因为它
把「能不能走通」变成了一次连通块标记（connected-component labeling）：
同一块 = 可达，不同块 = 走不到。

这道题要你手写标记，并回答一个具体问题：

    8 连通允许斜着走，会把「只在角上碰到」的两块合成一块。
    这对「机器人能不能过去」是保守还是激进？

原理
----
    两个格子连通，当且仅当存在一条格子链，链上相邻两格都属于掩码。

    4 连通邻居：  (dx, dy) ∈ {(1,0), (-1,0), (0,1), (0,-1)}
    8 连通邻居：  上面 4 个 + {(1,1), (1,-1), (-1,1), (-1,-1)}

    对角相邻的两格 (0,0) 与 (1,1) 之间，机器人要穿过去必须同时擦过
    (0,1) 与 (1,0) 两格 —— 而它们可能是障碍。所以严格的「圆盘子能过」
    其实是 4 连通；8 连通是「质点能过」的判据。

运行
----
    python stage1_maps/homework/hw3_component_label.py

产出
----
    终端：两个玩具例子的 4/8 连通块数、hard 图上与 scipy 的对拍
          （块数、最大块占比、逐格不一致数）、耗时
============================================================================
"""
from __future__ import annotations

import pathlib
import sys
import time
from collections import deque

ROOT = pathlib.Path(__file__).resolve().parents[2]   # homework 是两级
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy import ndimage

from stage0_env.config import ROBOT_RADIUS
from stage1_maps.mapgen import make_map

#: 真实对拍用的图。hard 档障碍最多，越容易分出多个小块。
DEMO_SEED = 2200
DEMO_DIFFICULTY = "hard"
#: 4 连通 / 8 连通的邻居表。写成 (dy, dx) 顺序，和数组下标一致。
N4: tuple[tuple[int, int], ...] = ((1, 0), (-1, 0), (0, 1), (0, -1))
N8: tuple[tuple[int, int], ...] = N4 + ((1, 1), (1, -1), (-1, 1), (-1, -1))


def label_components(mask: np.ndarray, *, eight: bool = True) -> tuple[np.ndarray, int]:
    """8/4 连通块标记。返回 ``(labels, n)``，``labels`` 是 int32，
    背景为 0，第 k 块为 k（k 从 1 开始，和 ``scipy.ndimage.label`` 一致）。

    步骤提示：
        1. 建一个和 mask 同形的 int32 零矩阵 ``labels`` 和计数器 ``n = 0``。
        2. 扫过每一个 mask 为真且 labels 还是 0 的格子：``n += 1``，然后从
           这一格做一次 flood fill，把整块都涂成 n。
        3. flood fill 用显式的 ``deque``，不要递归 —— 400×400 的一整块有
           十几万格，递归必然 RecursionError。
        4. 邻居表用模块级的 ``N8`` / ``N4``，按 ``eight`` 选一个；遍历时
           记得先判 ``0 <= iy < ny and 0 <= ix < nx``。

    自检：一张全 1 的 3×3 掩码，两种连通性都应该返回 1 块、9 格。
    """
    raise NotImplementedError("请先实现 label_components()")


def block_stats(labels: np.ndarray, mask: np.ndarray) -> tuple[int, float, int]:
    """返回 ``(块数, 最大块占掩码面积的比例, 最大块的格数)``。"""
    n = int(labels.max())
    if n == 0 or not mask.any():
        return 0, 0.0, 0
    counts = np.bincount(labels.ravel())[1:]      # 丢掉背景 0
    return n, float(counts.max() / mask.sum()), int(counts.max())


def main() -> int:
    print("=" * 78)
    print(" 作业 3：手写连通块标记，看清 4 连通与 8 连通差在哪")
    print("=" * 78)
    try:
        # ---- 1. 玩具例子 A：2×2 棋盘，只有对角两格 ----
        board = np.array([[True, False], [False, True]])
        print("  1. 2×2 棋盘（只有对角两格是通的）")
        for eight in (False, True):
            lab, n = label_components(board, eight=eight)
            print(f"     {'8' if eight else '4'} 连通：{n} 块，labels = {lab.tolist()}")

        # ---- 2. 玩具例子 B：3 格对角链 ----
        chain = np.zeros((3, 3), dtype=bool)
        for k in range(3):
            chain[k, k] = True
        print("  2. 3×3 里的对角链 (0,0)-(1,1)-(2,2)")
        for eight in (False, True):
            lab, n = label_components(chain, eight=eight)
            print(f"     {'8' if eight else '4'} 连通：{n} 块")

        # ---- 3. 真实地图：与 scipy 对拍 ----
        spec = make_map(DEMO_SEED, DEMO_DIFFICULTY)
        mask = spec.grid.traversable(ROBOT_RADIUS)
        print(f"  3. {DEMO_DIFFICULTY} 图 seed={DEMO_SEED}，掩码 dist >= r = "
              f"{mask.sum()} 格（{mask.sum()/mask.size*100:.1f}%）")
        print("     连通性   我的块数   scipy块数   最大块占比   逐格不一致   耗时")
        all_ok = True
        for eight in (False, True):
            structure = np.ones((3, 3), bool) if eight else None
            t0 = time.perf_counter()
            mine, n_mine = label_components(mask, eight=eight)
            dt = time.perf_counter() - t0
            ref, n_ref = ndimage.label(mask, structure=structure)
            n_bad = int(np.sum((mine > 0) != (ref > 0)))
            # 逐格比较「属于哪一块」没有意义（编号顺序不同），比块内的划分：
            # 只要 mine 与 ref 把同样的格子判成同一块，就等价。这里用最粗
            # 的不一致判据：一块 vs 多块的归属不同 -> 用「块数 + 最大块格数」对拍。
            _, share, big = block_stats(mine, mask)
            _, share_ref, big_ref = block_stats(ref, mask)
            ok = (n_mine == n_ref) and (big == big_ref) and (n_bad == 0)
            all_ok = all_ok and ok
            print(f"     {'8' if eight else '4'} 连通{str(n_mine):>9}{n_ref:>11}"
                  f"{share*100:>11.2f}%{n_bad:>12}{dt*1000:>8.0f}ms")
        print(f"     判据：块数一致 + 最大块格数一致 + 掩码内外不一致 0 格 ｜ "
              f"{'[PASS]' if all_ok else '[FAIL]'}")

        # ---- 4. 差别有多大：4 连通比 8 连通多分出来几块 ----
        _, n4 = label_components(mask, eight=False)
        _, n8 = label_components(mask, eight=True)
        print(f"  4. 同一张掩码：4 连通 {n4} 块，8 连通 {n8} 块，"
              f"差 {n4 - n8} 块（这些就是「只在角上碰到」的碎片）")
        if not all_ok:
            return 1
    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        print("  提示：外层双循环找种子，内层 deque 做 flood fill；邻居表用 N4/N8")
        return 1

    print("-" * 78)
    print(" SELF CHECK（答案写在这里，别只写「是」）")
    print("  1. 4 连通为什么更接近「圆盘机器人真的能过去」？")
    print("  2. label 的编号顺序和块的几何位置有关吗？为什么不能直接比编号？")
    print("  3. 如果 8 连通判定「起终点连通」，会不会出现实际过不去的情况？举一个格子级的例子。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
