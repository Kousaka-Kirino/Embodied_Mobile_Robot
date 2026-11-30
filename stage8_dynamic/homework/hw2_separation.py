"""==============================================================================
阶段 8 · 作业 2：两个人挤在一起，各退一步要退到哪
==============================================================================

目标
----
写一个 ``separate_once()``：找出**最近的一对**行人，如果两人距离小于
「两人的肩宽」，就各退一半，让开这半个缝——但**退到墙里不算数**。

这是 ``stage8_dynamic/pedestrian.py`` 里 ``_separate()`` 的核心一行，
也是整个阶段里唯一一处「行人之间直接协商」的地方（其余都是各走各的）。

原理
----
两个人重叠的深度是

    overlap = target - ‖p_i - p_j‖          （target = 2·PED_RADIUS + 0.02）

各退一半，就是各沿连线走 ``overlap / 2``：

    p_i' = p_i - (overlap / 2) · u
    p_j' = p_j + (overlap / 2) · u          （u 是从 i 指向 j 的单位向量）

两个约束：

1. **只退一半**——退多了两人会从「太近」变成「太远」，下一轮还得往回走；
2. **落地才接受**——候选点在墙里就**整对不动**，不能「一个退一个不退」，
   那样会把挤在一起的两个人变成一个贴墙、一个挡路。

为什么 ``target`` 比 ``2·PED_RADIUS`` 大 0.02：等于半径时两人刚好相切，
下一拍的浮点误差会让他们又变回「重叠」，于是每一拍都在做一次无意义的分离。
多 2 cm 是给这个来回留的**滞回带**。

注意：一次只处理**一对**，所以这是一次**逐步松弛**，不是一次求解——人越多收敛越慢：
4 个人 5 轮就散开，6 个人要几十轮还未必到 0.52（推开最近的一对，常常让另一对
变近）。模块里每拍只做 4 轮，是因为下一拍还会再做 4 轮。

运行
----
    python stage8_dynamic/homework/hw2_separation.py

产出
----
终端：
    1) 6 个点从挤成一团到散开的过程表（轮次 / 最近一对 / 移动点数 / 分开前 d）
    2) 三组对照：已经分开的不能再动、全被墙挡住时一对都不动、只挡住一半时也不许单边挪
    3) 一条 [PASS] 判据行与三问 SELF CHECK
"""
from __future__ import annotations

import math
import pathlib
import sys
from typing import Callable

ROOT = pathlib.Path(__file__).resolve().parents[2]      # homework 是两级
sys.path.insert(0, str(ROOT))

import numpy as np

from stage0_env.config import PED_RADIUS
from stage1_maps.mapgen import make_map
from stage8_dynamic.pedestrian import PED_SEPARATION

# ==== 1. 常量 ====
#: 分离目标距离（米）。模块里的写法是 ``2·PED_RADIUS + 0.02``，这里复用同一个数。
TARGET = PED_SEPARATION + 0.02
#: 参与分离的行人数。取 4：再多，单对贪心松弛要几十轮才收敛（见「原理」末段）。
N_PEDS = 4
#: 初始撒点范围（米）：在这 0.60×0.60 的方框里撒 4 个人，一定会挤。
SPREAD = 0.30
#: 最多做几轮。模块里每拍 4 轮；这里放到 12 轮，是为了看清「收敛」而不是「跑完」。
MAX_ROUNDS = 12
#: 判据：「已经分开」的对照组，最小间距必须大于这个数。
SPREAD_MIN = 0.70


# ==== 2. 待实现 ====
def separate_once(
    positions: np.ndarray,
    radius: float,
    grid_free: Callable[[np.ndarray], bool],
    *,
    target: float = TARGET,
) -> tuple[np.ndarray, int, float]:
    """对最近的一对做一次分离。

    要求
    ----
    - ``positions`` 形状 ``(N, 2)``；返回**新的**数组，不许就地改入参；
    - 找最近的一对（i, j），算 ``d = ‖p_i - p_j‖``；
    - ``d >= target``：什么都不做，返回 ``(原样副本, 0, d)``；
    - ``d < target``：双方各沿连线退 ``(target - d) / 2``；
    - 两个候选点都必须 ``grid_free(p)`` 为真才**同时**接受；
      只要有一个不通过，这一对**都不动**（不许只挪一边）；
    - 返回 ``(新数组, 移动的点数, 分离前的最近距离)``。

    提示：``np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=-1)``
    就是 N×N 的距离矩阵，对角线是 0，记得挖掉（否则最近的一对永远是自己和自己）。
    挖法：``d = d + np.eye(N) * 1e9``。
    """
    raise NotImplementedError("请先实现 separate_once()")


# ==== 3. 主流程 ====
def min_pair(positions: np.ndarray) -> tuple[float, int, int]:
    """返回 (最近距离, i, j)。空数组或单点返回 (inf, -1, -1)。"""
    n = len(positions)
    if n < 2:
        return float("inf"), -1, -1
    d = np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=-1)
    d = d + np.eye(n) * 1e9            # 自己和自己不相干
    i, j = np.unravel_index(int(np.argmin(d)), d.shape)
    return float(d[i, j]), int(i), int(j)


def make_free(grid, radius: float = PED_RADIUS) -> Callable[[np.ndarray], bool]:
    """把地图包成一个「这个点站得下吗」的函数。"""
    def grid_free(p: np.ndarray) -> bool:
        x, y = float(p[0]), float(p[1])
        if not grid.in_bounds_xy(x, y):
            return False
        return float(grid.clearance(x, y)) >= radius
    return grid_free


def clump(center: np.ndarray, seed: int, spread: float, n: int,
          *, max_pair: float = 0.40) -> np.ndarray:
    """在 center 周围撒 n 个点，直到最近一对小于 max_pair（这个不用你写）。

    用固定 seed 的 ``default_rng``：同一 seed 每次都撒出同样的点，
    所以「跑出来是什么样」里的数字可以被复现。
    """
    rng = np.random.default_rng(seed)
    pts = center + rng.uniform(-spread, spread, (n, 2))
    for _ in range(50):
        if min_pair(pts)[0] < max_pair:
            return pts
        pts = center + rng.uniform(-spread, spread, (n, 2))
    return pts


def scale_about(pts: np.ndarray, center: np.ndarray, factor: float) -> np.ndarray:
    """以 center 为中心把点云放大 factor 倍：所有两点间距离同比例放大。"""
    return center + (pts - center) * factor


def open_center(grid) -> np.ndarray:
    """找一块空地的中心（净空最大的自由格），用来撒点。"""
    free = grid.free
    ny, nx = free.shape
    best = (-1.0, 0.0, 0.0)
    for iy in range(ny):
        for ix in range(nx):
            if not free[iy, ix]:
                continue
            x, y = grid.world_of(ix, iy)
            c = float(grid.clearance(x, y))
            if c > best[0]:
                best = (c, float(x), float(y))
    return np.asarray(best[1:], dtype=float)


def all_legal(positions: np.ndarray, grid_free: Callable[[np.ndarray], bool]) -> bool:
    return all(grid_free(p) for p in np.atleast_2d(positions))


def main() -> int:
    print("=" * 78)
    print(" 作业 2：两个人挤在一起，各退一步要退到哪")
    print("=" * 78)
    print()

    try:
        spec = make_map(2326, "dynamic")
        grid = spec.grid
        grid_free = make_free(grid)

        # ---- 3.1 六个人挤在一小团里 ----
        center = open_center(grid)
        positions = clump(center, 2326, SPREAD, N_PEDS)
        d0, i0, j0 = min_pair(positions)

        print(f" 地图 seed={spec.seed}（{spec.difficulty}），空地中心 "
              f"({center[0]:.3f}, {center[1]:.3f})，净空 "
              f"{float(grid.clearance(center[0], center[1])):.3f} m")
        print(f" {N_PEDS} 个人撒在 ±{SPREAD:.2f} m 的方框里；最近一对 "
              f"{d0:.3f} m（第 {i0} 与第 {j0} 个）；目标 {TARGET:.3f} m")
        print()
        print(f"   {'轮次':>4}{'最近一对':>12}{'移动点数':>10}{'分开前 d':>12}")
        print("   " + "-" * 74)
        print(f"   {0:>4}{d0:>10.3f} m{0:>10d}{d0:>10.3f} m")

        cur = positions.copy()
        rounds = 0
        rows: list[tuple[int, float, int, float]] = []
        for k in range(1, MAX_ROUNDS + 1):
            cur, moved, before = separate_once(cur, PED_RADIUS, grid_free)
            rounds = k
            d_now, _, _ = min_pair(cur)
            rows.append((k, d_now, moved, before))
            if d_now >= TARGET - 1e-9:
                break
        for k, d_now, moved, before in rows[:8]:
            print(f"   {k:>4}{d_now:>10.3f} m{moved:>10d}{before:>10.3f} m")
        if len(rows) > 8:
            print(f"   …（共 {len(rows)} 轮，只列出前 8 行）")

        d_end, _, _ = min_pair(cur)
        legal = all_legal(cur, grid_free)

        # ---- 3.2 已经分开的：一拍都不许动 ----
        factor = SPREAD_MIN / max(d0, 1e-9)
        apart = scale_about(positions, center, factor)
        d_apart, _, _ = min_pair(apart)
        apart2, moved2, _ = separate_once(apart, PED_RADIUS, grid_free)
        still = bool(np.array_equal(apart2, apart)) and moved2 == 0

        # ---- 3.3 墙：全挡 vs 只挡一半 ----
        pair = np.asarray([[0.0, 0.0], [0.30, 0.0]], dtype=float)
        _, moved3, before3 = separate_once(pair, PED_RADIUS, lambda p: False)
        blocked_ok = moved3 == 0

        def only_left(p: np.ndarray) -> bool:
            return bool(p[0] < 0.0)

        half, moved4, _ = separate_once(pair, PED_RADIUS, only_left)
        half_ok = moved4 == 0 and bool(np.array_equal(half, pair))

        print()
        print(f"   已经分开的一组（最近 {d_apart:.3f} m ≥ {TARGET:.3f} m）："
              f"移动 {moved2} 个点，逐位不变 {still}")
        print(f"   全被墙挡住（两点相距 {before3:.3f} m）：移动 {moved3} 个点，"
              f"一对都不动 {blocked_ok}")
        print(f"   只挡住左边一半：移动 {moved4} 个点，右侧也不许单独挪 "
              f"{half_ok}——不然会变成「一个贴墙、一个挡路」")

        print()
        ok = (0 < rounds < MAX_ROUNDS
              and d_end >= TARGET - 1e-9
              and legal
              and still
              and blocked_ok
              and half_ok)

        print(" SELF CHECK（答案写在这里，别只写「是」）")
        print(f"  1. 为什么目标是 {TARGET:.2f} m 而不是 {2 * PED_RADIUS:.2f} m（两人刚好相切）？"
              f"相切意味着 d = target 时「不重叠也不算分开」，下一拍的浮点抖动会让两人"
              f"又落回重叠，于是每一拍都白跑一次分离；多 0.02 m 就是给这个抖动留的滞回带。")
        print(f"  2. 为什么两个候选点必须同时接受？因为分开的对象是「这一对」："
              f"只挪一个，另一个还在原地，距离只减半，而且被挪的那个可能贴到墙上"
              f"（实测这一组从 {d0:.3f} m 到 {d_end:.3f} m，用了 {rounds} 轮）。")
        print(f"  3. 为什么「已经分开就不动」要和「分开」一起测？分离是个只该在必要时"
              f"发生的动作：分开的组被挪一下，轨迹会抖，而且会把行人推离 A* 路径，"
              f"下一拍又得重新规划——实测移动 {moved2} 个点。")
        print()
        print(f" [{'PASS' if ok else 'FAIL'}] 判据：{rounds} 轮后最近一对 "
              f"{d_end:.3f} m ≥ {TARGET:.3f} m（且未用满 {MAX_ROUNDS} 轮）；"
              f"{N_PEDS} 个点全部站得下 {legal}；已分开组移动 {moved2} 个点；"
              f"全挡/半挡分别移动 {moved3}/{moved4} 个点")
        return 0 if ok else 1

    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        print(" 提示：先写「算 N×N 距离矩阵、挖掉对角线、取 argmin」，再写「各退一半」，"
              "最后加「两个都通过才接受」这一条——第三条是这道题的全部难度。")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
