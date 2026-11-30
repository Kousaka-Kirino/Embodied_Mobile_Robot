"""
============================================================================
阶段 4 · 作业 4：把 200 个点拉成 4 个点 —— string pulling
============================================================================

目标
----
A* 输出的是「一格一格」的路径：在 400×400 的地图上，一条 10 米的路能有
200 多个点，每个点都对应一次「减速—转向」。这道题要求你自己实现：

  1) `line_of_sight`：两点之间的线段是否整段落在可通行区；
  2) 贪心拉直：从当前点出发，尽量连到最远的、看得见的那个点。

然后在 9 张真实地图上量三件事：点数、长度、转角总和。

原理
----
    拉直（string pulling）的贪心规则：

        当前点 i，从路径末尾往回找第一个 j，使 LOS(i, j) 成立；
        把 j 接在输出里，令 i = j，重复到终点。

    「往回找第一个」= 找**最远**的可见点，所以每段都尽可能长。它不保证
    全局最优（真正的捷径图问题是另一套算法），但复杂度 O(n²) 次 LOS，
    在 n≈200 时完全够用。

    两个必须记住的细节：

      * LOS 必须在**膨胀后**的掩码上做。用原始墙图，线段可以贴着墙角
        擦过去——画出来好看，车开不过去。
      * 采样步长要小于一格（本项目用 0.5 格）。步长等于一格时，
        线段可能从两个采样点之间「跨过」一个障碍格。

运行
----
    python stage4_astar/homework/hw4_string_pulling.py

产出
----
    终端：
      1) 9 张地图（easy/medium/hard 各 3）上，原始路径与拉直路径的
         点数 / 长度 / 转角总和 / 最大单转角对照表
      2) 合计与平均降幅
      3) 拉直后逐段重采样，最小净空
============================================================================
"""
from __future__ import annotations

import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]   # homework 是两级
sys.path.insert(0, str(ROOT))

import numpy as np

from stage0_env.config import GRID_RES, ROBOT_RADIUS
from stage1_maps.mapgen import make_map
from stage4_astar.astar import PLANNING_MARGIN, inflation_mask, path_metrics, plan

#: 采样步长 = 半格。大于一格会漏掉障碍。
SAMPLE_STEP = 0.5
#: 9 张地图：三档难度各 3 张。
MAP_SEEDS: tuple[tuple[str, int], ...] = (
    *(("easy", s) for s in range(2300, 2303)),
    *(("medium", s) for s in range(2310, 2313)),
    *(("hard", s) for s in range(2320, 2323)),
)


# ============================================================================
# 1. 视线检测
# ============================================================================
def line_of_sight(
    mask: np.ndarray,
    a: tuple[float, float],
    b: tuple[float, float],
    res: float = GRID_RES,
) -> bool:
    """线段 ``a -> b`` 是否整段落在 ``mask`` 为 True 的格子里。

    要求
    ----
    - 采样点数 ``n = max(2, ceil(dist / (SAMPLE_STEP * res)) + 1)``；
    - 用 ``np.linspace(0, 1, n)`` 在 ``a``、``b`` 之间取点；
    - 每个采样点 ``(x, y)`` 映射到格子 ``(int(x / res), int(y / res))``
      （向下取整，与 ``GridMap.cell_of`` 一致）；
    - 任一点越界或 ``mask[iy, ix]`` 为 False，立即返回 ``False``；
    - 全部通过返回 ``True``。端点本身在掩码里是 True（调用方保证）。

    提示：别只检查两个端点，也别用「格子连线」（Bresenham）代替采样——
    那套算法在斜率为无理数时同样会漏格，而且更难解释清楚。
    """
    raise NotImplementedError("请先实现 line_of_sight()")


# ============================================================================
# 2. 贪心拉直
# ============================================================================
def smooth_path(
    path: np.ndarray,
    mask: np.ndarray,
    res: float = GRID_RES,
) -> np.ndarray:
    """把 ``(k, 2)`` 的路径点数组拉直，返回新的 ``(m, 2)`` 数组。

    要求
    ----
    - ``len(path) <= 2`` 时原样返回副本；
    - 从 ``i = 0`` 开始，令 ``j = len(path) - 1`` 往回试，
      找到第一个 ``line_of_sight(mask, path[i], path[j], res)`` 为真的 j；
    - 把 ``path[j]`` 接到输出里，``i = j``，直到 ``i == len(path) - 1``；
    - 返回 ``np.asarray(out, dtype=float)``；
    - **不要**在这里做平滑插值（样条/贝塞尔），那是阶段 5 的事；
      本题只做「删点」。

    提示：内层 ``while j > i + 1 and not LOS(...): j -= 1``，
    这样至少保留相邻点，避免死循环。
    """
    raise NotImplementedError("请先实现 smooth_path()")


# ============================================================================
# 3. 主流程
# ============================================================================
def main() -> int:
    print("=" * 78)
    print(" 作业 4：string pulling —— 200 个点拉成几个点")
    print("=" * 78)
    print(f" 图：{len(MAP_SEEDS)} 张（easy/medium/hard 各 3），"
          f"膨胀半径 {ROBOT_RADIUS + PLANNING_MARGIN:.2f} m，采样步长 {SAMPLE_STEP} 格")

    rows: list[tuple[str, int, dict[str, float], dict[str, float], float]] = []
    try:
        for diff, seed in MAP_SEEDS:
            spec = make_map(seed, diff)
            mask = inflation_mask(spec.grid)
            result = plan(spec.grid, spec.start, spec.goal)
            raw = np.asarray(result.path, dtype=float)
            smooth = smooth_path(raw, mask, spec.grid.res)
            m_raw = path_metrics(raw)
            m_new = path_metrics(smooth)

            # 拉直后的每一段，重新按半格采样，统计最小净空（米）
            clear = math.inf
            for p, q in zip(smooth[:-1], smooth[1:]):
                dist = float(np.hypot(*(q - p)))
                n = max(2, int(math.ceil(dist / (SAMPLE_STEP * spec.grid.res))) + 1)
                for t in np.linspace(0.0, 1.0, n):
                    x, y = p + t * (q - p)
                    ix = min(spec.grid.nx - 1, max(0, int(x / spec.grid.res)))
                    iy = min(spec.grid.ny - 1, max(0, int(y / spec.grid.res)))
                    clear = min(clear, float(spec.grid.dist[iy, ix]))
            rows.append((diff, seed, m_raw, m_new, clear))
            print(f"    {diff:<7}{seed:>5}  原始 {m_raw['n_points']:3.0f} 点 / "
                  f"{m_raw['length']:6.3f} m / {m_raw['total_turn_deg']:6.1f}°   →   "
                  f"拉直 {m_new['n_points']:2.0f} 点 / {m_new['length']:6.3f} m / "
                  f"{m_new['total_turn_deg']:5.1f}°，净空 {clear:.3f} m")
    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        return 1

    n_raw = sum(r[2]["n_points"] for r in rows)
    n_new = sum(r[3]["n_points"] for r in rows)
    len_raw = sum(r[2]["length"] for r in rows)
    len_new = sum(r[3]["length"] for r in rows)
    turn_raw = sum(r[2]["total_turn_deg"] for r in rows)
    turn_new = sum(r[3]["total_turn_deg"] for r in rows)
    print()
    print(f" 1) 点数：{n_raw:.0f} → {n_new:.0f}（降到 {n_new / n_raw * 100:.1f}%，"
          f"平均 {n_raw / len(rows):.0f} → {n_new / len(rows):.1f}）")
    print(f" 2) 长度：{len_raw:.3f} → {len_new:.3f} m（缩短 {len_raw - len_new:.3f} m，"
          f"{(1 - len_new / len_raw) * 100:.1f}%）")
    print(f" 3) 转角总和：{turn_raw:.0f}° → {turn_new:.0f}°"
          f"（降到 {turn_new / turn_raw * 100:.1f}%）；"
          f"最大单转角 {max(r[2]['max_turn_deg'] for r in rows):.0f}° → "
          f"{max(r[3]['max_turn_deg'] for r in rows):.0f}°")
    print(f" 4) 拉直后全程最小净空：{min(r[4] for r in rows):.3f} m "
          f"（阈值 {ROBOT_RADIUS + PLANNING_MARGIN:.2f} m）")

    ok = (
        bool(rows)
        and n_new <= n_raw / 5
        and len_new <= len_raw + 1e-9
        and turn_new < turn_raw
        and min(r[4] for r in rows) >= ROBOT_RADIUS + PLANNING_MARGIN - 1e-9
    )
    print()
    print(" SELF CHECK（答案写在这里，别只写「是」）")
    print(f"  1. 为什么贪心能从末尾往回找？因为 LOS 有传递性吗？——没有，"
          f"所以每次都要重测，靠的是「尽量长」而不是「一次算到底」")
    print(f"  2. 拉直后长度为什么不会变长？弦长 ≤ 折线长（三角不等式）")
    print(f"  3. 如果 LOS 用原始墙图，会在哪一步出错？贴着墙角画出直线，"
          f"净空 {min(r[4] for r in rows):.2f} m 会掉到 0 附近")
    print()
    print(f" [{'PASS' if ok else 'FAIL'}] 判据：点数降到 1/5 以下、长度不增、"
          f"转角下降、最小净空 ≥ {ROBOT_RADIUS + PLANNING_MARGIN:.2f} m")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
