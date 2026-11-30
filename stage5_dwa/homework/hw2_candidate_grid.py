"""
============================================================================
阶段 5 · 作业 2：手撒 135 条候选（★★☆）
============================================================================
目标
----
`sample_controls` 只做三件事：拉网格、拼候选、去重保序。但每一件都有坑：

    1. 网格是 9 行 × 15 列 = 135 条，行优先（v 在外层、ω 在内层）；
    2. 当前速度 (v, ω) 要作为第 136 条塞进去 —— 否则「保持上一拍」这个
       选项不存在，控制器会在两个候选之间来回跳；
    3. 如果当前速度恰好落在网格点上，塞进去会重复，必须去重；
       去重还不能打乱顺序（np.unique 默认会把行排序，那是另一个 bug）。

这道题不用 `sample_controls`，手写一遍，再和真源在 4 种 include 情形下
逐位对照，并验证「保序」：去重后前 135 行与不带 include 时完全一致。

原理
----
    vs = linspace(v_lo, v_hi, 9)      # 0, 0.01875, ..., 0.150
    ws = linspace(w_lo, w_hi, 15)     # -0.3, -0.2571, ..., +0.3

    meshgrid(vs, ws, indexing="ij") 得到 (9, 15) 的 (v, ω) 网格，
    ravel 之后第 k 行 = (vs[k // 15], ws[k % 15])，所以 v 单调不减。

    include 只有在窗口内（允许 1e-9 的浮点误差）才追加，否则丢弃：
    窗口是物理约束，不是建议。

运行
----
    python stage5_dwa/homework/hw2_candidate_grid.py

产出
----
    终端：网格尺寸与首末行、4 种 include 的条数、与真源的逐位对比、
          保序检查、一行 [PASS]/[FAIL]
============================================================================
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]   # homework 是两级
sys.path.insert(0, str(ROOT))

import numpy as np

from stage0_env.config import CONTROL_DT, DWA_N_V, DWA_N_W
from stage5_dwa.window import Window, dynamic_window, sample_controls

#: 静止起步的窗口：v∈[0, 0.150]，ω∈[-0.300, 0.300]。
WIN: Window = dynamic_window(0.0, 0.0, CONTROL_DT)
#: include 用例：(名字, 点, 期望条数)。
INCLUDES: tuple[tuple[str, tuple[float, float], int], ...] = (
    ("不带 include", (0.0, 0.0), 135),
    ("网格点上 (0.075, 0.000)", (0.075, 0.000), 135),
    ("网格内偏一点 (0.075, 0.020)", (0.075, 0.020), 136),
    ("窗口外 (0.300, 0.000)", (0.300, 0.000), 135),
)
#: 去重时保留几位小数（真源用 9 位）。
ROUND_DECIMALS = 9
#: include 判「在窗口内」的浮点容差。
EDGE_EPS = 1e-9


def my_sample_controls(
    win: Window,
    *,
    n_v: int = DWA_N_V,
    n_w: int = DWA_N_W,
    include: tuple[float, float] | None = None,
) -> np.ndarray:
    """手写候选网格，返回 (N, 2) 的 float 数组，**保序**。

    提示
    ----
    - `np.meshgrid(vs, ws, indexing="ij")` 的第一个下标跟着 v 走，
      这样 `ravel()` 之后 v 才是外层循环；
    - 拼 include 用 `np.vstack([stack, [[v, w]]])`，注意先判窗口；
    - 去重：把每行 `np.round(..., ROUND_DECIMALS)` 当 key，
      `np.unique(key, axis=0, return_index=True)` 拿每个 key 首次出现的下标，
      `np.sort(first)` 恢复原顺序，再用它去索引原始数组；
    - 别用 `np.unique(stack, axis=0)` 直接返回 —— 它会按字典序排序。

    返回
    ----
    shape `(N, 2)`，第 0 列是 v、第 1 列是 ω；无 include 时 N=135。
    """
    raise NotImplementedError("请先实现 my_sample_controls()")


def include_table() -> list[dict[str, object]]:
    """对 INCLUDES 逐条跑手写与真源，返回对照行。"""
    rows: list[dict[str, object]] = []
    base = my_sample_controls(WIN, include=None)
    for name, point, expect in INCLUDES:
        inc = None if name == "不带 include" else point
        mine = my_sample_controls(WIN, include=inc)
        ref = sample_controls(WIN, include=inc)
        same = bool(np.array_equal(mine, ref))
        rows.append(
            {
                "name": name,
                "expect": expect,
                "n": int(mine.shape[0]),
                "same": same,
                "base_kept": bool(np.array_equal(mine[: base.shape[0]], base)),
                "tail": mine[-1].copy(),
            }
        )
    return rows


def main() -> int:
    try:
        rows = include_table()
        grid = my_sample_controls(WIN, include=None)
    except NotImplementedError as exc:  # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        print(" 提示：先 linspace 再 meshgrid(indexing='ij')，ravel 后 stack；")
        print("       include 先判窗口再加；去重后要用 sort(first_index) 恢复顺序。")
        return 1

    print(" 1) 网格本身")
    print(f"    形状 {grid.shape}（{DWA_N_V} 行 × {DWA_N_W} 列 = {DWA_N_V * DWA_N_W}）")
    print(f"    第 0 行 ({grid[0, 0]:+.3f}, {grid[0, 1]:+.3f})，"
          f"末行 ({grid[-1, 0]:+.3f}, {grid[-1, 1]:+.3f})")
    step_v = float(grid[DWA_N_W, 0] - grid[0, 0])
    step_w = float(grid[1, 1] - grid[0, 1])
    print(f"    Δv = {step_v:.5f} m/s（{DWA_N_V} 个点、{DWA_N_V - 1} 段），"
          f"Δω = {step_w:.6f} rad/s")
    v_sorted = bool(np.all(np.diff(grid[:, 0]) >= -1e-12))
    w_in_block = bool(np.all(np.diff(grid[: DWA_N_W, 1]) > 0))
    print(f"    v 单调不减：{v_sorted}；同一 v 内 ω 递增：{w_in_block}")

    print()
    print(" 2) include：条数、首 135 行是否原样保留、与真源是否逐位相同")
    print(f"    {'用例':<26}{'期望':>5}{'实得':>6}{'前段保序':>10}{'同真源':>8}  末行")
    ok_rows = True
    for row in rows:
        tail = row["tail"]
        assert isinstance(tail, np.ndarray)
        ok_rows = ok_rows and bool(row["n"] == row["expect"]) and bool(row["same"])
        print(
            f"    {str(row['name']):<26}{int(row['expect']):>5}{int(row['n']):>6}"
            f"{str(row['base_kept']):>10}{str(row['same']):>8}  "
            f"({tail[0]:+.3f},{tail[1]:+.3f})"
        )

    dup = rows[1]
    extra = rows[2]
    out = rows[3]
    ok = (
        ok_rows
        and v_sorted
        and w_in_block
        and int(dup["n"]) == 135
        and int(extra["n"]) == 136
        and int(out["n"]) == 135
        and bool(extra["base_kept"])
        and bool(out["same"])
    )
    print()
    print(" SELF CHECK（答案写在这里，别只写「是」）")
    print(f"  1. 135 是怎么来的？{DWA_N_V} × {DWA_N_W}，v 在外层，所以第 k 行的 v = vs[k // {DWA_N_W}]")
    print(f"  2. 网格点上的 include 为什么不多不少？dup 用例 {int(dup['n'])} 条，"
          f"说明 (0.075,0.000) 与网格点重合到了 {ROUND_DECIMALS} 位小数")
    print(f"  3. 保序为什么重要？若用 np.unique 排序，第 0 行会从 "
          f"({grid[0, 0]:+.3f},{grid[0, 1]:+.3f}) 变成 ω 最小的那一条，平手规则会偏向同一侧")
    print()
    print(f" [{'PASS' if ok else 'FAIL'}] 判据：4 种 include 条数 = 135/135/136/135、"
          f"与真源逐位相同、去重后前 135 行保序")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
