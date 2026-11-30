"""
============================================================================
阶段 5 · 作业 5：把净空权重拧到多大，车就不敢走了（★★☆）
============================================================================
目标
----
净空项是 DWA 的「胆小旋钮」：拧小了敢贴着墙冲，拧大了宁愿站着不动。
这道题只动一个数 `w_clearance`，其余参数一律用 config 的现值，在同一条
1.2 m 缝上扫 6 档：

    0.0  完全不怕撞（只有判撞兜底）
    0.3  config 现值
    0.5  还能过去
    0.6  已经过不去 —— 阈值就在这附近
    1.0  站着不动
    3.0  极端胆小

每档跑 25 s 闭环，记录：到没到、用时、平均速度、全程最小净空、停在哪儿。
结论会是一句可复现的话：**w_clearance ∈ (0.5, 0.6) 是「敢走」与「不敢走」
的分界；过了分界，平均速度从 0.58 m/s 掉到 0.10 m/s，而最小净空反而
从 0.29 m 涨到 0.52 m —— 变得更安全，但哪儿也去不了。**

原理
----
    净空分 = clip((净空 - 0.22) / 0.30, 0, 1)，权重 w 乘在上面。
    站着不动时余量 ≈ 0.58 m，净空分饱和成 1.0；
    往缝里走时整段最小净空 ≈ 0.29 m，余量 0.07 m，净空分 ≈ 0.23。

    抢走的分数 = w × (1.0 - 0.23) = 0.77w；
    速度分能补的上限 = w_speed × (1.0 - 0.0) = 0.8。

    0.77w < 0.8 ⇒ w < 1.04 时才可能走；实测阈值更低（(0.5, 0.6)），
    因为走起来还会丢路径分和朝向分 —— 这笔账要跑出来才知道，别硬算。

运行
----
    python stage5_dwa/homework/hw5_score_sweep.py

产出
----
    终端：6 档权重 × 5 列指标、阈值区间、「太怕撞」的判据、一行 [PASS]/[FAIL]
============================================================================
"""
from __future__ import annotations

import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]   # homework 是两级
sys.path.insert(0, str(ROOT))

import numpy as np

from stage0_env.config import CONTROL_DT, SIM_DT
from stage0_env.kinematics import limit_twist, rk4_step
from stage1_maps.mapgen import make_map
from stage4_astar.astar import plan, smooth_path
from stage5_dwa.dwa import DwaController

#: 要扫的 6 档权重：题目要求的 4 档 + 用来二分阈值的 0.5 / 0.6。
WEIGHTS: tuple[float, ...] = (0.0, 0.3, 0.5, 0.6, 1.0, 3.0)
#: 闭环预算（秒）。25 s 足够：能过的 15.6 s 就到，不能过的会一直站着。
BUDGET = 25.0
#: 到达判定半径（米）。
GOAL_TOL = 0.25


def drive_weight(
    seed: int, difficulty: str, w_clear: float, *, budget: float = BUDGET
) -> dict[str, object]:
    """用 `DwaController(w_clearance=w_clear)` 跑一次闭环，返回一行统计。

    提示
    ----
    - 只用控制器自己的 `step`，不要手写打分 —— 这道题的变量只有一个；
    - 起点位姿 `[x, y, float(spec.start_yaw), 0, 0]`，yaw 别写 0；
    - 每拍 `res = ctrl.step(state, path, grid, goal)`，记下 `res.v`；
    - 执行 `limit_twist(...)` + `CONTROL_DT / SIM_DT` 次 `rk4_step(...)`；
    - `grid.clearance(x, y)` 是车中心到最近障碍的距离，每拍记一次，最后取 min；
    - 到达后**立刻返回**，别让车在终点附近继续磨 —— 会把 mean_v 拉低。

    返回
    ----
    dict：ok、t、left、mean_v、min_clr、end（np.ndarray）、n_blocked。
    """
    raise NotImplementedError("请先实现 drive_weight()")


def sweep(seed: int, difficulty: str) -> list[dict[str, object]]:
    """对 WEIGHTS 逐档跑，返回 6 行。"""
    rows: list[dict[str, object]] = []
    for w in WEIGHTS:
        out = drive_weight(seed, difficulty, w)
        out["w_clear"] = w
        rows.append(out)
    return rows


def main() -> int:
    try:
        rows = sweep(2000, "easy")
    except NotImplementedError as exc:  # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        print(" 提示：`DwaController(w_clearance=w)` 之后照抄 verify_stage5._drive 的循环；")
        print("       到点就 return，别在终点附近继续磨。")
        return 1

    print(" 1) w_clearance 扫描（easy#2000，1.2 m 缝，25 s 预算）")
    print(f"    {'w_clear':>8}{'到达':>6}{'用时':>7}{'还差':>7}{'mean_v':>8}"
          f"{'最小净空':>9}{'阻塞拍':>7}")
    for row in rows:
        print(
            f"    {float(row['w_clear']):>8.2f}{('是' if row['ok'] else '否'):>6}"
            f"{float(row['t']):>7.1f}{float(row['left']):>7.2f}"
            f"{float(row['mean_v']):>8.3f}{float(row['min_clr']):>9.3f}"
            f"{int(row['n_blocked']):>7}"
        )

    arrived = [r for r in rows if r["ok"]]
    stalled = [r for r in rows if not r["ok"]]
    w_ok = max((float(r["w_clear"]) for r in arrived), default=float("nan"))
    w_bad = min((float(r["w_clear"]) for r in stalled), default=float("nan"))

    print()
    print(" 2) 读数")
    if arrived:
        fast = max(float(r["mean_v"]) for r in arrived)
        print(f"    敢走的最高权重 {w_ok:.2f}：mean_v {fast:.3f} m/s，"
              f"最小净空 {min(float(r['min_clr']) for r in arrived):.3f} m")
    if stalled:
        print(f"    不敢走的最低权重 {w_bad:.2f}：mean_v "
              f"{min(float(r['mean_v']) for r in stalled):.3f} m/s，"
              f"最小净空 {min(float(r['min_clr']) for r in stalled):.3f} m")
    print(f"    阈值落在 ({w_ok:.2f}, {w_bad:.2f})：再往上，净空分抢走的分数 > 速度分能补的上限")
    print("    「太怕撞」的三个特征：mean_v < 0.15、最小净空反而变大、停在离目标 >5 m 处")

    ok = (
        len(rows) == len(WEIGHTS)
        and w_ok >= 0.4
        and math.isfinite(w_bad)
        and 0.4 <= w_ok < w_bad <= 1.0
        and all(float(r["mean_v"]) < 0.15 for r in stalled)
        and all(float(r["ok"]) for r in rows if float(r["w_clear"]) <= 0.3)
    )
    print()
    print(" SELF CHECK（答案写在这里，别只写「是」）")
    print(f"  1. 阈值为什么不是「按公式算出来的 1.04」？因为走起来还丢路径分/朝向分，"
          f"实测 ({w_ok:.2f}, {w_bad:.2f})")
    print(f"  2. 权重 3.0 时最小净空 {max(float(r['min_clr']) for r in rows):.2f} m，"
          f"比权重 0.3 时大 —— 更安全吗？它连目标 6 m 都没走到")
    print(f"  3. 调这个参数该看哪两个数一起变？mean_v 与 left（或到达率），只看净空会被骗")
    print()
    print(f" [{'PASS' if ok else 'FAIL'}] 判据：w≤0.3 全到达、存在 (0.4,1.0] 的停住档、"
          f"停住档 mean_v < 0.15、阈值区间非空")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
