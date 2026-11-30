"""
============================================================================
阶段 5 · 作业 4：缝口停车 —— 整段最小净空 vs 末端净空（★★★）
============================================================================
目标
----
阶段 5 最贵的一次踩坑：第一版 DWA 在 1.2 m 宽的缝口停住了，60 s 没过去。
当时的打分用「整段最小净空」，于是「站着不动」成了最高分的选择 ——
因为穿缝时轨迹中段必然贴墙，而站着不动的整段最小净空是 0.80 m。

这道题把两个变量拆开，各跑一次 60 s 闭环：

    变量 A（打分键）：整段最小净空 min  vs  末端净空 end
    变量 B（参数）  ：历史 cap=0.60、权重 1.0/1.0/0.6/0.5
                     今天 cap=0.30、权重 1.0/0.3/1.0/0.8

2 × 2 × 2 张图（easy#2000、medium#2010）= 8 次闭环，打印到达与否、停在
哪儿、还差多远、平均速度、整段最小净空。跑完你会发现：**换打分键本身
不改变结果，真正把车按在缝口的是净空项的饱和值 cap 和它的权重。**
这不是给教程拆台，而是这个坑最值得学的地方 —— 一个「看起来对」的
设计改动，被另一个参数掩盖了。

判撞仍然只用整段最小净空（`clr_min >= radius + margin`），这一条不变。

原理
----
    四项分（scoring.py）：

        heading   = 1 - |wrap(bearing - yaw)| / π
        clearance = clip((净空 - 0.22) / cap, 0, 1)
        path      = clip(1 - max_k dist(traj_k, 折线) / 1.0, 0, 1)
        speed     = clip(v / 0.60, 0, 1)

        J = w_h*heading + w_c*clearance + w_p*path + w_s*speed

    净空分只在「余量 ∈ [0, cap]」区间里有梯度：余量 > cap 全部饱和成 1.0。
    cap=0.60 时，站着不动（余量 0.58）拿 0.97 分；穿缝（整段最小 0.29，
    余量 0.07）只拿 0.12 分，差 0.85 分 × 权重 1.0，速度分最多补 0.5。
    cap=0.30 时站着不动仍然 1.0，但穿缝只差 0.23 分 × 权重 0.3 = 0.07，
    速度分轻松补回来 —— 车就敢走了。

运行
----
    python stage5_dwa/homework/hw4_clearance_vs_scoring.py

产出
----
    终端：8 行闭环表（参数 × 打分键 × 图）、停住那一行的净空算术、
          一行 [PASS]/[FAIL]
============================================================================
"""
from __future__ import annotations

import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]   # homework 是两级
sys.path.insert(0, str(ROOT))

import numpy as np

from stage0_env.config import CONTROL_DT, DWA_MARGIN, ROBOT_RADIUS, SIM_DT, V_MAX
from stage0_env.kinematics import limit_twist, rk4_step
from stage1_maps.mapgen import make_map
from stage4_astar.astar import plan, smooth_path
from stage5_dwa.dwa import DwaController
from stage5_dwa.rollout import clearance_batch, rollout_batch
from stage5_dwa.scoring import (
    clearance_score_batch,
    heading_score_batch,
    path_score_batch,
    speed_score_batch,
)
from stage5_dwa.window import dynamic_window, sample_controls

#: 两组参数：名字 → (cap, (w_heading, w_clearance, w_path, w_speed))。
PARAMS: tuple[tuple[str, float, tuple[float, float, float, float]], ...] = (
    ("历史", 0.60, (1.0, 1.0, 0.6, 0.5)),
    ("今天", 0.30, (1.0, 0.3, 1.0, 0.8)),
)
#: 两种打分键。min = 整段最小净空，end = 末端净空。
KEYS: tuple[str, ...] = ("min", "end")
#: 两张图：(seed, difficulty)。都在同一条 1.2 m 缝上。
SEEDS: tuple[tuple[int, str], ...] = ((2000, "easy"), (2010, "medium"))
#: 闭环预算（秒）。60 s 足够让「停住」的情况暴露出来。
BUDGET = 60.0
#: 到达判定半径（米），与 verify_stage5 一致。
GOAL_TOL = 0.25
#: 「慢下来」的判定：连续 5 拍 v < 0.10 m/s。
SLOW_V = 0.10
SLOW_N = 5


def batch_total(
    trajs: np.ndarray,
    v_cmd: np.ndarray,
    target_xy: np.ndarray,
    path: np.ndarray,
    clr_min: np.ndarray,
    clr_end: np.ndarray,
    *,
    key: str,
    cap: float,
    weights: tuple[float, float, float, float],
) -> np.ndarray:
    """把一批轨迹算成总分 J，返回 shape (N,)。

    提示
    ----
    - 朝向分用**末端**位姿：`heading_score_batch(trajs[:, -1, :], target_xy)`；
    - 净空分按 `key` 选 `clr_min` 或 `clr_end`，并且**把 cap 传进去**：
      `clearance_score_batch(x, cap=cap)` —— 这是这道题唯一能改 cap 的入口
      （`score_batch` 没有 cap 形参，控制器里那个 `clearance_cap` 字段其实
      没被 `step` 用到）；
    - 路径分 `path_score_batch(trajs, path)`、速度分 `speed_score_batch(v_cmd)`；
    - 四项乘权重相加，顺序必须和 `weights` 一致：heading, clearance, path, speed。

    返回
    ----
    shape (N,) 的总分，越大越好。
    """
    raise NotImplementedError("请先实现 batch_total()")


def pick_control(
    state: np.ndarray,
    path: np.ndarray,
    grid: object,
    target_xy: np.ndarray,
    *,
    key: str,
    cap: float,
    weights: tuple[float, float, float, float],
    ctrl: DwaController,
) -> tuple[float, float, float]:
    """一拍：撒 135 条 → 推演 → 判撞 → 打分 → 选最优，返回 (v, w, J)。

    提示
    ----
    - 窗口 `dynamic_window(state[3], state[4], ctrl.dt)`；
    - 候选 `sample_controls(win, n_v=ctrl.n_v, n_w=ctrl.n_w,
      include=(state[3], state[4]))`；
    - 推演 `rollout_batch(state, cand, horizon=ctrl.horizon, sim_dt=ctrl.sim_dt)`；
    - 判撞 `clearance_batch(grid, trajs)` → `clr_min >= ctrl.radius + ctrl.margin`；
      一条都不合法时返回 `(0.0, 0.0, 0.0)`（对应源码里的 blocked）；
    - 非法候选的 total 置 `-np.inf`；
    - 平手规则用源码那一行 `np.lexsort((np.abs(cand[:,1]), -cand[:,0], -total))`，
      取 `order[0]`。

    返回
    ----
    `(v, w, J)`，都是 float。
    """
    raise NotImplementedError("请先实现 pick_control()")


def drive(
    seed: int,
    difficulty: str,
    *,
    key: str,
    cap: float,
    weights: tuple[float, float, float, float],
    budget: float = BUDGET,
) -> dict[str, object]:
    """跑一次闭环，返回一行统计。

    提示
    ----
    - 路径：`smooth_path(plan(grid, spec.start, spec.goal).path, grid)`；
    - 起点位姿：`[x, y, float(spec.start_yaw), 0, 0]` —— yaw 千万别写 0，
      写 0 车会朝反方向开，60 s 都在空地上打转；
    - 局部目标：`ctrl.local_target(state, path, spec.goal)`，不要自己重写投影；
    - 到点限速：`v = min(v, max(0.05, V_MAX * d_goal / ctrl.goal_switch))`；
    - 执行：`limit_twist(state[3], state[4], v, w, CONTROL_DT)` 然后
      `CONTROL_DT / SIM_DT` 次 `rk4_step(state, v2, w2, SIM_DT)`；
    - 控制器用 `DwaController(stuck_time=math.inf)` 关掉恢复：这道题要看
      「卡住就真卡住」，别让恢复把话头打断。

    返回
    ----
    dict：ok、t、end（np.ndarray）、left（到目标距离）、mean_v、min_clr、
    slow_from（连续慢速的起始时刻，没慢过为 -1.0）、n_steps。
    """
    raise NotImplementedError("请先实现 drive()")


def run_matrix() -> list[dict[str, object]]:
    """2 参数 × 2 键 × 2 图 = 8 次闭环。"""
    rows: list[dict[str, object]] = []
    for pname, cap, weights in PARAMS:
        for key in KEYS:
            for seed, diff in SEEDS:
                out = drive(seed, diff, key=key, cap=cap, weights=weights)
                out.update({"param": pname, "key": key, "seed": seed, "diff": diff})
                rows.append(out)
    return rows


def main() -> int:
    try:
        rows = run_matrix()
    except NotImplementedError as exc:  # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        print(" 提示：先写 batch_total（四项 + cap），再写 pick_control（判撞用 clr_min、")
        print("       打分用 key 选的那一路），最后 drive 里别忘 start_yaw 和 local_target。")
        return 1

    print(" 1) 8 次闭环（每条 60 s，预算内没到就算停住）")
    print(f"    {'参数':<6}{'键':<5}{'图':<12}{'到达':<6}{'用时':>7}{'终点':>18}"
          f"{'还差':>8}{'mean_v':>8}{'最小净空':>9}{'慢下来':>8}")
    for row in rows:
        end = row["end"]
        assert isinstance(end, np.ndarray)
        slow = row["slow_from"]
        print(
            f"    {str(row['param']):<6}{str(row['key']):<5}"
            f"{str(row['diff']) + '#' + str(row['seed']):<12}"
            f"{('是' if row['ok'] else '否'):<6}{float(row['t']):>7.1f}"
            f"  ({end[0]:6.2f},{end[1]:6.2f}){float(row['left']):>8.2f}"
            f"{float(row['mean_v']):>8.3f}{float(row['min_clr']):>9.3f}"
            f"{('—' if slow < 0 else f'{float(slow):.1f}s'):>8}"
        )

    hist = [r for r in rows if r["param"] == "历史"]
    today = [r for r in rows if r["param"] == "今天"]
    hist_stalled = all((not r["ok"]) and float(r["left"]) > 5.0 for r in hist)
    today_ok = all(bool(r["ok"]) for r in today)
    key_gap = max(
        abs(float(a["t"]) - float(b["t"]))
        for a in rows
        for b in rows
        if a["param"] == b["param"] and a["seed"] == b["seed"] and a["key"] != b["key"]
    )

    stalled = [r for r in rows if not r["ok"]]
    stall_clr = float(min(float(r["min_clr"]) for r in stalled)) if stalled else 0.0
    moving_clr = float(min(float(r["min_clr"]) for r in today))
    cap_hist = PARAMS[0][1]
    w_hist = PARAMS[0][2][1]

    print()
    print(" 2) 停住的那一行，净空算术（这是本阶段的「啊哈」）")
    if stalled:
        row = stalled[0]
        end = row["end"]
        assert isinstance(end, np.ndarray)
        print(f"    停在 ({end[0]:.2f}, {end[1]:.2f})，距目标 {float(row['left']):.2f} m，"
              f"但整段最小净空还有 {stall_clr:.3f} m")
    print(f"    站着不动：余量 {stall_clr - ROBOT_RADIUS:+.3f} m → cap {cap_hist:.2f} 下拿 "
          f"{min(1.0, max(0.0, (stall_clr - ROBOT_RADIUS) / cap_hist)):.2f} 分")
    print(f"    真往缝里走：整段最小净空约 {moving_clr:.3f} m → 余量 "
          f"{moving_clr - ROBOT_RADIUS:+.3f} m → 拿 "
          f"{min(1.0, max(0.0, (moving_clr - ROBOT_RADIUS) / cap_hist)):.2f} 分")
    print(f"    差值 × 权重 {w_hist:.1f} = "
          f"{(min(1.0, max(0.0, (stall_clr - ROBOT_RADIUS) / cap_hist)) - min(1.0, max(0.0, (moving_clr - ROBOT_RADIUS) / cap_hist))) * w_hist:.2f} 分，"
          f"速度分全速也只值 0.50×1.0 —— 补不回来，于是车选择站着。")
    print(f"    cap 降到 0.30、权重降到 0.3 之后，这一项最多只值 0.23×0.3 = 0.07 分，速度分补得回来。")

    print()
    print(" 3) 两张表的结论")
    print(f"    历史参数：{sum(1 for r in hist if not r['ok'])}/{len(hist)} 次停住，"
          f"两种打分键都停 —— 换键救不回来")
    print(f"    今天参数：{sum(1 for r in today if r['ok'])}/{len(today)} 次到达，"
          f"两种键都到")
    print(f"    同一张图上 min 与 end 的用时最大差 {key_gap:.1f} s —— 键不是主因，cap 与权重是")
    print("    教训：净空项是「软偏好」，安全靠 `clr_min >= radius + margin` 的硬否决；")
    print("          软偏好饱和得太早（cap 大）或权重太狠，车就会用「不动」换高分。")

    ok = (
        hist_stalled
        and today_ok
        and key_gap <= 0.5
        and len(rows) == 8
        and all(float(r["min_clr"]) > 0.0 for r in rows)
    )
    print()
    print(" SELF CHECK（答案写在这里，别只写「是」）")
    print(f"  1. 为什么「整段最小净空」打分等于奖励不动？站着的余量 {stall_clr - ROBOT_RADIUS:.2f} m，"
          f"穿缝只有 {moving_clr - ROBOT_RADIUS:.2f} m")
    print(f"  2. 换打分键为什么没用？max|Δt| = {key_gap:.1f} s；cap 与权重没动，"
          f"净空分的饱和区间就没动")
    print(f"  3. 那为什么还要改成末端打分？因为 cap 调小后，末端净空才代表「这一步走到哪」，"
          f"整段最小值仍会把穿缝的候选压到 0.05 分")
    print()
    print(f" [{'PASS' if ok else 'FAIL'}] 判据：历史参数 4/4 停住且还差 >5 m、"
          f"今天参数 4/4 到达、同图两种键用时差 ≤0.5 s")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
