"""
============================================================================
阶段 6 · 作业 2：五项奖励自己算一遍，对到 1e-9
============================================================================

目标
----
``reward.py`` 只有 142 行，五个项加起来不到 10 行代码，但它决定了策略
学什么。这道题要你把五项**自己写一遍**，然后在 40 个随机转移上和环境
返回的 ``info["reward_terms"]`` 逐项对拍；最后复算验收报告里的三个数
（+14.987 / −10.071 / +0.222），确认你理解的尺度和代码里的尺度是同一把。

对不上的时候，最有用的不是「差多少」，而是「哪一项差」——
所以判据按项给，不是一个总数。

原理
----
    progress    = k · (γ·φ(d') − φ(d)),   φ(d) = −min(d, 12) / 12,  k = 5
    step        = −0.01
    action_rate = −0.02 · ‖a_t − a_{t−1}‖²
    clearance   = −0.05 · max(0, 0.30 − (d_min − 0.22)) / 0.30
    terminal    = +15 到达 / −10 碰撞 / 0 其它（碰撞优先）
    total       = clip(五项之和, −20, +20)

    那一项 ``k = R_PROGRESS_SCALE = 5`` 是阶段 6 后期才补的尺度修正：
    k = 1 时全速走一步的塑形收益只有 0.01，正好被步数惩罚 −0.01 抵消，
    「原地转圈」与「冒险前进」在期望回报上几乎打平，策略于是学会转圈。
    乘 5 之后前进变成 +0.04/步。乘常数不改变最优策略（等价于把势函数
    换成 5φ，Ng et al. 1999 对任意势函数成立）。

    三个容易搞错的地方：
      1) 净空用的是「扣掉车半径之后的余量」d_min − ROBOT_RADIUS，
         不是 d_min 本身；所以 d_min = 0.22 时余量是 0、惩罚取满 −0.05。
      2) 碰撞与到达同时成立时，碰撞优先（``if collided: ... elif reached``）。
      3) ``total`` 是**裁剪后**的值，五项之和不一定等于它——只在没触到
         ±20 时相等，本项目单步最多 ~15.1，所以永远相等。

运行
----
    python stage6_env/homework/hw2_reward_breakdown.py

产出
----
    终端：
      1) 40 个随机转移上，六个字段（五项 + total）各自的最大误差
      2) 靠近为正 / 远离为负的方向性检查
      3) 三行对账：复算 stage6_report.txt 里的 +14.987 / −10.071 / +0.222
============================================================================
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]   # homework 是两级
sys.path.insert(0, str(ROOT))

import numpy as np

from stage0_env.config import (
    CLEARANCE_SAFE,
    GAMMA,
    PHI_DISTANCE_CAP,
    R_ACTION_RATE,
    R_CLEARANCE,
    R_COLLISION,
    R_GOAL,
    R_PROGRESS_SCALE,
    R_STEP,
    REWARD_CLIP,
    ROBOT_RADIUS,
)
from stage6_env.emr_env import EMREnv

#: 随机转移的个数。40 拍足够覆盖「走一段 + 偶尔撞一下」的奖励组合。
N_STEPS = 40
#: 判据：手算 total 与环境 total 的误差上限。
TOL = 1e-9
#: 报告里那三行对账允许的误差（报告只印到小数点后三位）。
TOL_REPORT = 1e-3
#: 报告（``stage6_env/outputs/stage6_report.txt`` 检查 8）里的三行 total。
#: 快照写在这里而不是运行时去读文件：对账的意思就是「拿一张记下来的账单来核」。
REPORT_GOAL = 15.037
REPORT_HIT = -10.044
REPORT_PLAIN = 0.977
#: 六个待比对的字段名（与 ``RewardTerms`` 的字段一一对应）。
FIELDS: tuple[str, ...] = ("progress", "step", "action_rate", "clearance", "terminal", "total")


# ============================================================================
# 1. 五项奖励
# ============================================================================
def hand_reward(
    prev_distance: float,
    new_distance: float,
    prev_action: np.ndarray,
    action: np.ndarray,
    min_range: float,
    *,
    reached_goal: bool = False,
    collided: bool = False,
    phi_prev: float | None = None,
    phi_new: float | None = None,
) -> dict[str, float]:
    """手算一次转移的奖励，返回含 ``FIELDS`` 六个键的字典。

    要求
    ----
    - 五项公式与模块 docstring 完全一致（**含进度项的倍率
      ``R_PROGRESS_SCALE``**），常量全部从 ``stage0_env.config`` 取，
      不许在函数里写 ``0.01``、``0.3``、``0.22`` 这种字面量；
    - ``total`` 要按 ``REWARD_CLIP`` 裁剪；
    - 碰撞优先于到达（两个都 True 时给 ``R_COLLISION``）；
    - ``action`` 与 ``prev_action`` 都是 ``(2,)``，动作速率用**平方**不用绝对值。

    - ``phi_prev`` / ``phi_new`` 是**调用方指定的势函数值**：两个都给了就直接
      用它们算进度项，没给就用 ``-min(max(d, 0), PHI_DISTANCE_CAP) / PHI_DISTANCE_CAP``
      自己算。留这个口子是因为 ``EMREnv`` 在有 A* 路径时把势换成了
      ``stage6_env.potential.PathPotential``（沿路径弧长 + 横向偏差，再除以路径总长）：
      **换的是 φ，不是规则**——进度项永远是 ``k·(γφ' − φ)``。

    提示：``potential`` 在 ``stage6_env.reward`` 里已经有实现，
    但请自己写一遍 ``-min(max(d, 0.0), PHI_DISTANCE_CAP) / PHI_DISTANCE_CAP``——
    抄一遍才知道那个 ``max(d, 0)`` 是防什么（防负数距离把势函数顶出 [−1, 0]）。
    """
    raise NotImplementedError("请先实现 hand_reward()")


# ============================================================================
# 2. 主流程
# ============================================================================
def _env_phi(env: EMREnv) -> float | None:
    """取环境此刻用的势值；地图上没有可用的 A* 路径时返回 ``None``。"""
    pot = getattr(env, "_potential", None)
    return None if pot is None else float(pot.value(env.state[:2]))


def main() -> int:
    print("=" * 78)
    print(" 作业 2：五项奖励自己算一遍，对到 1e-9")
    print("=" * 78)

    rng = np.random.default_rng(0)
    worst = {k: 0.0 for k in FIELDS}
    n = 0
    n_reset = 0
    has_path = False
    pot_len = 0.0
    try:
        env = EMREnv(difficulty="easy", map_seed=2000)
        env.reset(seed=6)
        has_path = env._potential is not None
        pot_len = float(env._potential.length) if has_path else 0.0
        prev_act = np.zeros(2)
        while n < N_STEPS:
            prev_xy = env.state[:2].copy()
            phi_prev = _env_phi(env)
            act = rng.uniform(-1.0, 1.0, 2)
            obs, rew, term, trunc, info = env.step(act)
            phi_new = _env_phi(env)
            gx, gy = env.goal
            prev_d = float(np.hypot(prev_xy[0] - gx, prev_xy[1] - gy))
            hand = hand_reward(
                prev_distance=prev_d,
                new_distance=float(info["distance"]),
                prev_action=prev_act,
                action=act,
                min_range=float(info["min_range"]),
                reached_goal=bool(info["success"]),
                collided=info["outcome"] == "collision",
                phi_prev=phi_prev,
                phi_new=phi_new,
            )
            terms = info["reward_terms"]
            for key in FIELDS:
                worst[key] = max(worst[key], abs(hand[key] - float(getattr(terms, key))))
            n += 1
            prev_act = np.clip(act, -1.0, 1.0)
            if term or trunc:
                env.reset(seed=6 + n)
                prev_act = np.zeros(2)
                n_reset += 1
        near = hand_reward(3.0, 2.0, np.zeros(2), np.array([0.5, 0.0]), 8.0)
        far = hand_reward(2.0, 3.0, np.zeros(2), np.array([0.5, 0.0]), 8.0)
        goal = hand_reward(0.3, 0.1, np.zeros(2), np.array([1.0, 0.0]), 8.0,
                           reached_goal=True)
        hit = hand_reward(1.0, 0.9, np.zeros(2), np.array([1.0, 0.0]), ROBOT_RADIUS,
                          collided=True)
        plain = hand_reward(5.0, 2.0, np.zeros(2), np.array([1.0, 0.0]), 8.0)
    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        return 1

    print(f" 地图 seed=2000（easy），随机动作 {n} 拍（中途 reset {n_reset} 次），"
          f"γ={GAMMA}、φ 上限 {PHI_DISTANCE_CAP:g} m")
    if has_path:
        print(f"    势函数：A* 路径势 PathPotential，路径长 {pot_len:.2f} m"
              f"（φ = −(沿路径弧长 + |横向偏差|) / 路径长）")
    else:
        print(f"    势函数：欧氏势 potential(d)，φ = −min(d, {PHI_DISTANCE_CAP:g}) / {PHI_DISTANCE_CAP:g}")
    print()
    print(f"    {'字段':<14}{'最大误差':>12}{'判据':>12}")
    for key in FIELDS:
        print(f"    {key:<14}{worst[key]:>12.2e}{'< ' + f'{TOL:g}':>12}")
    print()
    print(f"    方向性：3→2 m 的 progress={near['progress']:+.4f}（应 > 0），"
          f"2→3 m 的 progress={far['progress']:+.4f}（应 < 0）")
    print()
    print("    三行对账（复算 stage6_report.txt 里的检查 8）")
    print(f"      到达：terminal={goal['terminal']:+.1f}、progress={goal['progress']:+.4f}、"
          f"total={goal['total']:+.3f}   报告 {REPORT_GOAL:+.3f}")
    print(f"      碰撞：terminal={hit['terminal']:+.1f}、clearance={hit['clearance']:+.3f}、"
          f"total={hit['total']:+.3f}   报告 {REPORT_HIT:+.3f}")
    print(f"      普通：progress={plain['progress']:+.4f}、total={plain['total']:+.3f}"
          f"   报告 {REPORT_PLAIN:+.3f}")
    print()
    print(f"    量级感：progress 最大 {R_PROGRESS_SCALE * (1 + GAMMA):.2f}"
          f"（k·(1+γ)，一拍最多降 {PHI_DISTANCE_CAP:g} m 的势），step {R_STEP:+.2f}、"
          f"动作速率最多 {-R_ACTION_RATE * 8:.2f}、净空最多 {-R_CLEARANCE:+.2f}"
          f"——后三项小一个量级，否则「不动最安全」")

    dir_ok = near["progress"] > 0.0 > far["progress"]
    rep_ok = (
        abs(goal["total"] - REPORT_GOAL) < TOL_REPORT
        and abs(hit["total"] - REPORT_HIT) < TOL_REPORT
        and abs(plain["total"] - REPORT_PLAIN) < TOL_REPORT
    )
    ok = all(worst[k] < TOL for k in FIELDS) and dir_ok and rep_ok
    print()
    print(" SELF CHECK（答案写在这里，别只写「是」）")
    print("  1. 为什么净空惩罚要扣掉车半径？因为 d_min 是车心到障碍的距离，"
          "车心离墙 0.22 m 时车体已经贴上去了，那时余量必须是 0、惩罚取满")
    print("  2. 为什么动作速率用平方？绝对值对「一直同向打满」和「忽左忽右」"
          "惩罚相同，平方才压得住抖动；平方也让它对大小的惩罚是非线性的")
    print("  3. total 什么时候会被裁到 ±20？本阶段单步最多 ~15.1（+15 加几个小项），"
          "所以永远不裁；裁剪是为阶段 7 的极端 checkpoint 与自定义奖励留的保险")
    print()
    print(f" [{'PASS' if ok else 'FAIL'}] 判据：六项误差 < {TOL:g}、"
          f"靠近为正远离为负、三行对账误差 < {TOL_REPORT:g}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
