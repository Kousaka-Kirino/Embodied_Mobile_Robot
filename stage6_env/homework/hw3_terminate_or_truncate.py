"""
============================================================================
阶段 6 · 作业 3：五种失败 + 一个成功，判定顺序错一位就全错
============================================================================
目标
----
把 ``EpisodeTracker.classify`` 的判定表自己写一遍，并且**说出为什么是这个
顺序**。这道题的 14 个用例里有 5 个是「两个条件同时成立」的冲突用例——
真实回合里它们都发生过（撞上墙的同一拍刚好进了目标半径、超时的同一拍刚好
卡死），顺序错了不会报错，只会让统计悄悄偏掉。

原理
----
    判定顺序（先命中先返回）：

      1. collided       → ("collision",      terminated=True,  truncated=False)
      2. reached        → ("reached",        terminated=True,  truncated=False)
      3. out_of_bounds  → ("out_of_bounds",  terminated=True,  truncated=False)
      4. t ≥ 60 s       → ("timeout",        terminated=False, truncated=True)
      5. t ≥ 4 s 且
         4 s 内净位移
         < 0.10 m       → ("stuck",          terminated=False, truncated=True)
      6. 其它           → ("running",        terminated=False, truncated=False)

    为什么 truncated 不能当 terminated 用（写进 docstring）：

      回报是 G_t = r_{t+1} + γ·r_{t+2} + … 。episode 真的结束（撞了/到了）时，
      后面没有奖励了，价值目标就是 r；episode 只是被切断（超时/卡死）时，
      状态 s_T 之后**还有**价值 V(s_T)，价值目标必须是 r + γ·V(s_T)，这一步
      叫 bootstrap。把 truncated 当 terminated 写，等于告诉网络「时间到了
      世界就毁灭」，价值估计系统性偏低，而且偏得最多的正是那些「差一点就到」
      的长回合——策略于是学会早死早超生。

    为什么卡死用「4 s 内净位移 < 0.10 m」而不是速度：

      速度是瞬时量，会骗人：正常在终点前减速也是 0，原地打转也是 0。
      位移是累积量，4 s 的窗口足够长，长到「慢慢挪」也能挪出 0.10 m，
      又足够短，短到不会把「谨慎地贴着墙走」误判成卡死。0.10 m 这个数
      来自车长（0.44 m 直径）的四分之一：小于它就连「挪一个车身」都算不上。

运行
----
    python stage6_env/homework/hw3_terminate_or_truncate.py

产出
----
    终端：
      1) 14 个用例的 (outcome, terminated, truncated) 对照表
      2) 3 个真实回合（撞墙 / 原地不动 / A*+DWA 到达）的交叉验证
      3) 结论：冲突用例谁优先、边界值取不取等号
============================================================================
"""
from __future__ import annotations

import math
import pathlib
import sys
from dataclasses import dataclass

ROOT = pathlib.Path(__file__).resolve().parents[2]   # homework 是两级
sys.path.insert(0, str(ROOT))

import numpy as np

from stage0_env.config import (
    EPISODE_T_MAX,
    GOAL_RADIUS,
    OOB_MARGIN,
    STUCK_DISP,
    STUCK_WINDOW,
)
from stage6_env.emr_env import EMREnv, act_twist
from stage6_env.episode import collides


# ============================================================================
# 1. 判定表
# ============================================================================
def classify(
    collided: bool,
    reached: bool,
    t: float,
    net_disp: float,
    out_of_bounds: bool,
) -> tuple[str, bool, bool]:
    """返回 ``(outcome, terminated, truncated)``。

    要求
    ----
    - 严格按模块 docstring 的 6 步顺序；先命中先返回；
    - 超时用 ``t >= EPISODE_T_MAX``，卡死用 ``net_disp < STUCK_DISP``
      （注意一个是 ``>=`` 一个是 ``<``，边界值各偏向哪边要想清楚）；
    - 卡死的窗口条件 ``t >= STUCK_WINDOW`` 也要判——否则回合第 1 拍
      「净位移 0」就被判卡死了；
    - ``terminated`` 与 ``truncated`` 不能同时为 True，也不能都靠猜。

    docstring 里必须写清：**为什么 truncated 不能当 terminated 用**。
    提示：从回报的定义出发，写出「真结束」与「被切断」两种情况下价值目标
    分别是什么，再说明混用会把价值估计推向哪一边。
    """
    raise NotImplementedError("请先实现 classify()")


#: 一个用例：输入五元组 + 期望的三元组。
@dataclass(frozen=True)
class Case:
    name: str
    collided: bool
    reached: bool
    t: float
    net_disp: float
    out_of_bounds: bool
    outcome: str
    terminated: bool
    truncated: bool


#: 14 个用例。前 6 个是正常路径，后 8 个是冲突与边界。
CASES: tuple[Case, ...] = (
    Case("干净到达", False, True, 16.8, 12.4, False, "reached", True, False),
    Case("撞墙", True, False, 4.6, 2.7, False, "collision", True, False),
    Case("跑出地图", False, False, 10.0, 5.0, True, "out_of_bounds", True, False),
    Case("超时", False, False, EPISODE_T_MAX, 3.0, False, "timeout", False, True),
    Case("原地打转", False, False, 4.0, 0.05, False, "stuck", False, True),
    Case("正常跑", False, False, 12.3, 2.5, False, "running", False, False),
    Case("撞上的同一拍进目标圈", True, True, 9.0, 6.0, False, "collision", True, False),
    Case("到点的同一拍出界", False, True, 9.0, 6.0, True, "reached", True, False),
    Case("超时的同一拍卡死", False, False, 60.0, 0.0, False, "timeout", False, True),
    Case("出界的同一拍超时", False, False, 60.0, 5.0, True, "out_of_bounds", True, False),
    Case("撞墙的同一拍超时", True, False, 60.0, 0.0, False, "collision", True, False),
    Case("净位移正好 0.10 m", False, False, 4.0, STUCK_DISP, False, "running", False, False),
    Case("差 0.01 秒到卡死窗口", False, False, 3.99, 0.0, False, "running", False, False),
    Case("刚好 60 秒", False, False, EPISODE_T_MAX, 2.0, False, "timeout", False, True),
)


# ============================================================================
# 2. 真实回合
# ============================================================================
def aim_at_nearest_wall(env: EMREnv) -> None:
    """把车头拧向最近的墙（只改朝向，不重置环境）。"""
    st = env.state
    best, best_r = 0.0, 1e9
    for deg in range(0, 360, 15):
        ang = math.radians(deg)
        for d in (3.0, 2.5, 2.0, 1.5, 1.0):
            x = st[0] + d * math.cos(ang)
            y = st[1] + d * math.sin(ang)
            if not env.grid.in_bounds_xy(x, y) or not env.grid.is_free_xy(x, y):
                if d < best_r:
                    best, best_r = ang, d
                break
    env._state[2] = best


def judge(env: EMREnv, hist: list[tuple[float, float, float]]) -> tuple[str, bool, bool]:
    """用「外面看得到」的量重新判一次，返回 ``(outcome, terminated, truncated)``。"""
    x, y = env.tracker.prev_xy
    goal = env.goal
    t = env.tracker.t
    # 4 秒窗口的净位移：hist 里第一个 t−4 之后的点与当前点比
    net = 0.0
    for tt, hx, hy in hist:
        if tt >= t - STUCK_WINDOW:
            net = math.hypot(x - hx, y - hy)
            break
    hit = collides(env.grid, x, y)
    got = math.hypot(x - goal[0], y - goal[1]) <= GOAL_RADIUS
    oob = (
        x < -OOB_MARGIN
        or y < -OOB_MARGIN
        or x > env.grid.width + OOB_MARGIN
        or y > env.grid.height + OOB_MARGIN
    )
    return classify(hit, got, t, net, oob)


def drive_dwa(env: EMREnv, max_steps: int = 800) -> tuple[list[tuple[float, float, float]], dict]:
    """用阶段 4 的 A* + 阶段 5 的 DWA 开一回合。"""
    from stage4_astar.astar import plan, smooth_path
    from stage5_dwa.dwa import DwaController

    res = plan(env.grid, env.state[:2], env.goal)
    path = smooth_path(res.path, env.grid)
    ctrl = DwaController()
    hist = [(0.0, float(env.state[0]), float(env.state[1]))]
    info: dict = {}
    for _ in range(max_steps):
        cmd = ctrl.step(env.state, path, env.grid, env.goal)
        _, _, term, trunc, info = env.step(act_twist(cmd.v, cmd.w))
        hist.append((env.tracker.t, float(env.state[0]), float(env.state[1])))
        if term or trunc:
            break
    return hist, info


# ============================================================================
# 3. 主流程
# ============================================================================
def main() -> int:
    print("=" * 78)
    print(" 作业 3：五种失败 + 一个成功，判定顺序错一位就全错")
    print("=" * 78)

    try:
        rows = [(c.name, classify(c.collided, c.reached, c.t, c.net_disp, c.out_of_bounds), c)
                for c in CASES]

        real: list[tuple[str, tuple[str, bool, bool], tuple[str, bool, bool]]] = []
        # (a) 直着撞墙
        env = EMREnv(difficulty="easy", map_seed=2000)
        env.reset(seed=0)
        aim_at_nearest_wall(env)
        hist = [(0.0, float(env.state[0]), float(env.state[1]))]
        for _ in range(150):
            _, _, term_a, trunc_a, info_a = env.step(act_twist(0.6, 0.0))
            hist.append((env.tracker.t, float(env.state[0]), float(env.state[1])))
            if term_a or trunc_a:
                break
        real.append(("直行撞墙", judge(env, hist), (info_a["outcome"], term_a, trunc_a)))
        # (b) 原地不动 → 4 s 后卡死
        env.reset(seed=0)
        hist = [(0.0, float(env.state[0]), float(env.state[1]))]
        for _ in range(60):
            _, _, term_b, trunc_b, info_b = env.step(np.array([-1.0, 0.0]))
            hist.append((env.tracker.t, float(env.state[0]), float(env.state[1])))
            if term_b or trunc_b:
                break
        real.append(("原地不动", judge(env, hist), (info_b["outcome"], term_b, trunc_b)))
        env.close()
        # (c) A* + DWA → 到达
        env = EMREnv(difficulty="easy", map_seed=2000)
        env.reset(seed=0)
        hist, info_c = drive_dwa(env)
        term_c = info_c["outcome"] == "reached"
        real.append(("A*+DWA 到达", judge(env, hist), (info_c["outcome"], term_c,
                                                      info_c["outcome"] in ("timeout", "stuck"))))
        env.close()
    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        return 1

    print(f" 常量：EPISODE_T_MAX={EPISODE_T_MAX:g} s、STUCK_WINDOW={STUCK_WINDOW:g} s、"
          f"STUCK_DISP={STUCK_DISP:g} m、GOAL_RADIUS={GOAL_RADIUS:g} m、"
          f"OOB_MARGIN={OOB_MARGIN:g} m")
    print()
    print(f"    {'用例':<22}{'手写判定':<34}{'期望':<34}{'':>2}")
    n_bad = 0
    for name, got, case in rows:
        want = (case.outcome, case.terminated, case.truncated)
        good = got == want
        n_bad += 0 if good else 1
        print(f"    {name:<22}{str(got):<34}{str(want):<34}{'OK' if good else 'XX':>2}")
    print()
    print(f"    14 个用例：{len(rows) - n_bad} 对 / {n_bad} 错")
    print()
    print("    真实回合交叉验证（手写判定 vs 环境返回的 flags）")
    n_real_bad = 0
    for name, mine, theirs in real:
        good = mine == theirs
        n_real_bad += 0 if good else 1
        print(f"      {name:<14} 手写 {str(mine):<32} 环境 {str(theirs):<32}"
              f"{'OK' if good else 'XX':>2}")
    print()
    print(f"    环境的三回合：{real[0][2][0]} / {real[1][2][0]} / {real[2][2][0]}；"
          f"到达那一回合 {len(hist) - 1} 拍")

    ok = n_bad == 0 and n_real_bad == 0
    print()
    print(" SELF CHECK（答案写在这里，别只写「是」）")
    print("  1. 冲突时谁优先？collision > reached > out_of_bounds > timeout > stuck。"
          "撞着进圈算失败——「擦着过去算成功」会让成功率失去意义")
    print("  2. truncated 为什么不能当 terminated？因为它的价值目标还要加 γ·V(s_T)"
          "（bootstrap），当 terminated 写等于告诉网络「时间到了世界就毁灭」，"
          "价值估计系统性偏低，越接近终点的长回合偏得越多")
    print("  3. 卡死为什么不用速度？正常到点前减速也是 0 m/s，原地打转也是 0 m/s；"
          "4 s 内的净位移能把两者分开，0.10 m 约等于四分之一个车长")
    print()
    print(f" [{'PASS' if ok else 'FAIL'}] 判据：14 个用例全对、3 个真实回合与环境"
          f"返回的 (outcome, terminated, truncated) 完全一致")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
