"""
阶段 6 · 奖励：把「做得好不好」拆成五个可测量的项。

::

    r = r_progress + r_step + r_action_rate + r_clearance + r_terminal

五项的分工（括号里是 ``stage0_env/config.py`` 的常量）::

    r_progress     = k·(φ(s') − φ(s))               （k=R_PROGRESS_SCALE=10，不打折）
    φ(s)           = −min(d, 30) / 30               （PHI_DISTANCE_CAP=30，欧氏势的回退口径）
    r_step         = −0.01                          （R_STEP）
    r_action_rate  = −0.02·‖a_t − a_{t−1}‖²         （R_ACTION_RATE）
    r_clearance    = −0.05·max(0, 0.30 − d_min)/0.30（R_CLEARANCE / CLEARANCE_SAFE）
    r_terminal     = +15 到达 / −10 碰撞 / −5 超时或卡死（R_GOAL / R_COLLISION / R_TRUNCATED_FAIL）

环境里实际用的是**路径势**（``stage6_env/potential.py``）：φ 用「沿 A* 路径的弧长 +
横向偏差」算，值域也是 [−1, 0]，起点 −1、终点 0。上面的欧氏势只是没有路径时的回退，
两者的差别只在 progress 一项，其余四项完全相同。

为什么进度项是 φ(s') − φ(s)，而不是 γφ' − φ
----------------------------------------------
``φ(s') − φ(s)`` 就是「这一步把势降了多少」，三项性质同时成立：

- 站着不动：``0``，没有优势可薅；
- 沿路径前进 ``Δ``：``+Δ/L``，与速度成正比；
- 来回振荡：正负抵消，净 ``0``。

教科书上的 PBRS 写的是 ``γφ' − φ``，在**精确值函数**下与 ``φ' − φ`` 给出同一个最优策略，
差别只在回报的绝对水平。但在函数近似 + 有限样本下，那个 ``(γ−1)φ`` 是一个每步都存在的
偏置，而且因为 ``φ`` 是负的，它是**正的**：

::

    原地不动：k·(γ−1)·φ = 10 × (−0.01) × (−0.667) = +0.067/步   （d = 20 m）
    全速前进：k·Δ/L     = 10 × 0.005               = +0.050/步

「站着不动」比「朝目标走」还赚。这不是理论问题，是本项目的实测结局：
v6 的 stuck 占比从 0 涨到 80%，温启动版从 67% 一路掉到 0%（ep_len 从 66 涨到 394，全 timeout）。
所以 ``reward_terms`` 默认 ``gamma=R_PROGRESS_GAMMA=1.0``；
``stage0_env/config.py`` 里那个常量旁边记着同一组数字。

为什么不做「撞了才罚」的一步惩罚
--------------------------------
因为稀疏奖励学不动。``R_COLLISION=-10`` 是终点信号，但在这之前，一条
"贴着墙 5 cm 冲过去"和"离墙 1 m 走"的轨迹在奖励上完全一样 —— 净空项就是
补这个缺口的软引导，它**不能替代碰撞判定**（那 0.3 m 的饱和设计见下）。

为什么进度项还要乘 10
--------------------
尺度为 1 时，全速朝目标走一步只值 ``0.01``——正好被步数惩罚 ``-0.01`` 抵消；
而「原地转圈」不位移（不撞墙、也没有负的进度项），净收益就是 ``-0.01``。
两者只差 0.005/步，但一次碰撞要付 ``-10``（相当于 2000 步），
于是「转圈直到卡死」在期望回报上确实不比「冒险前进」差。
阶段 7 的首轮训练就是这么栽的：200k 步里成功率卡在 20%，stuck 反而涨到 80%。

乘 ``R_PROGRESS_SCALE`` 之后前进的净收益变成 ``+0.04/步``，而站着不动是 ``-0.01/步``
（不打折的势差不给「不动」任何好处）。
这**不会改变最优策略**：塑形项乘常数等价于把势函数换成 ``c·φ``，
Ng et al. 1999 的「任意势函数都不改变最优策略」对 ``c·φ`` 同样成立。
这也是本项目唯一一个「为了学得动而调、但不改变问题定义」的旋钮。

（最初只乘到 5，仍然学不会 —— 因为 ``PHI_DISTANCE_CAP=12`` 把 12 m 以外的势全部
截成同一个值，远处目标没有任何坡度。把 cap 与 ``OBS_DG_SCALE`` 一起提到 30（20×20
的地图最远 28.3 m）之后，开局第一步就有梯度。）

三个容易写错的地方
------------------
1. **尺度**：进度项最大约 ``k·(φ' − φ)``（k=R_PROGRESS_SCALE，每拍最多降 12 m 的势）；步惩罚与
   净空惩罚必须小一个量级，否则「不动最安全」又回来了。
2. **动作速率**用平方，不用绝对值：绝对值对「一直转同样角度」和「忽左忽右」
   惩罚相同，平方才压得住抖动。
3. **裁剪**：总和夹到 ``[-20, 20]``（``REWARD_CLIP``）。这不是为了好看，是
   为了让价值网络的目标值有界 —— 一条 60 s 的回合能累出 -50，会直接把
   ``value_loss`` 炸掉。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from stage0_env.config import (
    CLEARANCE_SAFE,
    GAMMA,
    PHI_DISTANCE_CAP,
    R_ACTION_RATE,
    R_CLEARANCE,
    R_COLLISION,
    R_GOAL,
    R_PROGRESS_GAMMA,
    R_PROGRESS_SCALE,
    R_STEP,
    R_TRUNCATED_FAIL,
    REWARD_CLIP,
    ROBOT_RADIUS,
)


def potential(distance: float, *, cap: float = PHI_DISTANCE_CAP) -> float:
    """势函数 ``φ(s) = −min(d_g, cap)/cap``，值域 ``[-1, 0]``。"""
    return -min(max(float(distance), 0.0), cap) / cap


@dataclass(frozen=True)
class RewardTerms:
    """一次转移的奖励分解（``total`` 是裁剪后的、真正返回给策略的那个）。"""

    progress: float
    step: float
    action_rate: float
    clearance: float
    terminal: float
    total: float
    reason: str

    def describe(self) -> str:
        return (
            f"r={self.total:+.3f}（进度 {self.progress:+.3f} + 步 {self.step:+.3f} "
            f"+ 速率 {self.action_rate:+.3f} + 净空 {self.clearance:+.3f} "
            f"+ 终局 {self.terminal:+.3f}）[{self.reason}]"
        )


def reward_terms(
    prev_distance: float,
    new_distance: float,
    prev_action: np.ndarray,
    action: np.ndarray,
    min_range: float,
    *,
    reached_goal: bool = False,
    collided: bool = False,
    truncated_fail: bool = False,
    gamma: float = R_PROGRESS_GAMMA,
    phi_prev: float | None = None,
    phi_new: float | None = None,
) -> RewardTerms:
    """算一次转移的五项奖励。

    Args:
        prev_distance: 动作之前车到目标的距离（米）。
        new_distance: 动作之后车到目标的距离（米）。
        prev_action: 上一步的动作（``[-1,1]²``；回合第一步传全 0）。
        action: 这一步的动作。
        min_range: 当前激光的最近距离（米；没有回波传 ``R_MAX``）。
        reached_goal: 这一步是否到达。
        collided: 这一步是否碰撞。
        truncated_fail: 这一步是否因为超时/卡死被截断（``truncated=True`` 的失败）。
        gamma: 塑形项的折扣因子。默认 ``R_PROGRESS_GAMMA = 1.0``（不打折）；
            改成 ``GAMMA`` 会重新引入「站着不动 +0.067/步」的漏洞，见模块 docstring。
        phi_prev: 上一步的路径势（不给就用欧氏势）。
        phi_new: 这一步的路径势（不给就用欧氏势）。

    Returns:
        :class:`RewardTerms`，其中 ``total`` 已按 ``REWARD_CLIP`` 裁剪。
    """
    progress = R_PROGRESS_SCALE * (gamma * potential(new_distance) - potential(prev_distance))
    # 若调用方给了「路径势」（阶段 6 的 ``PathPotential``），就用它替换欧氏势：
    # 在墙后面绕路的场景里，欧氏势的梯度指向墙，路径势的梯度指向门。
    if phi_prev is not None and phi_new is not None:
        progress = R_PROGRESS_SCALE * (gamma * float(phi_new) - float(phi_prev))
    step = R_STEP
    delta = np.asarray(action, dtype=float) - np.asarray(prev_action, dtype=float)
    action_rate = -R_ACTION_RATE * float(np.dot(delta, delta))
    # d_min 是「车心到最近障碍」；先把车半径扣掉，只看余量
    margin = float(min_range) - ROBOT_RADIUS
    clearance = -R_CLEARANCE * max(0.0, CLEARANCE_SAFE - margin) / CLEARANCE_SAFE
    if collided:
        terminal, reason = R_COLLISION, "collision"
    elif reached_goal:
        terminal, reason = R_GOAL, "goal"
    elif truncated_fail:
        # 超时/卡死也是失败：不罚的话「早点把回合耗完」会变成一条捷径 ——
        # 原地转 4 s 触发 stuck，只赔掉 40 拍 × 0.01，比冒险前进便宜得多。
        terminal, reason = R_TRUNCATED_FAIL, "truncated"
    else:
        terminal, reason = 0.0, "step"
    raw = progress + step + action_rate + clearance + terminal
    total = float(np.clip(raw, -REWARD_CLIP, REWARD_CLIP))
    return RewardTerms(
        progress=progress,
        step=step,
        action_rate=action_rate,
        clearance=clearance,
        terminal=terminal,
        total=total,
        reason=reason,
    )


__all__ = ["RewardTerms", "potential", "reward_terms"]
