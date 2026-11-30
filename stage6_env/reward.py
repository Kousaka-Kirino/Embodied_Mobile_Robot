"""
阶段 6 · 奖励：把「做得好不好」拆成五个可测量的项。

::

    r = r_progress + r_step + r_action_rate + r_clearance + r_terminal

五项的分工（括号里是 ``stage0_env/config.py`` 的常量）::

    r_progress     = k·(γ·φ(s') − φ(s))             （k=R_PROGRESS_SCALE=5，GAMMA=0.99）
    φ(s)           = −min(d_g, 12) / 12             （PHI_DISTANCE_CAP=12）
    r_step         = −0.01                          （R_STEP）
    r_action_rate  = −0.02·‖a_t − a_{t−1}‖²         （R_ACTION_RATE）
    r_clearance    = −0.05·max(0, 0.30 − d_min)/0.30（R_CLEARANCE / CLEARANCE_SAFE）
    r_terminal     = +15 到达 / −10 碰撞 / −5 超时或卡死（R_GOAL / R_COLLISION / R_TRUNCATED_FAIL）

为什么进度项要写成 γφ' − φ 而不是「离目标近了多少」
--------------------------------------------------
``φ(s') − φ(s)`` 在每一步都告诉策略「你刚才那一步让距离缩短了多少」，但它有一个
隐蔽的偏差：每一步都奖励一点点，哪怕绕远路，只要**当下**在靠近。用 ``γφ' − φ``
（Ng et al. 1999 的势函数形式）把偏差项扣掉，整条轨迹的累计值就只跟「起点势 −
终点势」有关，与路径无关 —— 也就是说，进度项不再奖励"磨蹭着靠近"，只奖励
"真的把势降下去"。

这也是为什么 ``γ`` 必须与训练时一致：SB3 的 ``PPO`` 用 ``gamma=0.99`` 算
GAE，如果这里用 ``1.0``，理论保证就断了，实测的表现是「越训练越爱绕圈」。

为什么不做「撞了才罚」的一步惩罚
--------------------------------
因为稀疏奖励学不动。``R_COLLISION=-10`` 是终点信号，但在这之前，一条
"贴着墙 5 cm 冲过去"和"离墙 1 m 走"的轨迹在奖励上完全一样 —— 净空项就是
补这个缺口的软引导，它**不能替代碰撞判定**（那 0.3 m 的饱和设计见下）。

为什么进度项还要乘 5
--------------------
尺度为 1 时，全速朝目标走一步只值 ``0.01``——正好被步数惩罚 ``-0.01`` 抵消；
而「原地转圈」不位移（不撞墙、也没有负的进度项），净收益就是 ``-0.01``。
两者只差 0.005/步，但一次碰撞要付 ``-10``（相当于 2000 步），
于是「转圈直到卡死」在期望回报上确实不比「冒险前进」差。
阶段 7 的首轮训练就是这么栽的：200k 步里成功率卡在 20%，stuck 反而涨到 80%。

乘 ``R_PROGRESS_SCALE`` 之后前进的净收益变成 ``+0.04/步``，与站着不动拉开两个数量级。
这**不会改变最优策略**：塑形项乘常数等价于把势函数换成 ``c·φ``，
Ng et al. 1999 的「任意势函数都不改变最优策略」对 ``c·φ`` 同样成立。
这也是本项目唯一一个「为了学得动而调、但不改变问题定义」的旋钮。

三个容易写错的地方
------------------
1. **尺度**：进度项最大约 ``k·(1+γ)``（k=R_PROGRESS_SCALE，每拍最多降 12 m 的势）；步惩罚与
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
    gamma: float = GAMMA,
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
        gamma: 与训练一致的折扣因子。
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
