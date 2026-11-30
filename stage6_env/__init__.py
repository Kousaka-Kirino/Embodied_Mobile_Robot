"""
阶段 6 · Gymnasium 环境：把前五个阶段拼成一个能训练的东西

模块地图
--------
``dynamics.py``    动作 (v, ω) → 5 维位姿的**一步推进**（加速度限幅 + 5 个 RK4 子步）
``reward.py``      奖励的五项分解（势函数进度 + 步数 + 动作速率 + 净空 + 终局）
``episode.py``     回合账本：结局只能落在 FAILURE_MODES ∪ {reached}
``emr_env.py``     ``EMREnv``：观测 123 维、动作 2 维、10 Hz 控制、5 Hz 语义
``verify_stage6.py`` 20 项验收（含 gymnasium 自带的 check_env）

为什么环境要单独成阶段
--------------------
前五个阶段的模块各自都验过了，但「验过」不等于「拼起来能训练」：
动作的含义、观测的顺序、终止与截断的语义、随机性的来源，任何一处不一致，
PPO 学不到东西，而且**报出来的曲线看起来还挺像在学习**（奖励在涨、熵在掉），
等发现「其实是在原地转圈」已经浪费了两小时。Gymnasium 的接口就是那份契约。

三条容易踩的语义
----------------
1. ``terminated`` 与 ``truncated`` 必须分开：撞了/到了是 terminated（真结束，
   回报不再往下传）；超时/卡死是 truncated（只是把这一集切断，bootstrap 还要算）。
   把 truncated 当 terminated 写，价值估计会系统性偏低。
2. 观测必须**只由当前帧与历史帧**算出来，不许偷看地图真值；语义图来自
   ``stage2_perception.camera`` 的渲染结果，导航侧只把它当像素。
3. 随机性只有两个来源：``reset(seed=)`` 抽地图、扫描噪声用 ``self._rng``。
   两者都从同一个种子派生，所以「同 seed 同动作序列」必须逐位复现 ——
   这是阶段 10 能用配对检验比较策略的前提。

实测开销（参考机：RTX 4060 Laptop + i7，空载）
--------------------------------------------
一步 ≈ 1.6–1.7 ms（激光 1.4 ms + 观测 0.08 ms + 语义 0.06 ms/拍 + 物理 0.05 ms），
单环境 590–640 步/秒；8 个并行环境聚合约 4000–5000 步/秒。
这台笔记本被别的进程占着时会掉到 350–450，所以验收门槛是 300 而不是实测值。
"""
from __future__ import annotations

from stage6_env.dynamics import (
    MAX_STEP_DISTANCE,
    action_bounds,
    clip_action,
    execute,
    twist_of,
)
from stage6_env.emr_env import SEM_EVERY, EMREnv, EpisodeResult, act_action, act_twist
from stage6_env.episode import EpisodeTracker, collides
from stage6_env.reward import RewardTerms, potential, reward_terms

__all__ = [
    "MAX_STEP_DISTANCE",
    "SEM_EVERY",
    "EMREnv",
    "EpisodeResult",
    "EpisodeTracker",
    "RewardTerms",
    "act_action",
    "act_twist",
    "action_bounds",
    "clip_action",
    "collides",
    "execute",
    "potential",
    "reward_terms",
    "twist_of",
]
