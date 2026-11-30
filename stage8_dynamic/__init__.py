"""
阶段 8：动态障碍、失败分类学与压力测试。

前七个阶段的世界是静止的：地图不动，人不存在，撞了就是撞墙。真实走廊里最难的
从来不是墙，而是「有人朝你走过来」。这一阶段把三件事补齐：

- :mod:`stage8_dynamic.pedestrian` —— 行人模型。``static`` / ``linear`` /
  ``social`` / ``crossing`` 四种行为，A* 绕墙、彼此硬分离、``social`` 会侧向
  让开机器人。**只有 social 会让人**，``crossing`` / ``linear`` 是「不看路的
  通勤者」—— 否则压测里所有策略都零碰撞、指标没有区分度。
- :mod:`stage8_dynamic.failure` —— 失败分类学。把「失败了」拆成
  ``hit_wall`` / ``hit_pedestrian`` / ``timeout_blocked`` / ``timeout_oscillating`` /
  ``timeout_slow`` / ``stuck_spinning`` / ``stuck_blocked`` / ``out_of_bounds`` /
  ``error`` 九个细类，每一类都有可复现的判据（阈值写在模块顶部）。
- :mod:`stage8_dynamic.policies` —— 基线策略集合：A* 真值、纯跟踪、DWA、
  SocialDWA（把行人当圆：真撞否决 + 靠太近扣分）、刹车、随机。
- :mod:`stage8_dynamic.stress` —— 六个场景（empty / sparse / crowded / fast /
  crossing / queue）与「密度 × 速度」扫描，是阶段 10 主表的数据源。

两条教学点：

1. **硬否决与软惩罚的分工**。把「离人近」写成硬约束，6 个人的走廊里会一条
   候选轨迹都不剩，车直接停死（实测 crowded 成功率 100% → 40%）。正确做法是
   「真撞否决、舒适扣分」。
2. **测试要有区分度**。crowded 里的行人会主动躲，于是 DWA 和 SocialDWA 都是
   0% 撞人 —— 拿这个当判据等于什么都没测。要测「看不见行人」的后果，得去
   crossing（行人不让路）：DWA 20% 撞人、SocialDWA 0%。

实测（``python -m stage8_dynamic.verify_stage8``，15 项全过，约 35 s）：
机器人撞行人 20% → 0%（crossing，5 张图）；crowded 6 人成功率 100%；
密度 × 速度扫描 6 格全 100%，最近行人距离从 7.08 m 降到 0.57 m。
"""
from __future__ import annotations

from stage8_dynamic.failure import (
    CLEAR_TIGHT,
    LABELS,
    OSCILLATION_RATIO,
    PROGRESS_RATIO,
    V_STILL,
    W_SPIN,
    EpisodeTrace,
    FailureReport,
    classify,
    collect,
    run_trace,
)
from stage8_dynamic.pedestrian import (
    PED_AVOID_RANGE,
    PED_LOOKAHEAD,
    PED_PERSONAL_SPACE,
    PED_REPULSE_GAIN,
    PED_SEPARATION,
    Pedestrian,
    hits_pedestrian,
    nearest_pedestrian_distance,
    ped_positions,
    spawn_pedestrians,
    step_all,
    step_pedestrian,
)
from stage8_dynamic.policies import (
    AStarOracle,
    AStarOraclePolicy,
    BrakePolicy,
    DwaPolicy,
    PurePursuitPolicy,
    RandomPolicy,
    SocialDwaPolicy,
    speed_of,
)
from stage8_dynamic.stress import (
    DEFAULT_SEEDS,
    SCENARIOS,
    ScenarioResult,
    SweepResult,
    benchmark,
    density_sweep,
    run_scenario,
    table,
)

__all__ = [
    # pedestrian
    "PED_AVOID_RANGE", "PED_LOOKAHEAD", "PED_PERSONAL_SPACE", "PED_REPULSE_GAIN",
    "PED_SEPARATION", "Pedestrian", "hits_pedestrian", "nearest_pedestrian_distance",
    "ped_positions", "spawn_pedestrians", "step_all", "step_pedestrian",
    # failure
    "CLEAR_TIGHT", "LABELS", "OSCILLATION_RATIO", "PROGRESS_RATIO", "V_STILL",
    "W_SPIN", "EpisodeTrace", "FailureReport", "classify", "collect", "run_trace",
    # policies
    "AStarOracle", "AStarOraclePolicy", "BrakePolicy", "DwaPolicy",
    "PurePursuitPolicy", "RandomPolicy", "SocialDwaPolicy", "speed_of",
    # stress
    "DEFAULT_SEEDS", "SCENARIOS", "ScenarioResult", "SweepResult", "benchmark",
    "density_sweep", "run_scenario", "table",
]
