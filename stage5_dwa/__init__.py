"""
阶段 5 · DWA 局部规划：在「往哪走」之后回答「这一拍怎么打轮」。

模块地图
--------
- :mod:`stage5_dwa.window` —— 动态窗口：以当前 (v, ω) 为中心、按加速度上限
  能到达的速度区间，以及在这个窗口里撒 9×15 = 135 个候选。
- :mod:`stage5_dwa.rollout` —— 把每个候选推演成未来 1 秒的圆弧轨迹，
  再拿阶段 1 的距离场一次性读出「这条轨迹会不会撞」。
- :mod:`stage5_dwa.scoring` —— 四项打分（朝向 / 净空 / 贴合 / 速度），
  加权求和选最优；批量版与逐条版逐位一致。
- :mod:`stage5_dwa.dwa` —— 把上面三块组成 ``DwaController.step()``：
  选局部目标 → 采样 → 否决会撞的 → 打分 → 卡死检测与恢复。

为什么需要这一层
----------------
阶段 4 的 A* 给出的是**几何上最短的折线**，它不知道两件事：

1. 车不是质点，也不能瞬移：从当前速度出发，这一拍最多只能改变多少；
2. 下一拍世界会变（阶段 8 的行人），而 A* 一旦算完就不再更新。

DWA（Fox et al. 1997）的答案是「每拍重新算一次，但只在可达的速度窗口里算」。
代价是一拍要推演 135 条轨迹 —— 所以这一阶段真正的工程问题是**怎么让它够快**：

- 推演用匀速圆弧的闭式解，不做数值积分；
- 碰撞检查查距离场，不做射线求交；
- 135 条候选一次性摊成 ``(135, 21, 3)`` 的数组，而不是 135 次 Python 循环。

实测（12 张 benchmark 图闭环，见 ``outputs/stage5_report.txt``）：

- 单拍决策 **0.34 ms**（p95 0.58 ms），预算 15 ms；
- 12/12 到达，实际路程平均是 A* 网格最优的 **0.94 倍**
  （拉直后的路径本来就可能比八邻接网格最优更短）；
- 全程最小净空 0.269 m ≥ 车半径 - 2.5 cm 的量化误差；
- 卡死恢复在 20 s 的死角测试里触发 5 次，没穿墙。

一个踩过的坑
------------
第一版拿「整段最小净空」打分，车会在 1.2 m 宽的缝口停住：穿缝时轨迹中段
必然贴墙，于是「站着不动」得分反而更高。改成**判撞看整段最小值、打分看末端
净空**之后才正常 —— 细节见 :func:`stage5_dwa.rollout.end_clearance`。
"""
from __future__ import annotations

from stage5_dwa.dwa import DwaController, DwaResult, dwa_step
from stage5_dwa.rollout import (
    clearance_batch,
    collision_time,
    describe_traj,
    end_clearance,
    grid_indices,
    hits,
    min_clearance,
    rollout_arc,
    rollout_batch,
)
from stage5_dwa.scoring import (
    ScoreParts,
    clearance_score,
    clearance_score_batch,
    combine,
    distance_to_polyline,
    heading_score,
    heading_score_batch,
    path_score,
    path_score_batch,
    score_batch,
    score_trajectory,
    speed_score,
    speed_score_batch,
)
from stage5_dwa.window import Window, dynamic_window, sample_controls

__all__ = [
    "DwaController",
    "DwaResult",
    "ScoreParts",
    "Window",
    "clearance_batch",
    "clearance_score",
    "clearance_score_batch",
    "collision_time",
    "combine",
    "describe_traj",
    "distance_to_polyline",
    "dwa_step",
    "dynamic_window",
    "end_clearance",
    "grid_indices",
    "heading_score",
    "heading_score_batch",
    "hits",
    "min_clearance",
    "path_score",
    "path_score_batch",
    "rollout_arc",
    "rollout_batch",
    "sample_controls",
    "score_batch",
    "score_trajectory",
    "speed_score",
    "speed_score_batch",
]
