"""
阶段 2 · 包入口。

这个包回答一个问题：**机器人此刻「看到」了什么？**

它只做三件事，而且刻意做得很便宜 —— 后面要在一秒钟里跑几十次：

模块地图
--------
    lidar.py        360 束激光：球体行进 + 量化噪声 + 丢点   （S6 起每个控制步一次）
    camera.py       6 m×6 m 俯视语义相机（96×96，5 类）+ 渲染成 RGB
    observation.py  把上面两个 + 位姿 + 目标拼成 123 维观测，含 3 帧历史

单个控制步的实测开销（RTX 4060 Laptop，单线程 NumPy）::

    激光 1.3 ms + 相机 0.12 ms + 观测 0.08 ms ≈ 1.5 ms  ->  约 660 步/秒

最小用法::

    from stage2_perception.observation import ObservationBuilder
    ob = ObservationBuilder()
    ob.reset(ranges)                     # 第一帧要把历史窗填满
    obs = ob.build(state, goal, prev_action, ranges, sem=sem, peds=peds)
"""
from __future__ import annotations

from stage2_perception.camera import (
    SEM_RGB,
    bev_axes,
    render_rgb,
    render_semantic,
    sem_ratio,
)
from stage2_perception.lidar import (
    LidarStats,
    beam_angles,
    scan,
    scan_static,
    to_bins,
    wedge_clearance,
)
from stage2_perception.observation import (
    OBS_SLICES,
    ObservationBuilder,
    PedFeatures,
    describe_obs,
)

__all__ = [
    # 激光
    "beam_angles",
    "scan",
    "scan_static",
    "to_bins",
    "wedge_clearance",
    "LidarStats",
    # 相机
    "render_semantic",
    "render_rgb",
    "sem_ratio",
    "bev_axes",
    "SEM_RGB",
    # 观测
    "ObservationBuilder",
    "OBS_SLICES",
    "PedFeatures",
    "describe_obs",
]
