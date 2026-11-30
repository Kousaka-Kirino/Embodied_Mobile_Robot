"""
阶段 9：视觉语义 —— 那把它看不见的椅子
========================================

为什么单独立一个阶段
--------------------
LiDAR 只测「几何」，任何**低矮的、贴地的、玻璃的**东西都不在它的回波里。
本项目最典型的是椅子：高度 0.15 m，`LIDAR_HEIGHT=0.18` 的 2D 扫描平面在车体
中心高度上，光线从椅子顶上飞过去，栅格地图里那一格仍然是「自由」。

所以这一阶段的命题不是「学会分割」，而是：**相机能否补上激光的盲区，
并且补上以后真的让车绕过去**。为此这里造了一个只有相机能看见的椅子，
对比三种策略：

- `BlindPolicy`：只有激光（等价于阶段 5–8 的 DWA）。
- `VisionPolicy`：激光 + 自己训练的分割模型（5 Hz 检测）。
- `OraclePolicy`：激光 + 真值语义（上限对照，不是可部署方案）。

实测（10 张测试图，2000–2009）：盲走成功 0%、撞椅 100%；视觉成功 100%、
撞椅 0%、平均 23.4 s；真值上限 100%、23.1 s。即视觉把成功率从 0 抬到
100%，与上限的差距为 0 pt。

模块地图
--------
- ``dataset.py``：自标注数据。真值语义来自 ``camera.render_semantic``，
  再叠成像扰动（增益/偏移/模糊/噪声）与椅子；**阴影已关闭**，因为把地面
  压暗会让模型把「暗」当成家具（见数据集那段注释）。
- ``model.py``：两下两上带跳连的小 U-Net（103,477 参数）、推理与 IoU 指标。
- ``train.py``：加权交叉熵 + Adam + 余弦退火，20 epoch 约 1 分钟。
- ``chairs.py``：那把椅子的定义、放置（压在路径上、净空 ≥ 0.85 m）与绘制。
- ``fusion.py``：语义图 → 栅格。**单位是这里最容易错的地方**：BEV 像素
  边长 0.0625 m，栅格边长 0.05 m，两者不能混用（``sem_to_cells`` 的
  ``res`` 默认必须取 ``GRID_RES``）。
- ``scenario.py``：闭环场景与三种策略。视觉障碍写进 belief grid 后
  **用当前位姿重跑 A***，再由 DWA 跟踪；只把椅子当 DWA 的圆障碍会让局部
  目标落在椅子后面，车会原地打转到超时。

三个容易踩的坑（都已写进代码注释）
----------------------------------
1. 像素坐标（0.0625 m）与栅格坐标（0.05 m）是两个单位系统，混用会让
   障碍整体偏移 25%，A* 绕的是一团空气。
2. 分割模型会「幻影」：暗地面、阴影边界被误判成家具。此时车会被一团
   不存在的墙围死，表现为 60 s 不动、``reason == "blocked"``。解法是
   误检抑制（开运算 + 最小面积 + 最近距离门 + 两帧一致）加上自愈：
   连续 5 拍没有可行候选就擦掉车周围 1.2 m 的视觉格并重规划。
3. 拟合出来的「家具圆」会把椅子和旁边的柜子/墙合并成一个 r≈0.5 m 的
   大圆，把走廊整个堵死；所以这里按像素进栅格，不做聚类。

验收
----
``python -m stage9_vision.verify_stage9`` 共 18 项：数据契约、成像扰动、
划分不相交、参数量、确定性、mIoU ≥ 0.60（家具 ≥ 0.60、行人 ≥ 0.45）、
融合几何误差 ≤ 0.15 m、距离门、椅子放置、主结果（+100 pt）、上限对照、
视觉预算 ≤ 25 ms、可复现、幻影自愈。实测单次检测 9.5–10.4 ms（5 Hz 运行）。
"""

from __future__ import annotations

from stage9_vision.chairs import (
    CHAIR_RADIUS,
    Chair,
    chairs_array,
    collides,
    describe,
    grid_with_cells,
    grid_with_chairs,
    nearest_chair,
    overlay_chairs,
    place_chairs,
)
from stage9_vision.dataset import (
    CLASS_NAMES,
    Sample,
    build_samples,
    class_frequency,
    describe_dataset,
    load_arrays,
    paint,
    sample_poses,
    save_dataset,
    style_for,
)
from stage9_vision.fusion import (
    DETECT_RANGE,
    MIN_AREA_PX,
    MIN_DETECT_RANGE,
    OBSTACLE_CLASSES,
    Detection,
    bev_to_world,
    bev_to_world_grid,
    detect_obstacles,
    detections_array,
    free_ratio,
    pedestrian_ratio,
    sem_to_cells,
    world_to_bev,
)
from stage9_vision.model import (
    WEIGHTS_PATH,
    build_model,
    confusion,
    count_parameters,
    describe_confusion,
    iou_per_class,
    load_weights,
    mean_iou,
    pixel_accuracy,
    predict,
    save_weights,
    to_tensor,
)
from stage9_vision.scenario import (
    VISION_BUDGET_MS,
    BlindPolicy,
    OraclePolicy,
    Scenario,
    TrapResult,
    VisionPolicy,
    build_scenario,
    run_episode,
    run_suite,
    summarize,
    table,
)

__all__ = [
    # dataset
    "CLASS_NAMES",
    "Sample",
    "build_samples",
    "class_frequency",
    "describe_dataset",
    "load_arrays",
    "paint",
    "sample_poses",
    "save_dataset",
    "style_for",
    # model
    "WEIGHTS_PATH",
    "build_model",
    "confusion",
    "count_parameters",
    "describe_confusion",
    "iou_per_class",
    "load_weights",
    "mean_iou",
    "pixel_accuracy",
    "predict",
    "save_weights",
    "to_tensor",
    # chairs
    "CHAIR_RADIUS",
    "Chair",
    "chairs_array",
    "collides",
    "describe",
    "grid_with_cells",
    "grid_with_chairs",
    "nearest_chair",
    "overlay_chairs",
    "place_chairs",
    # fusion
    "DETECT_RANGE",
    "MIN_AREA_PX",
    "MIN_DETECT_RANGE",
    "OBSTACLE_CLASSES",
    "Detection",
    "bev_to_world",
    "bev_to_world_grid",
    "detect_obstacles",
    "detections_array",
    "free_ratio",
    "pedestrian_ratio",
    "sem_to_cells",
    "world_to_bev",
    # scenario
    "VISION_BUDGET_MS",
    "BlindPolicy",
    "OraclePolicy",
    "Scenario",
    "TrapResult",
    "VisionPolicy",
    "build_scenario",
    "run_episode",
    "run_suite",
    "summarize",
    "table",
]
