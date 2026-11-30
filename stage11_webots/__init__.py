"""
阶段 11 · 把 2D 世界搬进 Webots（可选阶段）

前十个阶段的一切都跑在自建的 2D 差分仿真里：50 Hz、零外部依赖、完全可复现。
好处是快，坏处是「没人在真的渲染器里看过它」。这一阶段回答一个问题：

> 如果答辩现场有人要求「在 Webots 里跑一下」，需要改多少东西？

结论是：**算法一行不用改，需要改的是「接口契约」**。具体是五处，而且每一处
都不会报错，只会让行为慢慢变怪：

1. 世界坐标与 yaw 的轴角表示（``yaw_from_rotation``）；
2. 激光的束序：Webots 是 n 个点、两端都含、间距 ``fov/(n−1)``，我们是 n 个点、
   间距 ``2π/n``、不含 +π——直接按下标读会偏半束宽，fov 不是 2π 时偏 45°；
3. 时间步：Webots 每 20 ms 调一次控制器，我们 10 Hz 才决策一次（``SUBSTEPS``）；
4. 电机单位：rad/s 不是 m/s，也不是 RPM；
5. 位姿来源：只有 supervisor 能读真值，真机只能靠里程计（这一段用 supervisor）。

模块地图
--------
``proto.py``
    机器人 PROTO 文本**由 config 生成**，再被自带的解析器读回来比对——
    这样「改了轮半径忘了改 PROTO」会在验收里立刻红掉。
``scene.py``
    栅格地图 → ``.wbt``。核心是矩形合并：一颗一格一块 Box 要一万多个 Solid，
    合并后只剩 13 + 6 个。
``bridge.py``
    纯函数 + 一个不依赖 Webots 的 ``WebotsBridge``：坐标、束序、单位、时间步全在这里，
    因此可以在没有 Webots 的机器上验收。
``controller.py``
    真正跟 Webots 说话的 40 行胶水（``Robot``/``Motor``/``Lidar`` 都在函数内 import），
    本机不执行。

本阶段**没有**在真 Webots 里跑过——机器上没装，验收是 ``--dry-run`` 的契约检查
（18 项）。这一点必须写在文档里，不能让人误以为「已在 Webots 中验证」。
"""
from __future__ import annotations

from stage11_webots.bridge import (
    SUBSTEPS,
    SensorFrame,
    VehicleCommand,
    WebotsBridge,
    nearest_index_table,
    ours_angles,
    scan_webots_to_ours,
    state_to_webots,
    twist_to_wheels,
    webots_angles,
    webots_to_state,
    wheel_angular_velocity,
    wheel_rpm,
    wrap_angle,
    yaw_from_rotation,
)
from stage11_webots.proto import EXPECTED_FIELDS, describe_proto, parse_proto, robot_proto_text
from stage11_webots.scene import (
    describe_scene,
    merge_rectangles,
    parse_world,
    rect_area,
    row_runs,
    world_text,
)

__all__ = [
    # bridge
    "SUBSTEPS",
    "SensorFrame",
    "VehicleCommand",
    "WebotsBridge",
    "nearest_index_table",
    "ours_angles",
    "scan_webots_to_ours",
    "state_to_webots",
    "twist_to_wheels",
    "webots_angles",
    "webots_to_state",
    "wheel_angular_velocity",
    "wheel_rpm",
    "wrap_angle",
    "yaw_from_rotation",
    # proto
    "EXPECTED_FIELDS",
    "describe_proto",
    "parse_proto",
    "robot_proto_text",
    # scene
    "describe_scene",
    "merge_rectangles",
    "parse_world",
    "rect_area",
    "row_runs",
    "world_text",
]
