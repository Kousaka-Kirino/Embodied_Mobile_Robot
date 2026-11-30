"""
阶段 11 · Webots 机器人描述（PROTO 文本）

为什么「生成文本」而不是「手写 .proto 文件」
--------------------------------------------
手写一份 PROTO 也能跑，但它会和 ``stage0_env/config.py`` 悄悄脱钩：
改了轮半径、忘了改 PROTO，仿真里的车就和训练时的运动学不是同一台车。
所以这里让 PROTO **由常量生成**，验收项之一就是「把生成结果解析回来，
每个字段都等于 config 里的值」。

这个文件只负责「机器人长什么样、有哪些传感器」，不负责场景（见 ``scene.py``）
和控制回路（见 ``controller.py``）。
"""
from __future__ import annotations

import re

from stage0_env.config import (
    BEV_PX,
    LIDAR_BEAMS,
    LIDAR_R_MAX,
    LIDAR_R_MIN,
    ROBOT_LENGTH,
    ROBOT_WIDTH,
    WHEEL_BASE,
    WHEEL_RADIUS,
)

#: 车体高度（米）。差速车在 2D 里没有高度，进 3D 必须有，取 0.16 m。
BODY_HEIGHT = 0.16
#: 车体质量（千克），只影响动力学观感，不参与控制。
BODY_MASS = 8.0
#: 车轮宽度（米）。
WHEEL_WIDTH = 0.04
#: 激光雷达安装高度（米）。Webots 的 Lidar 是水平扫描，高度只影响遮挡关系。
LIDAR_HEIGHT = 0.18
#: 相机安装高度与俯角（度）。俯视地面才能看到 6 m×6 m 的鸟瞰范围。
CAMERA_HEIGHT = 0.75
CAMERA_TILT_DEG = -90.0


def _f(value: float) -> str:
    """把浮点数写成 Webots 习惯的短形式（避免 0.22000000000000003）。"""
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    return text if text not in ("", "-0") else "0"


def robot_proto_text(name: str = "EMRRobot") -> str:
    """生成完整的机器人 PROTO 文本（差速底盘 + 360° 激光 + 俯视相机）。"""
    wheel_y = WHEEL_BASE / 2.0
    return f"""#VRML_SIM R2023b utf8
# 由 stage11_webots/proto.py 生成，请勿手改；改常量请改 stage0_env/config.py
PROTO {name} [
  field SFVec3f translation 0 0 0
  field SFRotation rotation 0 0 1 0
  field SFString controller "<extern>"
  field SFBool supervisor FALSE
]
{{
  Robot {{
    translation IS translation
    rotation IS rotation
    controller IS controller
    supervisor IS supervisor
    children [
      Shape {{
        appearance PBRAppearance {{
          baseColor 0.12 0.23 0.44
          roughness 0.6
          metalness 0.1
        }}
        geometry Box {{ size {_f(ROBOT_LENGTH)} {_f(ROBOT_WIDTH)} {_f(BODY_HEIGHT)} }}
      }}
      Lidar {{
        translation 0 0 {_f(LIDAR_HEIGHT)}
        numberOfLayers 1
        horizontalResolution {LIDAR_BEAMS}
        fieldOfView 6.283185307179586
        minRange {_f(LIDAR_R_MIN)}
        maxRange {_f(LIDAR_R_MAX)}
        type "rotating"
        noise 0.0
      }}
      Camera {{
        translation 0 0 {_f(CAMERA_HEIGHT)}
        rotation 1 0 0 {_f(CAMERA_TILT_DEG * 3.141592653589793 / 180.0)}
        fieldOfView 1.0471975511965976
        width {BEV_PX}
        height {BEV_PX}
        near 0.05
      }}
    ]
    name "{name}"
    boundingObject Box {{ size {_f(ROBOT_LENGTH)} {_f(ROBOT_WIDTH)} {_f(BODY_HEIGHT)} }}
    physics Physics {{ density -1 mass {_f(BODY_MASS)} }}
    {_wheel_node("left wheel", wheel_y, 1.0)}
    {_wheel_node("right wheel", -wheel_y, 1.0)}
  }}
}}"""


def _wheel_node(name: str, y: float, direction: float) -> str:
    """单个驱动轮：圆柱绕 y 轴转 90°，让轮面立在 x-z 平面上。"""
    return f"""HingeJoint {{
      jointParameters HingeJointParameters {{ axis 0 1 0 anchor 0 {_f(y)} 0 }}
      device [
        RotationalMotor {{ name "{name}" maxVelocity 20.0 }}
        PositionSensor {{ name "{name} sensor" }}
      ]
      endPoint Solid {{
        translation 0 {_f(y)} 0
        name "{name}"
        children [
          Shape {{
            appearance PBRAppearance {{ baseColor 0.08 0.08 0.1 roughness 0.9 }}
            geometry Cylinder {{ radius {_f(WHEEL_RADIUS)} height {_f(WHEEL_WIDTH)} }}
          }}
        ]
        boundingObject Cylinder {{ radius {_f(WHEEL_RADIUS)} height {_f(WHEEL_WIDTH)} }}
        physics Physics {{ density -1 mass 0.5 }}
      }}
    }}"""


#: 生成结果里必须出现的字段，以及它们的期望值来源。验收项 1 逐条比对。
EXPECTED_FIELDS: dict[str, float] = {
    "wheel_radius": WHEEL_RADIUS,
    "wheel_base": WHEEL_BASE,
    "body_length": ROBOT_LENGTH,
    "body_width": ROBOT_WIDTH,
    "lidar_resolution": float(LIDAR_BEAMS),
    "lidar_max_range": LIDAR_R_MAX,
    "lidar_min_range": LIDAR_R_MIN,
    "camera_pixels": float(BEV_PX),
}


def parse_proto(text: str) -> dict[str, float]:
    """把 PROTO 文本解析成「字段名 → 数值」，供验收与自检使用。

    这里**不**依赖 Webots 的解析器（本机也没有）。也不打算写一个完整的 VRML 解析器：
    VRML 的节点属性是 ``key value`` 而不是 XML 的 ``key="value"``，标准库解析不了。
    但这份文本是我们自己生成的、格式固定，所以按**已知字段**做定向抽取就够用，
    而且抽取失败时会立刻抛错（不会静默返回 0）。
    """
    def grab(pattern: str, cast=float, *, count: int = 1) -> list:
        found = re.findall(pattern, text)
        if len(found) < count:
            raise ValueError(f"PROTO 里找不到 {pattern!r}（期望至少 {count} 处）")
        return [cast(v) for v in found[:count]]

    # 轮子：第一个 Cylinder 是驱动轮（车体是 Box，不会混淆）
    wheel_radius = grab(r"Cylinder \{ radius ([0-9.]+)")[0]
    anchors = grab(r"axis 0 1 0 anchor 0 (-?[0-9.]+) 0", float, count=2)
    box = re.search(r"geometry Box \{ size ([0-9.]+) ([0-9.]+) ([0-9.]+) \}", text)
    if box is None:
        raise ValueError("PROTO 里找不到车体的 Box size")
    body_size = [float(g) for g in box.groups()]
    return {
        "wheel_radius": wheel_radius,
        "wheel_base": 2.0 * max(abs(anchors[0]), abs(anchors[1])),
        "body_length": body_size[0],
        "body_width": body_size[1],
        "lidar_resolution": grab(r"horizontalResolution (\d+)")[0],
        "lidar_max_range": grab(r"maxRange ([0-9.]+)")[0],
        "lidar_min_range": grab(r"minRange ([0-9.]+)")[0],
        "camera_pixels": grab(r"width (\d+)")[0],
        "n_wheels": float(len(re.findall(r"HingeJoint \{", text))),
        "n_motors": float(len(re.findall(r"RotationalMotor \{", text))),
    }


def describe_proto(values: dict[str, float]) -> str:
    """一行摘要，用在验收报告与教程里。"""
    return (
        f"轮半径 {values['wheel_radius']:.3f} m、轮距 {values['wheel_base']:.3f} m、"
        f"车体 {values['body_length']:.2f}×{values['body_width']:.2f} m、"
        f"激光 {int(values['lidar_resolution'])} 束 {values['lidar_max_range']:.1f} m、"
        f"相机 {int(values['camera_pixels'])}×{int(values['camera_pixels'])}"
    )
