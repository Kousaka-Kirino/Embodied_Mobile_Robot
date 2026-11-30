"""
阶段 0：环境、配置契约、运动学。

模块地图
--------
- `config.py`     全局常量真源（机器人尺寸、频率、观测布局、奖励权重……）
- `kinematics.py` 角度 wrap、动作映射、执行器限幅、位姿积分、坐标变换
- `plotting.py`   全项目共用的 matplotlib 设置与配色

这一阶段没有「算法」，只有「约定」。但后面 12 个阶段都长在它上面：
    - 如果你的观测维度是 123，那是 `config.OBS_DIM` 定义的；
    - 如果你的训练跑了 2 天发现单回合只有 6 秒，那是 `EPISODE_T_MAX` 写错了；
    - 如果仿真里到处撞墙而真机不撞，先回来检查 `limit_twist`。
"""
from __future__ import annotations

from .config import (  # noqa: F401
    ACTION_REPEAT,
    CONTROL_DT,
    OBS_DIM,
    ROBOT_RADIUS,
    SIM_DT,
    V_MAX,
    W_MAX,
)
from .kinematics import (  # noqa: F401
    action_to_twist,
    exact_step,
    limit_twist,
    rk4_step,
    twist_to_wheels,
    wheels_to_twist,
    wrap_angle,
)

__all__ = [
    "ACTION_REPEAT",
    "CONTROL_DT",
    "OBS_DIM",
    "ROBOT_RADIUS",
    "SIM_DT",
    "V_MAX",
    "W_MAX",
    "action_to_twist",
    "exact_step",
    "limit_twist",
    "rk4_step",
    "twist_to_wheels",
    "wheels_to_twist",
    "wrap_angle",
]
