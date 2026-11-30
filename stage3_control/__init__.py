"""
阶段 3 · 包入口。

这个包回答一个问题：**给定「要去哪」和「看见什么」，这一拍该怎么打方向盘？**

它把「感知 → 动作」之间的那一层拆成三个可以单独验收的零件：

模块地图
--------
    pid.py      一维闭环控制器：抗饱和、微分低通、限幅        （速度环 + 航向环）
    pursuit.py  纯跟踪：把一条折线路径变成 (v, ω)            （阶段 4 起接 A* 的路径）
    shield.py   安全层：只允许「这一拍撞不上」的速度          （所有策略共用的最后一道闸）

为什么这三件事要单独成阶段
--------------------------
阶段 4 的 A* 只给「路怎么走」，阶段 5 的 DWA 只给「这一拍选哪个速度」，
阶段 7 的 PPO 只给「(v, ω) 该是多少」。**谁负责把 (v, ω) 变成轮速、谁负责
在快要撞上时否决**，是这三者共用的下层。先把下层钉死，上面三层才可以互换。

单个控制步的实测开销（单线程 NumPy）::

    实测 0.09 ms/步（同机复跑 0.082–0.108 ms 抖动）->  约 10 700 步/秒

比 10 Hz 的控制频率快三个数量级，所以后面做评测时不必担心控制层是瓶颈。

最小用法::

    from stage3_control.pursuit import PurePursuit, make_line
    from stage3_control.shield import SafetyShield

    pp = PurePursuit(lookahead=0.6, v_max=0.35)
    v, w = pp.step(state, make_line(6.0))
    dec = SafetyShield().filter(v, w, ranges, v_cur=state[3], dt=0.1)
"""
from __future__ import annotations

from stage3_control.pid import (
    PID,
    heading_metrics,
    simulate_first_order,
    simulate_heading_loop,
    step_metrics,
)
from stage3_control.pursuit import (
    PurePursuit,
    cross_track_rmse,
    make_arc,
    make_line,
    make_rectangle,
    make_s_curve,
    path_arclength,
    point_at_arclength,
    project_on_path,
)
from stage3_control.shield import (
    SafetyShield,
    ShieldDecision,
    brake_distance,
    front_wedge_mask,
    min_range_in_wedge,
)

__all__ = [
    # PID
    "PID",
    "simulate_first_order",
    "simulate_heading_loop",
    "heading_metrics",
    "step_metrics",
    # 纯跟踪
    "PurePursuit",
    "path_arclength",
    "project_on_path",
    "point_at_arclength",
    "make_line",
    "make_arc",
    "make_s_curve",
    "make_rectangle",
    "cross_track_rmse",
    # 安全层
    "SafetyShield",
    "ShieldDecision",
    "brake_distance",
    "front_wedge_mask",
    "min_range_in_wedge",
]
