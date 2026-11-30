"""
emr · 具身移动机器人（Embodied Mobile Robot）的统一入口

这个包**不重新实现任何算法**：它只是把 13 个阶段里已经验收过的零件
按「一次完整的活」拼起来，并给一个命令行。

一句话用法::

    python -m emr map --seed 2001 --out map.png        # 看一张地图
    python -m emr navi --seed 2001 --policy dwa        # 规划 + 走到目标
    python -m emr demo --seed 2001                     # 语言指令 → 到达（阶段 12）
    python -m emr eval --n 5 --suite easy50            # 跑一小张对比表

为什么要有这一层
----------------
阶段 0–12 每个都有自己的 ``verify_stageN.py``，但那是「验收」不是「使用」：
调用者要先知道 ``make_map`` 返回 ``MapSpec``、A* 要 ``inflation_mask``、
DWA 要 ``project_on_path``……这些细节对写教程是必要的，对使用者不是。
``emr.api`` 把这些包成三个函数（``build`` / ``navigate`` / ``evaluate``），
``emr.cli`` 再包成四条命令。

依赖方向（不变的规矩）
----------------------
``emr`` 依赖 ``stage*``，``stage*`` **不依赖** ``emr``。
如果你发现某个阶段 import 了 ``emr``，那就是循环依赖的开始。
"""
from __future__ import annotations

from emr.api import (
    NavResult,
    build,
    compare_policies,
    evaluate,
    navigate,
    run_command,
    save_map_figure,
)

__version__ = "1.0.0"

__all__ = [
    "NavResult",
    "build",
    "compare_policies",
    "evaluate",
    "navigate",
    "run_command",
    "save_map_figure",
    "__version__",
]
