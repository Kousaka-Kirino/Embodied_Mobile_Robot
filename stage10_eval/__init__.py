"""
阶段 10 · 评测方法学：把「成功 80%」写成一个能站得住的结论
==========================================================

为什么这一阶段单独存在
----------------------
前面九个阶段都在回答「怎么做得更好」，这一阶段回答的是「**怎么证明**它更好」。
一个数字要能写进简历、能回答面试官的三连问（「多少张图？」「区间多宽？」「跟谁比？」），
至少需要三样东西：

- **区间**：``9/12`` 不等于「75%」，要写成 ``75% [47%, 91%] (n=12)``；
- **配对**：同一张地图上，A 成 B 败才算一次有效对比，McNemar 只数这种格子；
- **兜底**：``ppo + shield`` 不是用来涨分的，是回答「真机上敢不敢让它跑」。

模块地图
--------
- :mod:`stage10_eval.stats`       —— Wilson 区间、bootstrap（配对）区间、McNemar 精确检验
- :mod:`stage10_eval.benchmark`   —— 统一的主表：策略 × 套件 × 地图，落 JSON、出 Markdown
- :mod:`stage10_eval.shield`      —— 给任意策略套一层「物理上刹得住」的安全层
- :mod:`stage10_eval.verify_stage10` —— 18 项验收 + 三张图

三条容易被忽略的口径
--------------------
1. **SPL 的参考长度**：这里用「起终点能直视就取直线，否则取 A* 拉直后的折线」。
   只用 A* 折线会低估策略（网格路径比直线长），SPL 会出现 1.02 这种假象；
   反过来 A* 要离墙 0.27 m、策略只需 0.22 m，也会出现 1.01，所以 ``Case.spl`` 裁到 1.0。
2. **每回合新建环境**：DWA 有卡死检测器、行人状态、belief grid，复用环境会让上一张图的
   状态漏进下一张。``run_suite`` 每个回合都 ``EMREnv(...)`` + 新建策略实例。
3. **区间不是误差棒**：Wilson / bootstrap 给的是「真值可能在哪儿」，
   不是「这个数上下抖多少」。样本少时它比误差棒宽得多——那正是它诚实的表现。

实测（本机，见 ``outputs/stage10_report.txt``）
---------------------------------------------
- Wilson：p=0.30、n=20、2000 次模拟覆盖率 97.7%；4/20 宽 33.5 个点 vs 40/200 宽 11.0 个点（3.04×）
- bootstrap：N(20, 4²)、n=60、40 次重复覆盖率 90%
- McNemar：9:1 → p=0.0215；卡方近似 p=0.0269
- 6 张 easy 图：DWA 6/6、PP 5/6、随机 0/6，McNemar 6:0 → p=0.031
- 出三张图 0.8 s
"""

from __future__ import annotations

from stage10_eval.benchmark import (
    BENCHMARK,
    BenchResult,
    Case,
    benchmark,
    build_factories,
    compare,
    main_table,
    run_case,
    run_suite,
)
from stage10_eval.shield import ShieldedPolicy
from stage10_eval.stats import (
    Rate,
    bootstrap_diff_ci,
    bootstrap_mean_ci,
    mcnemar,
    paired_diff_text,
    rate_text,
    wilson_interval,
)

__all__ = [
    "BENCHMARK",
    "BenchResult",
    "Case",
    "Rate",
    "ShieldedPolicy",
    "benchmark",
    "bootstrap_diff_ci",
    "bootstrap_mean_ci",
    "build_factories",
    "compare",
    "main_table",
    "mcnemar",
    "paired_diff_text",
    "rate_text",
    "run_case",
    "run_suite",
    "wilson_interval",
]
