"""
阶段 7 · 用 PPO 学一个导航策略

阶段 6 把环境包装成了 Gymnasium 接口，但「能跑」不等于「能学会」。
这一阶段要回答的问题是：**在 123 维低维观测上，从零开始的 PPO 到底能学到什么程度？**

答案不体面，但真实（细节见 ``README.md`` 与 ``runs/*.csv``）：

- 纯 PPO 跑 400k–1.5M 步，easy 地图的成功率在 10%–40% 之间震荡，到不了计划里的 90%；
- 失败不是「不会走」，而是**学出了退化解**：原地转圈（不撞墙、耗到 4 s 判 stuck）、
  或者慢慢挪（不撞、也不到，耗到 60 s 判超时）；
- 根因有三个，一个比一个隐蔽：奖励尺度太小、势函数在远处被截断、
  **PBRS 的折扣偏置把「不动」变成了正收益**（见 ``stage6_env/reward.py`` 里
  ``R_PROGRESS_GAMMA`` 的注释，那是整个项目最值钱的一段排查）；
- 修完偏置之后仍然不稳，因为「探索」本身就是瓶颈：SB3 默认初始 ``log_std=0``，
  标准差 1.0 的均匀噪声把任何学到的均值都盖住了。

所以这一阶段最终交付的是**两条腿**：

1. ``imitation.py``：先让 DWA 当老师，采 6 万步演示、监督学一个 123→128→128→2 的
   小网络（验证 MSE 0.0049，单看动作 MAE 0.02），再把它灌进 PPO 的策略网络；
2. ``train.py``：从这份权重出发继续 PPO，同时把初始 ``log_std`` 压到 −1.5。

模块地图
--------
``vec.py``
    环境工厂与向量化封装。**子进程必须能重新 import 本模块而不加载 torch**，
    这是 Windows + ``spawn`` 的硬约束（否则 14 个 worker 会报 WinError 1455）。
``evaluate.py``
    固定种子集上的评测：成功率、SPL、平均用时、失败分布。策略只要「能被调用」即可
    （支持 ``.predict`` 的 SB3 模型、任意 ``callable``、以及 ``BCPolicy``）。
``health.py``
    训练体检回调：每 N 步抄指标（回报、熵、KL、解释方差）+ 在 val 地图上跑几局，
    追加一行 CSV。**单独成模块**，同样是为了让子进程别 import torch。
``imitation.py``
    行为克隆：采演示 → 训练小网络 → 包成策略 → 温启动 PPO。四件事一个文件，
    因为它们的正确性互相牵制（网络结构与 SB3 的 ``net_arch`` 必须逐层对齐）。
``train.py``
    命令行入口：建模型、挂回调、训练、落盘。顶部只 import 轻量模块，
    SB3 与 torch 都在函数里延迟加载。

三个反直觉点
------------
1. **奖励涨了不等于学会了**。v6 的回合奖励从 −6 涨到 +26，成功率却始终在 40% 以下——
   因为「少扣分」比「多得分」容易，策略完全可以靠不撞墙、不前进把回报刷上去。
   看训练曲线必须同时看成功率与失败分类，只看 reward 会被骗。
2. **6 张验证图的标准误是 ±30 个点**。二项分布 n=6 时，真实 60% 的模型有一半概率
   测出 33% 或 83%。所以本项目的结论表一律给 Wilson 区间（阶段 10 的主题），
   单个百分比数字不作为结论。
3. **温启动不是「换个初始化」那么简单**。SB3 的 ``log_std_init`` 默认 0（σ=1），
   对 [−1,1] 的动作空间等于每步乱撞；只搬均值、不动噪声尺度，温启动会被噪声淹没，
   曲线看起来像「温启动没用」。

快速上手
--------
.. code-block:: bash

    # 1) 采演示 + 训练 BC 网络（约 3 分钟）
    python -m stage7_ppo.imitation --collect --train --evaluate --n 20

    # 2) 从 BC 权重出发继续 PPO（约 20 分钟 / 120 万步）
    python -m stage7_ppo.train --preset quick --warm-start models/bc_policy.pt \
        --n-envs 8 --difficulty easy --out models/ppo_easy_v8

    # 3) 验收（14 项，含两张图）
    python -m stage7_ppo.verify_stage7
"""
from __future__ import annotations

from stage7_ppo.evaluate import (
    EvalRow,
    EvalSummary,
    act,
    difficulty_of,
    evaluate,
    evaluate_seeds,
    optimal_length,
    run_episode,
    seeds_for,
)
from stage7_ppo.health import CSV_COLUMNS, HealthLog
from stage7_ppo.imitation import (
    BCPolicy,
    BC_BATCH,
    BC_EPOCHS,
    BC_HIDDEN,
    BC_LR,
    BC_PATH,
    BC_STEPS,
    build_bc_net,
    collect_demonstrations,
    train_bc,
    warm_start_ppo,
)
from stage7_ppo.vec import make_env, make_vec_env

__all__ = [
    # vec
    "make_env",
    "make_vec_env",
    # evaluate
    "EvalRow",
    "EvalSummary",
    "act",
    "difficulty_of",
    "evaluate",
    "evaluate_seeds",
    "optimal_length",
    "run_episode",
    "seeds_for",
    # health
    "CSV_COLUMNS",
    "HealthLog",
    # imitation
    "BCPolicy",
    "BC_BATCH",
    "BC_EPOCHS",
    "BC_HIDDEN",
    "BC_LR",
    "BC_PATH",
    "BC_STEPS",
    "build_bc_net",
    "collect_demonstrations",
    "train_bc",
    "warm_start_ppo",
    # train
    "PRESETS",
    "build_model",
    "main",
]


_TRAIN_EXPORTS = {"PRESETS", "build_model", "main"}


def __getattr__(name: str):
    """延迟导出 `train.py` 里的三个名字。

    如果在包导入时就 `from stage7_ppo.train import ...`，那么
    `python -m stage7_ppo.train` 会先执行包、再执行同名模块，runpy 会
    警告 "found in sys.modules after import of package"。延迟到真正
    访问时再导入，既保留 `from stage7_ppo import build_model` 的写法，
    也不会在 `-m` 时重复导入。
    """
    if name in _TRAIN_EXPORTS:
        from stage7_ppo import train as _train

        return getattr(_train, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
