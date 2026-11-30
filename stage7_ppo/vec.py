"""
阶段 7 · 并行环境：单环境 600 步/秒不够，8 个一起上

``DummyVecEnv``（串行）与 ``SubprocVecEnv``（多进程）的区别只有一行，
但在这台机器上是 600 步/秒 和 4000 步/秒 的区别 —— 200k 步的 quick
训练从 5.5 分钟压到 1 分钟。

Windows 上的两个坑
------------------
1. ``SubprocVecEnv`` 用 ``spawn`` 起进程：子进程会重新 import 主模块，
   所以入口必须有 ``if __name__ == "__main__":``，否则无限递归。
2. 每个子环境的种子必须不同（``seed + i``），否则 8 个环境在同一个种子上
   抽到同一张地图、同一条噪声序列 —— 相当于 batch size 小了 8 倍。
"""
from __future__ import annotations

import pathlib


from stage0_env.config import GAMMA, N_ENVS, TRAIN_SEED
from stage6_env.emr_env import EMREnv


def make_env(
    difficulty: str = "mixed",
    *,
    split: str = "train",
    map_seed: int | None = None,
    noise: bool = True,
    seed: int = 0,
    monitor_dir: pathlib.Path | None = None,
) -> callable:
    """返回一个 thunk：调用它才会真正创建环境（VecEnv 的约定）。"""

    from stable_baselines3.common.monitor import Monitor

    def _thunk():
        env = EMREnv(
            difficulty=difficulty,
            split=split,
            map_seed=map_seed,
            noise=noise,
        )
        if monitor_dir is not None:
            monitor_dir.mkdir(parents=True, exist_ok=True)
            env = Monitor(env, filename=str(monitor_dir / "monitor.csv"))
        else:
            env = Monitor(env)
        env.reset(seed=seed)
        return env

    return _thunk


def make_vec_env(
    n_envs: int = N_ENVS,
    *,
    difficulty: str = "mixed",
    split: str = "train",
    seed: int = TRAIN_SEED,
    subproc: bool = True,
    norm_reward: bool = True,
) -> VecEnv:
    """8 个环境 + 可选的奖励归一化。

    奖励里同时有 −0.01 的步数项和 +15 的终局项，比值 1500:1；不归一化时
    价值网络的 loss 会被终局项主导，critic 学得慢。``VecNormalize`` 只归
    一化**奖励**，观测本来就是 [-1, 1]，不需要再动（也不该动，不然存下来
    的模型换个环境就读不懂输入了）。
    """
    if n_envs < 1:
        raise ValueError(f"n_envs 至少 1，收到 {n_envs}")

    # 刻意延迟到这里：``SubprocVecEnv`` 的子进程会重新 import 本模块，
    # 顶部 import stable_baselines3 会让每个 worker 都加载一遍 torch。
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize
    thunks = [
        make_env(
            difficulty,
            split=split,
            seed=seed + i,
            monitor_dir=(pathlib.Path("runs") / "monitor" if norm_reward else None),
        )
        for i in range(n_envs)
    ]
    vec: VecEnv
    if subproc and n_envs > 1:
        vec = SubprocVecEnv(thunks)
    else:
        vec = DummyVecEnv(thunks)
    if norm_reward:
        vec = VecNormalize(vec, norm_obs=False, norm_reward=True, clip_reward=5.0, gamma=GAMMA)
    return vec


__all__ = ["make_env", "make_vec_env"]
