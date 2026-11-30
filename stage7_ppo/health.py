"""
阶段 7 · 训练体检回调（单独成模块，是为了让子进程别 import torch）

为什么不能写在 ``train.py`` 里
------------------------------
``SubprocVecEnv`` 起子进程的方式是 ``spawn``：子进程会把**主模块重新 import 一遍**。
用 ``python -m stage7_ppo.train`` 启动时，主模块就是 ``train.py`` 本身。
如果 ``train.py`` 顶部写着 ``from stable_baselines3 import PPO``，
那每一个 worker 都要完整加载一次 torch（含 CUDA 的十几个 DLL）。

实测代价：14 个 worker 直接把 Windows 页面文件撑爆 ——

    OSError: [WinError 1455] 页面文件太小，无法完成操作。
    Error loading "...\\torch\\lib\\cufft64_11.dll" or one of its dependencies.

所以分工是：``train.py`` 顶部只留轻量 import（stdlib + 本项目），
把 ``BaseCallback`` 与 ``PPO`` 放进这个模块和 ``main()`` 里面延迟加载。
子进程重新 import ``train.py`` 时，一行 torch 都不会碰。

这跟阶段 6 的观测契约没关系，纯粹是 Windows + spawn 的工程约束；
Linux 用 ``fork`` 就没这个问题，这也是「不要在没有测试过 Windows 的教程里
抄代码」的一个具体例子。
"""
from __future__ import annotations

import csv
import pathlib
import time

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from stage0_env.config import EVAL_EVERY_STEPS, SPLITS
from stage7_ppo.evaluate import EvalSummary, evaluate_seeds

#: CSV 的列名与顺序。报告、画图脚本都按这张表读。
CSV_COLUMNS = [
    "timesteps", "wall_s", "fps",
    "ep_rew_mean", "ep_len_mean",
    "entropy_loss", "approx_kl", "explained_variance",
    "value_loss", "policy_loss",
    "val_success", "val_collision", "val_timeout", "val_stuck", "val_mean_t",
]


class HealthLog(BaseCallback):
    """每 ``EVAL_EVERY_STEPS`` 步：抄训练指标 + 在 val 地图上跑几局 + 追加一行 CSV。"""

    def __init__(
        self,
        csv_path: pathlib.Path,
        *,
        n_val: int = 5,
        difficulty: str = "easy",
        every: int | None = None,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.csv_path = csv_path
        self.n_val = n_val
        self.difficulty = difficulty
        #: 多少步体检一次。默认跟训练脚本用同一个周期；验收里会传更小的值，
        #: 否则 512 步的训练根本走不到第一次体检。
        self.every = int(every if every is not None else EVAL_EVERY_STEPS)
        if self.every <= 0:
            raise ValueError(f"every 必须为正，收到 {every!r}")
        self.rows: list[dict] = []
        self._next = self.every
        self._t0 = time.perf_counter()
        #: 上一轮**非 nan** 的日志值。``logger.name_to_value`` 在 ``_on_step`` 时
        #: 还停在上一轮 dump 的结果、甚至是空的（``collect_rollouts`` 里不 dump），
        #: 所以直接读会得到一串 nan。这里缓存最后一次读到的真值兜底。
        self._cached: dict[str, float] = {}

    def _on_training_start(self) -> None:
        self._t0 = time.perf_counter()
        if not self.csv_path.exists():
            with self.csv_path.open("w", newline="", encoding="utf-8") as fh:
                csv.DictWriter(fh, fieldnames=CSV_COLUMNS).writeheader()

    def _metric(self, key: str) -> float:
        """读日志器里的指标；读到 nan/缺失就退回上一次的真值。"""
        value = self.model.logger.name_to_value.get(key)
        if value is None or not np.isfinite(float(value)):
            return self._cached.get(key, float("nan"))
        self._cached[key] = float(value)
        return float(value)

    def _buffer_metric(self, key: str) -> float:
        """从 ``ep_info_buffer`` 直接算回合回报/长度（不受 dump 时序影响）。"""
        buffer = getattr(self.model, "ep_info_buffer", None)
        if not buffer:
            return float("nan")
        values = [ep[key] for ep in buffer]
        return float(np.mean(values)) if values else float("nan")

    def _on_step(self) -> bool:
        if self.num_timesteps < self._next:
            return True
        self._next += self.every
        loops, _ = SPLITS["val"]
        seeds = [loops + 7 * i for i in range(self.n_val)]
        summary: EvalSummary = evaluate_seeds(self.model, seeds, difficulty=self.difficulty)
        row = {
            "timesteps": int(self.num_timesteps),
            "wall_s": round(time.perf_counter() - self._t0, 2),
            "fps": round(self.num_timesteps / max(time.perf_counter() - self._t0, 1e-9), 1),
            "ep_rew_mean": round(self._buffer_metric("r"), 3),
            "ep_len_mean": round(self._buffer_metric("l"), 1),
            "entropy_loss": round(self._metric("train/entropy_loss"), 4),
            "approx_kl": round(self._metric("train/approx_kl"), 5),
            "explained_variance": round(self._metric("train/explained_variance"), 4),
            "value_loss": round(self._metric("train/value_loss"), 4),
            "policy_loss": round(self._metric("train/policy_loss"), 4),
            "val_success": round(summary.success_rate, 3),
            "val_collision": round(summary.rate("collision"), 3),
            "val_timeout": round(summary.rate("timeout"), 3),
            "val_stuck": round(summary.rate("stuck"), 3),
            "val_mean_t": round(summary.mean_time, 2),
        }
        self.rows.append(row)
        with self.csv_path.open("a", newline="", encoding="utf-8") as fh:
            csv.DictWriter(fh, fieldnames=CSV_COLUMNS).writerow(row)
        if self.verbose:
            print(
                f"[{row['timesteps']:>8,}] 成功率 {100 * row['val_success']:.0f}% "
                f"熵 {row['entropy_loss']:.3f} KL {row['approx_kl']:.4f} "
                f"EV {row['explained_variance']:+.2f} fps {row['fps']:.0f}",
                flush=True,
            )
        return True


__all__ = ["CSV_COLUMNS", "HealthLog"]
