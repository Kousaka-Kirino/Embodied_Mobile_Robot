"""
阶段 7 · 训练 PPO，并把每 2 万步的体检结果记成一张 CSV

为什么训练脚本要自己记 CSV
--------------------------
TensorBoard 好看，但训练结束后要写进报告、要画「成功率随步数」的图、
要做三次不同种子的对比，需要的是一张能直接读的表。日志器里那十几个数字
（entropy / approx_kl / explained_variance / value_loss）是判断「到底是
在学习还是在漂」的唯一线索，必须落盘。体检回调在 :mod:`stage7_ppo.health`。

三个必须看的数（教程里会讲怎么读）
---------------------------------
``entropy_loss``        策略的熵。一开始约 2.8（两个动作维度各一个高斯），
                        掉得太快 = 探索不足，掉不下去 = 学不动
``approx_kl``          每轮策略更新的幅度。健康的量级是 0.005–0.02；
                        长期 > 0.05 说明学习率大了或 n_epochs 多了
``explained_variance`` 价值函数对回报的解释方差，1.0 是完美；低于 0.3
                        时优势估计噪声很大，策略会「随机地」好一点坏一点

为什么 ``stable_baselines3`` 要在函数里 import
---------------------------------------------
``SubprocVecEnv`` 用 spawn 起子进程，子进程会把主模块（本文件）重新 import 一遍。
顶部 import 一次 torch，就等于每个 worker 都加载一遍 CUDA DLL ——
实测 14 个 worker 直接报 ``WinError 1455 页面文件太小``。
所以本文件顶部只留轻量 import，SB3 与回调都在 ``main()`` 里延迟加载，
具体的体检回调放在 ``health.py``（它自己才需要 ``BaseCallback``）。

用法::

    python -m stage7_ppo.train --preset smoke              # 8k 步，冒烟
    python -m stage7_ppo.train --preset quick --difficulty easy
    python -m stage7_ppo.train --preset full --n-envs 16   # 2M 步
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time
from typing import TYPE_CHECKING

from stage0_env.config import (
    GAMMA,
    N_ENVS,
    PPO_BATCH_SIZE,
    PPO_CLIP_RANGE,
    PPO_ENT_COEF,
    PPO_GAE_LAMBDA,
    PPO_LOG_STD_INIT,
    PPO_LR,
    PPO_MAX_GRAD_NORM,
    PPO_N_EPOCHS,
    PPO_N_STEPS,
    PPO_VF_COEF,
    TOTAL_TIMESTEPS_FULL,
    TOTAL_TIMESTEPS_QUICK,
    TRAIN_SEED,
)
from stage7_ppo.vec import make_vec_env

if TYPE_CHECKING:  # pragma: no cover - 只给类型检查器，运行时不会 import torch
    from stable_baselines3 import PPO

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
LOG_DIR = ROOT / "runs"
PRESETS = {
    "smoke": 8_000,
    "quick": TOTAL_TIMESTEPS_QUICK,
    "full": TOTAL_TIMESTEPS_FULL,
}


def build_model(vec, *, seed: int = TRAIN_SEED, device: str = "cpu", lr: float = PPO_LR) -> "PPO":
    """按 config 里的超参建一个 PPO；网络结构是两层 128 的 MLP。"""
    from stable_baselines3 import PPO

    return PPO(
        "MlpPolicy",
        vec,
        learning_rate=lr,
        n_steps=PPO_N_STEPS,
        batch_size=PPO_BATCH_SIZE,
        n_epochs=PPO_N_EPOCHS,
        gamma=GAMMA,  # 必须与环境势函数塑形用同一个 γ，否则 PBRS 的望远镜求和不再成立
        gae_lambda=PPO_GAE_LAMBDA,
        clip_range=PPO_CLIP_RANGE,
        ent_coef=PPO_ENT_COEF,
        vf_coef=PPO_VF_COEF,
        max_grad_norm=PPO_MAX_GRAD_NORM,
        policy_kwargs=dict(
            net_arch=dict(pi=[128, 128], vf=[128, 128]),
            log_std_init=PPO_LOG_STD_INIT,
        ),
        seed=seed,
        device=device,
        verbose=0,
    )


def main() -> int:
    from stable_baselines3.common.vec_env import VecNormalize

    from stage7_ppo.health import HealthLog

    ap = argparse.ArgumentParser(description="阶段 7：训练 PPO")
    ap.add_argument("--preset", choices=sorted(PRESETS), default="quick")
    ap.add_argument("--timesteps", type=int, default=None, help="覆盖 preset 的步数")
    ap.add_argument("--n-envs", type=int, default=N_ENVS)
    ap.add_argument("--seed", type=int, default=TRAIN_SEED)
    ap.add_argument("--difficulty", default="mixed", help="mixed / easy / medium / hard")
    ap.add_argument("--out", default=None, help="模型路径前缀（默认 models/ppo_<preset>）")
    ap.add_argument("--dummy-vec", action="store_true", help="调试用：单进程串行环境")
    ap.add_argument("--n-val", type=int, default=5, help="每次体检跑几张 val 图")
    ap.add_argument("--checkpoint-every", type=int, default=100_000,
                    help="每多少步存一份 checkpoint（默认 10 万步）")
    ap.add_argument("--warm-start", default=None,
                    help="从行为克隆权重温启动（先跑 stage7_ppo.imitation）；"
                         "默认不温启动。温启动后建议配 --lr 1e-4 做微调")
    ap.add_argument("--lr", type=float, default=None, help="覆盖 PPO 学习率（默认取 config）")
    args = ap.parse_args()

    total = args.timesteps or PRESETS[args.preset]
    tag = args.out or f"models/ppo_{args.preset}"
    model_path = ROOT / f"{tag}.zip"
    vec_path = ROOT / f"{tag}_vecnorm.pkl"
    csv_path = LOG_DIR / f"{pathlib.Path(tag).name}.csv"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print(
        f"阶段 7 · PPO 训练：preset={args.preset} 步数={total:,} 环境={args.n_envs} "
        f"种子={args.seed} 难度={args.difficulty}"
    )
    print("=" * 78, flush=True)
    vec = make_vec_env(
        args.n_envs,
        difficulty=args.difficulty,
        seed=args.seed,
        subproc=not args.dummy_vec,
    )
    model = build_model(vec, seed=args.seed, lr=args.lr or PPO_LR)
    if args.warm_start:
        from pathlib import Path as _Path

        from stage7_ppo.imitation import warm_start_ppo

        warm_start_ppo(model, path=_Path(args.warm_start))
        # 温启动后策略已经在「会走」的区域里，学习率要调小，否则一次
        # 大幅更新就会把行为克隆学到的东西冲掉（实测 3e-4 会在 2 万步内打回原形）。
        if args.lr is None:
            lr = 1e-4
            model.learning_rate = lr
            for group in model.policy.optimizer.param_groups:
                group["lr"] = lr
            print(f"  温启动默认学习率 {lr:g}（可用 --lr 覆盖）")
    log = HealthLog(csv_path, n_val=args.n_val, difficulty=args.difficulty, verbose=1)

    # 每 checkpoint_every 步存一份，训练被中途打断（这台机器上很常见）也不至于
    # 全部白跑：从 `models/checkpoints/` 里挑最新的一份 PPO.load 就能接着练。
    from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback

    ckpt_dir = ROOT / "models" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt = CheckpointCallback(
        save_freq=max(1, args.checkpoint_every // max(1, args.n_envs)),
        save_path=str(ckpt_dir),
        name_prefix=pathlib.Path(tag).name,
        save_vecnormalize=True,
    )
    callbacks = CallbackList([log, ckpt])

    t0 = time.perf_counter()
    model.learn(total_timesteps=total, callback=callbacks, progress_bar=False)
    train_s = time.perf_counter() - t0
    model.save(str(model_path.with_suffix("")))
    if isinstance(vec, VecNormalize):
        vec.save(str(vec_path))
    vec.close()

    summary = {
        "preset": args.preset,
        "timesteps": int(total),
        "n_envs": int(args.n_envs),
        "seed": int(args.seed),
        "difficulty": args.difficulty,
        "train_wall_s": round(train_s, 1),
        "train_fps": round(total / train_s, 1),
        "model": str(model_path.relative_to(ROOT)).replace("\\", "/"),
        "vecnorm": str(vec_path.relative_to(ROOT)).replace("\\", "/") if vec_path.exists() else None,
        "csv": str(csv_path.relative_to(ROOT)).replace("\\", "/"),
    }
    (LOG_DIR / f"{pathlib.Path(tag).name}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("-" * 78)
    print(f"训练墙钟 {train_s:.1f} s（{summary['train_fps']:.0f} 步/秒）")
    print(f"模型 {model_path}")
    print(f"日志 {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
