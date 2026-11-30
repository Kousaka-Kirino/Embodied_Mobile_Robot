"""临时诊断：看一眼训练出来的策略到底在做什么。"""
from __future__ import annotations

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from stage0_env.config import SPLITS
from stage6_env.emr_env import EMREnv

model = PPO.load("models/ppo_easy_s5.zip", device="cpu")

for seed in [1000, 1007, 1014, 1021, 1028]:
    env = EMREnv(difficulty="easy", split="val", map_seed=seed)
    obs, info = env.reset(seed=seed)
    vs, ws, ds, dg = [], [], [], info["distance"]
    for _ in range(600):
        a, _ = model.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(a)
        vs.append(info["v"]); ws.append(info["w"]); ds.append(info["distance"])
        if term or trunc:
            break
    vs, ws, ds = np.array(vs), np.array(ws), np.array(ds)
    print(
        f"seed={seed} outcome={info['outcome']:>9s} t={info['t']:5.1f}s "
        f"d0={dg:5.2f} dmin={ds.min():5.2f} dend={ds[-1]:5.2f} "
        f"v_mean={vs.mean():.2f} v_max={vs.max():.2f} |w|_mean={np.abs(ws).mean():.2f} "
        f"frac_v0={np.mean(vs < 0.05):.2f}"
    )
