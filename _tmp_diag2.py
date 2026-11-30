"""临时诊断脚本：看训练好的 PPO 在具体地图上到底做了什么。"""
from __future__ import annotations

import numpy as np

from stable_baselines3 import PPO

from stage6_env.emr_env import EMREnv


def main() -> int:
    model = PPO.load("models/ppo_easy_v4", device="cpu")
    env = EMREnv(difficulty="easy", map_seed=2000)
    for seed in (2000, 2002, 2011):
        obs, info = env.reset(seed=0, options={"map_seed": seed})
        print("seed", seed, "start", np.round(info["start"], 2),
              "goal", np.round(info["goal"], 2), "d0", round(info["distance"], 2))
        print(" step     v     w    d_g  clear  outcome")
        for i in range(80):
            a, _ = model.predict(obs, deterministic=True)
            obs, r, te, tr, info = env.step(a)
            if i % 4 == 0 or te or tr:
                print("%5d %5.2f %5.2f %6.2f %6.2f  %s" % (
                    i, info.get("v", float("nan")), info.get("w", float("nan")),
                    info.get("distance", -1.0), info.get("min_clearance", -1.0),
                    info.get("outcome")))
            if te or tr:
                break
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
