"""临时诊断 2：卡住位置的可通行性 + linear 的换端点。"""
from __future__ import annotations

import numpy as np

from stage1_maps.mapgen import make_map
from stage8_dynamic.pedestrian import spawn_pedestrians, step_all
from stage0_env.config import CONTROL_DT, PED_RADIUS


def stuck_probe() -> None:
    s = make_map(2329, "dynamic")
    lin = spawn_pedestrians(s.grid, np.random.default_rng(3), 2, avoid_xy=np.asarray(s.start),
                            speed_range=(0.5, 0.5), policy="linear")
    rng = np.random.default_rng(3)
    for k in range(230):
        lin = step_all(lin, s.grid, np.asarray(s.start, dtype=float), dt=CONTROL_DT, rng=rng)
    p = lin[0]
    print("卡住点", np.round(p.pos, 3), "净空", round(float(s.grid.clearance(*p.pos)), 3),
          "半径+0.02 =", PED_RADIUS + 0.02, "heading", round(np.degrees(p.heading), 1))
    for deg in range(0, 360, 30):
        d = np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))])
        q = p.pos + 0.05 * d
        print(f"  {deg:3d}° 0.05m 净空 {s.grid.clearance(*q):.3f} free={s.grid.is_free_xy(*q)}")


def linear_flip_probe() -> None:
    s = make_map(2329, "dynamic")
    lin = spawn_pedestrians(s.grid, np.random.default_rng(3), 2, avoid_xy=np.asarray(s.start),
                            speed_range=(0.5, 0.5), policy="linear")
    rng = np.random.default_rng(3)
    prev_goal = [p.goal.copy() for p in lin]
    flips = 0
    for k in range(400):
        lin = step_all(lin, s.grid, np.asarray(s.start, dtype=float), dt=CONTROL_DT, rng=rng)
        for i, p in enumerate(lin):
            if not np.allclose(p.goal, prev_goal[i]):
                flips += 1
                print(f"  k={k} 行人{i} 换目标 {np.round(prev_goal[i], 2)} -> {np.round(p.goal, 2)}")
                prev_goal[i] = p.goal.copy()
    print("flips =", flips)


if __name__ == "__main__":
    stuck_probe()
    linear_flip_probe()
