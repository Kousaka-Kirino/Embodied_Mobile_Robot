"""临时诊断：行人三条规则到底卡在哪。"""
from __future__ import annotations

import math

import numpy as np

from stage1_maps.mapgen import make_map
from stage8_dynamic.pedestrian import (
    PED_AVOID_RANGE, ped_positions, spawn_pedestrians, step_all, step_pedestrian,
)
from stage0_env.config import CONTROL_DT, PED_RADIUS, ROBOT_RADIUS


def social_probe() -> None:
    s = make_map(2327, "dynamic")
    robot = np.asarray(s.start, dtype=float)
    ped = spawn_pedestrians(s.grid, np.random.default_rng(1), 1, avoid_xy=robot,
                            speed_range=(0.6, 0.6), policy="social")[0]
    heading = math.atan2(robot[1] - ped.pos[1], robot[0] - ped.pos[0])
    ped.goal = robot + 2.0 * np.array([math.cos(heading), math.sin(heading)])
    rng = np.random.default_rng(5)
    print("social: 起点", np.round(ped.pos, 2), "目标", np.round(ped.goal, 2), "机器人", np.round(robot, 2))
    for k in range(80):
        d0 = float(np.hypot(*(ped.pos - robot)))
        ped = step_all([ped], s.grid, robot, dt=CONTROL_DT, rng=rng)[0]
        d1 = float(np.hypot(*(ped.pos - robot)))
        if k % 5 == 0 or d1 < 0.8:
            print(f"  k={k:3d} pos={np.round(ped.pos, 2)} d_robot={d1:.2f} "
                  f"head={math.degrees(ped.heading):.0f} 净空={s.grid.clearance(*ped.pos):.2f}")


def speed_probe() -> None:
    s = make_map(2328, "dynamic")
    peds = spawn_pedestrians(s.grid, np.random.default_rng(9), 4, avoid_xy=np.asarray(s.start),
                             speed_range=(0.4, 0.4), policy="social")
    start = ped_positions(peds)
    rng = np.random.default_rng(9)
    path_len = np.zeros(4)
    prev = start.copy()
    for k in range(100):
        peds = step_all(peds, s.grid, np.asarray(s.start, dtype=float), dt=CONTROL_DT, rng=rng)
        cur = ped_positions(peds)
        path_len += np.hypot(*(cur - prev).T)
        prev = cur
    net = np.hypot(*(ped_positions(peds) - start).T)
    print("\nspeed: 理论", 0.4 * 100 * CONTROL_DT, "m; 净位移", np.round(net, 2),
          "路径长", np.round(path_len, 2))


def linear_probe() -> None:
    s = make_map(2329, "dynamic")
    lin = spawn_pedestrians(s.grid, np.random.default_rng(3), 2, avoid_xy=np.asarray(s.start),
                            speed_range=(0.5, 0.5), policy="linear")
    for p in lin:
        print("\nlinear: 起点", np.round(p.pos, 2), "goal", np.round(p.goal, 2),
              "waypoints", [np.round(w, 2).tolist() for w in p.waypoints])
    rng = np.random.default_rng(3)
    for k in range(400):
        lin = step_all(lin, s.grid, np.asarray(s.start, dtype=float), dt=CONTROL_DT, rng=rng)
        if k % 100 == 0:
            print(f"  k={k:3d} pos={[np.round(p.pos, 2).tolist() for p in lin]} "
                  f"dk={[round(float(np.hypot(*(p.goal - p.pos))), 2) for p in lin]}")
    print("最终 goal", [np.round(p.goal, 2).tolist() for p in lin])


if __name__ == "__main__":
    social_probe()
    speed_probe()
    linear_probe()
