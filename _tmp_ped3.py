"""临时诊断 3：linear 行人的逐步轨迹。"""
from __future__ import annotations

import numpy as np

from stage1_maps.mapgen import make_map
from stage8_dynamic.pedestrian import spawn_pedestrians, step_all
from stage0_env.config import CONTROL_DT


def main() -> None:
    s = make_map(2329, "dynamic")
    lin = spawn_pedestrians(s.grid, np.random.default_rng(3), 2, avoid_xy=np.asarray(s.start),
                            speed_range=(0.5, 0.5), policy="linear")
    p = lin[0]
    print("start", np.round(p.pos, 2), "goal", np.round(p.goal, 2))
    rng = np.random.default_rng(3)
    for k in range(400):
        lin = step_all(lin, s.grid, np.asarray(s.start, dtype=float), dt=CONTROL_DT, rng=rng)
        q = lin[0]
        d_goal = float(np.hypot(*(q.goal - q.pos)))
        if k % 20 == 0 or k > 280:
            print(f"k={k:3d} pos={np.round(q.pos,2)} d_goal={d_goal:.2f} "
                  f"head={np.degrees(q.heading):6.1f} goal={np.round(q.goal,2)}")


if __name__ == "__main__":
    main()
