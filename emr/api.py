"""
emr.api · 三个函数覆盖 90% 的用法

``build``
    地图种子 + 难度 → ``MapSpec``（栅格、起终点、风格）。
``navigate``
    规划 + 执行 → ``NavResult``（到达与否、用时、路程、最小净空、轨迹）。
    策略可选 ``dwa`` / ``pursuit`` / ``astar``（astar 只规划不执行，用于参考）。
``evaluate``
    一组策略 × 一组地图 → 成功率表（含 Wilson 区间、SPL）。
``run_command``
    语言指令（阶段 12）→ 一次完整任务。

为什么要返回值对象而不是打印
----------------------------
命令行打印是给眼睛看的，``NavResult`` 是给程序用的。两者分开以后，
``python -m emr navi`` 与「在 notebook 里跑一百次算平均」共用同一条代码路径，
不会出现「命令行能跑、被 import 就报错」。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from stage0_env.config import GOAL_RADIUS, ROBOT_RADIUS
from stage1_maps.grid import GridMap
from stage1_maps.mapgen import MapSpec, make_map
from stage3_control.pursuit import PurePursuit
from stage4_astar.astar import path_length, plan as astar_plan, smooth_path
from stage5_dwa.dwa import DwaController
from stage6_env.emr_env import EMREnv


@dataclass
class NavResult:
    """一次「从起点到目标」的结果。"""

    seed: int
    difficulty: str
    policy: str
    success: bool
    outcome: str
    t: float
    steps: int
    travelled: float
    optimal: float
    min_clearance: float
    final_distance: float
    trace: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    path: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))

    @property
    def spl(self) -> float:
        if not self.success or self.travelled <= 0.0:
            return 0.0
        return float(min(1.0, self.optimal / self.travelled))

    def describe(self) -> str:
        head = "到达" if self.success else f"未到达（{self.outcome}）"
        return (
            f"#{self.seed} {self.difficulty} / {self.policy}：{head}，"
            f"{self.t:.1f} s、{self.steps} 拍、{self.travelled:.1f} m、"
            f"SPL {self.spl:.3f}、最小净空 {self.min_clearance:.2f} m"
        )


def build(seed: int = 2001, difficulty: str = "easy", style: str | None = None) -> MapSpec:
    """按种子生成（或从缓存取）一张地图。"""
    return make_map(int(seed), difficulty, style)


def _straight_optimal(grid: GridMap, start: Sequence[float], goal: Sequence[float]) -> float:
    from stage4_astar.astar import line_of_sight

    if line_of_sight(grid.dist >= ROBOT_RADIUS + 0.05, start, goal):
        return float(np.hypot(goal[0] - start[0], goal[1] - start[1]))
    res = astar_plan(grid, start, goal)
    if not res.success:
        return float("nan")
    return float(path_length(smooth_path(res.path, grid)))


def navigate(
    seed: int = 2001,
    *,
    difficulty: str = "easy",
    style: str | None = None,
    policy: str = "dwa",
    max_t: float = 60.0,
) -> NavResult:
    """从地图起点走到终点。``policy`` 取 ``dwa`` / ``pursuit`` / ``astar``。"""
    if policy not in ("dwa", "pursuit", "astar"):
        raise ValueError(f"policy 只能是 dwa / pursuit / astar，收到 {policy!r}")

    spec = build(seed, difficulty, style)
    grid = spec.grid
    start = np.array([spec.start[0], spec.start[1], spec.start_yaw, 0.0, 0.0])
    goal = (float(spec.goal[0]), float(spec.goal[1]))
    optimal = _straight_optimal(grid, start[:2], goal)

    res = astar_plan(grid, (float(start[0]), float(start[1])), goal)
    if not res.success:
        return NavResult(
            seed, difficulty, policy, False, "no_path", 0.0, 0, 0.0, optimal,
            float(grid.clearance(*start[:2])), float(np.hypot(start[0] - goal[0], start[1] - goal[1])),
        )
    path = np.asarray(smooth_path(res.path, grid), dtype=np.float64)

    if policy == "astar":
        # 只算路径，不执行：用于给别的策略当参考
        plen = float(path_length(path))
        # 路径上的最小净空：逐点查距离场（0.1 m 采样足够，路径已拉直）
        from stage1_maps.render import map_rgb  # noqa: F401  （仅用于保证 stage1 已导入）
        samples = []
        for i in range(len(path) - 1):
            a, b = path[i], path[i + 1]
            k = max(1, int(np.ceil(np.hypot(b[0] - a[0], b[1] - a[1]) / 0.1)))
            for t in np.linspace(0.0, 1.0, k, endpoint=False):
                samples.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
        clr = min((float(grid.clearance(x, y)) for x, y in samples), default=float("nan"))
        return NavResult(
            seed, difficulty, policy, True, "planned", 0.0, len(path), plen,
            optimal, clr, float("nan"), np.zeros((0, 2)), path,
        )

    from stage0_env.kinematics import limit_twist, rk4_step
    from stage0_env.config import CONTROL_DT

    dwa = DwaController() if policy == "dwa" else None
    pp = PurePursuit(v_max=0.35) if policy == "pursuit" else None
    if dwa is not None:
        dwa.reset(start)
    pose = start.copy()
    trace = [(float(pose[0]), float(pose[1]))]
    travelled = 0.0
    min_clear = float(grid.clearance(float(pose[0]), float(pose[1])))
    outcome = "timeout"
    steps = 0
    t = 0.0
    step_dt = CONTROL_DT
    max_steps = int(max_t / step_dt)
    for _ in range(max_steps):
        if dwa is not None:
            d = dwa.step(pose, path, grid, goal)
            v_cmd, w_cmd = d.v, d.w
        else:
            v_cmd, w_cmd = pp.step(pose, path)  # type: ignore[union-attr]
        v, w = limit_twist(float(pose[3]), float(pose[4]), v_cmd, w_cmd, step_dt)
        new_pose = rk4_step(pose, v, w, step_dt)
        travelled += float(np.hypot(new_pose[0] - pose[0], new_pose[1] - pose[1]))
        pose = new_pose
        t += step_dt
        steps += 1
        trace.append((float(pose[0]), float(pose[1])))
        min_clear = min(min_clear, float(grid.clearance(float(pose[0]), float(pose[1]))))
        if grid.clearance(float(pose[0]), float(pose[1])) < ROBOT_RADIUS:
            outcome = "collision"
            break
        if np.hypot(pose[0] - goal[0], pose[1] - goal[1]) <= GOAL_RADIUS:
            outcome = "reached"
            break
    success = outcome == "reached"
    return NavResult(
        seed=seed,
        difficulty=difficulty,
        policy=policy,
        success=success,
        outcome=outcome,
        t=t,
        steps=steps,
        travelled=travelled,
        optimal=optimal,
        min_clearance=min_clear,
        final_distance=float(np.hypot(pose[0] - goal[0], pose[1] - goal[1])),
        trace=np.asarray(trace, dtype=np.float64),
        path=path,
    )


def run_command(text: str, seed: int = 2001, *, difficulty: str = "easy", controller: str = "dwa"):
    """语言指令 → 一次完整任务（阶段 12 的状态机）。"""
    from stage12_language.language import parse_command
    from stage12_language.task import TaskRunner
    from stage12_language.zones import usable_zones, zone_map

    spec = build(seed, difficulty)
    zones = usable_zones(zone_map(spec.grid))
    runner = TaskRunner(spec.grid, spec.start, spec.start_yaw, controller=controller)
    return runner.run(zones, parse_command(text))


def evaluate(
    policy: str = "dwa",
    *,
    seeds: Iterable[int] | None = None,
    n: int = 10,
    difficulty: str = "easy",
) -> list[NavResult]:
    """跑一组种子，返回逐回合结果。"""
    pool = list(range(2000, 2050)) if seeds is None else [int(s) for s in seeds]
    return [navigate(s, difficulty=difficulty, policy=policy) for s in pool[:n]]


def compare_policies(
    policies: Sequence[str] = ("dwa", "pursuit"),
    *,
    n: int = 10,
    difficulty: str = "easy",
) -> dict[str, list[NavResult]]:
    """同一批地图上跑多个策略。"""
    return {p: evaluate(p, n=n, difficulty=difficulty) for p in policies}


def save_map_figure(seed: int = 2001, *, difficulty: str = "easy", out: str | Path | None = None) -> Path:
    """把一张地图画成 PNG（起终点、障碍、难度标注）。"""
    from stage1_maps.render import draw_map
    from stage0_env.plotting import save_figure, setup_matplotlib
    import matplotlib.pyplot as plt

    setup_matplotlib()
    spec = build(seed, difficulty)
    fig, ax = plt.subplots(figsize=(7.2, 7.2))
    draw_map(ax, spec, title=f"地图 #{seed}（{difficulty}）", show_robot=True)
    fig.tight_layout()
    target = Path(out) if out is not None else Path("stage1_maps/outputs") / f"map_{seed}.png"
    save_figure(fig, target)
    return target


__all__ = [
    "NavResult",
    "build",
    "compare_policies",
    "evaluate",
    "navigate",
    "run_command",
    "save_map_figure",
]
