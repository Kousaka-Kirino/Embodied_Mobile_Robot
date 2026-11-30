"""
阶段 8 · 压力场景：把「动态」拆成几种能复现的麻烦。

静态地图上「成功率 95%」这句话没有信息量 —— 不知道它是在空房间里拿的，
还是在六个人横穿走廊时拿的。这里定义六种固定场景，**全部用同一套地图种子
和同一套行人参数**，让不同策略的差异可以被归因：

============  =====  ==========  =========  ==========================================
场景           人数    速度(m/s)   行为        它在考什么
============  =====  ==========  =========  ==========================================
empty            0    —           —          下限：纯静态导航
sparse           2    0.3–0.6     social     偶遇：能不能提前绕
crowded          6    0.5–1.0     social     高密度：被围住时还敢不敢走
fast             3    1.0–1.4     social     快速接近：刹车与预测
crossing         3    0.4–0.8     crossing   横穿：最典型的「来不及反应」
queue            4    0.3–0.5     linear     排队逆行：窄通道让行
============  =====  ==========  =========  ==========================================

粒度说明
--------
行人数超过 ``PED_MAX=6`` 会让 20 m × 20 m 的仓库变成「人墙」，成功率必然为 0，
那不是策略的问题 —— 所以 ``PED_MAX`` 就是压测的上限，不为了好看去破它。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from stage8_dynamic.failure import FailureReport, collect

#: 场景名 → (行人数, 速度范围, 行为, 一句话说明)
SCENARIOS: dict[str, tuple[int, tuple[float, float], str, str]] = {
    "empty": (0, (0.0, 0.0), "static", "没有行人（静态基线）"),
    "sparse": (2, (0.3, 0.6), "social", "偶尔遇到两个人"),
    "crowded": (6, (0.5, 1.0), "social", "六个人同时走动"),
    "fast": (3, (1.0, 1.4), "social", "快速接近的行人"),
    "crossing": (3, (0.4, 0.8), "crossing", "横穿路径"),
    "queue": (4, (0.3, 0.5), "linear", "窄通道里排队逆行"),
}

#: 压测用的地图种子（测试分区 2300–2349 的 dynamic 档）。
DEFAULT_SEEDS = list(range(2300, 2310))


@dataclass
class ScenarioResult:
    """一个场景里一个策略的表现。"""

    scenario: str
    policy: str
    report: FailureReport
    wall_s: float = 0.0

    @property
    def n(self) -> int:
        return self.report.n

    @property
    def success_rate(self) -> float:
        return self.report.rate("reached")

    @property
    def collision_rate(self) -> float:
        return self.report.rate("hit_wall") + self.report.rate("hit_pedestrian")

    @property
    def pedestrian_hit_rate(self) -> float:
        return self.report.rate("hit_pedestrian")

    @property
    def mean_time(self) -> float:
        times = [float(t.t[-1]) if len(t) else 0.0 for t in self.report.traces if t.success]
        return float(np.mean(times)) if times else float("nan")

    def row(self) -> tuple[str, str, int, float, float, float, float]:
        return (
            self.scenario, self.policy, self.n, self.success_rate,
            self.collision_rate, self.pedestrian_hit_rate, self.mean_time,
        )


def run_scenario(
    scenario: str,
    make_policy: Callable[[object], object],
    *,
    seeds: list[int] | tuple[int, ...] = tuple(DEFAULT_SEEDS),
    difficulty: str = "dynamic",
) -> ScenarioResult:
    """在一个场景里跑一个策略。

    Args:
        scenario: ``SCENARIOS`` 的键。
        make_policy: 接收环境、返回策略的函数（每次调用都要新实例，避免状态串味）。
        seeds: 地图种子。
        difficulty: 地图难度（默认 ``dynamic``，即 medium 几何 + 行人）。
    """
    import time

    if scenario not in SCENARIOS:
        raise ValueError(f"未知场景 {scenario!r}，可选 {list(SCENARIOS)}")
    n_ped, speed, policy, _desc = SCENARIOS[scenario]

    from stage6_env.emr_env import EMREnv

    env = EMREnv(difficulty=difficulty)
    agent = make_policy(env)
    t0 = time.perf_counter()
    traces = []
    for seed in seeds:
        options = {"n_ped": n_ped, "ped_speed": speed, "ped_policy": policy}
        traces.append(
            _run_one(env, agent, int(seed), options)
        )
    wall = time.perf_counter() - t0
    env.close()
    name = type(agent).__name__
    return ScenarioResult(scenario=scenario, policy=name, report=FailureReport(traces), wall_s=wall)


def _run_one(env, agent, seed: int, options: dict):
    from stage8_dynamic.failure import run_trace

    if hasattr(agent, "reset"):
        agent.reset()
    trace = run_trace(env, agent, map_seed=seed, options=options)
    return trace


def benchmark(
    make_policies: dict[str, Callable[[object], object]],
    *,
    scenarios: list[str] | None = None,
    seeds: list[int] | tuple[int, ...] = tuple(DEFAULT_SEEDS),
) -> list[ScenarioResult]:
    """跑完整张表：策略 × 场景。"""
    names = scenarios or list(SCENARIOS)
    out: list[ScenarioResult] = []
    for scen in names:
        for label, factory in make_policies.items():
            res = run_scenario(scen, factory, seeds=seeds)
            res.policy = label
            out.append(res)
    return out


def table(results: list[ScenarioResult], *, width: int = 12) -> str:
    """把结果拼成文本表（报告与 README 共用同一份数字）。"""
    head = f"{'场景':<10}{'策略':<{width}}{'n':>4}{'成功率':>8}{'碰撞率':>8}{'撞行人':>8}{'平均用时':>10}"
    lines = [head, "-" * len(head)]
    for r in results:
        lines.append(
            f"{r.scenario:<10}{r.policy:<{width}}{r.n:>4}{100 * r.success_rate:>7.0f}%"
            f"{100 * r.collision_rate:>7.0f}%{100 * r.pedestrian_hit_rate:>7.0f}%"
            f"{r.mean_time:>9.1f}s"
        )
    return "\n".join(lines)


@dataclass
class SweepResult:
    """密度 × 速度的二维扫描。"""

    n_peds: list[int]
    speeds: list[tuple[float, float]]
    success: np.ndarray
    collision: np.ndarray
    traces: dict[tuple[int, int], FailureReport] = field(default_factory=dict)

    @property
    def mean_min_ped(self) -> np.ndarray:
        """每格「最近行人距离」的平均值（米）。成功率全 100% 时靠它看差别。"""
        out = np.full(self.success.shape, np.nan)
        for (i, j), rep in self.traces.items():
            ds = [t.min_ped_dist for t in rep.traces if np.isfinite(t.min_ped_dist)]
            if ds:
                out[i, j] = float(np.mean(ds))
        return out

    def describe(self) -> str:
        lines = ["成功率（行 = 人数，列 = 速度）"]
        header = " " * 8 + "".join(f"{lo:.1f}-{hi:.1f}".rjust(14) for lo, hi in self.speeds)
        lines.append(header)
        for i, n in enumerate(self.n_peds):
            row = f"{n:>6d}  " + "".join(f"{100 * v:>13.0f}%" for v in self.success[i])
            lines.append(row)
        return "\n".join(lines)


def density_sweep(
    make_policy: Callable[[object], object],
    *,
    seeds: list[int] | tuple[int, ...] = tuple(DEFAULT_SEEDS),
    n_peds: list[int] | None = None,
    speeds: list[tuple[float, float]] | None = None,
) -> SweepResult:
    """扫描「行人数 × 行人速度」对成功率的影响（阶段 10 的热力图数据源）。"""
    from stage6_env.emr_env import EMREnv

    n_list = list(n_peds if n_peds is not None else [0, 2, 4, 6])
    s_list = list(speeds if speeds is not None else [(0.3, 0.6), (0.6, 1.0), (1.0, 1.4)])
    succ = np.zeros((len(n_list), len(s_list)))
    coll = np.zeros((len(n_list), len(s_list)))
    traces: dict[tuple[int, int], FailureReport] = {}

    env = EMREnv(difficulty="dynamic")
    for i, n in enumerate(n_list):
        for j, speed in enumerate(s_list):
            agent = make_policy(env)
            options = {"n_ped": int(n), "ped_speed": tuple(speed), "ped_policy": "social"}
            reps = [_run_one(env, agent, int(s), options) for s in seeds]
            rep = FailureReport(reps)
            succ[i, j] = rep.rate("reached")
            coll[i, j] = rep.rate("hit_wall") + rep.rate("hit_pedestrian")
            traces[(i, j)] = rep
    env.close()
    return SweepResult(n_peds=n_list, speeds=s_list, success=succ, collision=coll, traces=traces)


__all__ = [
    "DEFAULT_SEEDS",
    "SCENARIOS",
    "ScenarioResult",
    "SweepResult",
    "benchmark",
    "density_sweep",
    "run_scenario",
    "table",
]
