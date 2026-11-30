"""
阶段 7 · 统一评测：策略 → 一张结果表

``evaluate`` 只认两件事：一个「观测 → 动作」的可调用对象、一批测试地图种子。
它不关心策略是 PPO、DWA 还是随机动动作 —— 阶段 10 的主表就是靠这个
函数把 5 个策略放在同一把尺子上量。

成功口径（冻结在契约里）
------------------------
``success`` 只算 ``outcome == "reached"``；撞了、超时、卡死、出界都不算。
``spl``（路径效率）只在成功回合上算：A* 最优长度 / 实际走过路程，
所以它 ≤ 1，且**不能**把失败回合按 0 算进平均 —— 那是把两件事混在一起。
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Protocol

import numpy as np

from stage0_env.config import BENCHMARK, FAILURE_MODES
from stage4_astar.astar import path_length, plan, smooth_path
from stage6_env.emr_env import EMREnv

Policy = Callable[[np.ndarray], np.ndarray]


class Predictable(Protocol):
    def predict(self, obs, deterministic: bool = True): ...


@dataclass
class EvalRow:
    map_seed: int
    difficulty: str
    outcome: str
    success: bool
    t: float
    steps: int
    travelled: float
    optimal: float
    min_clearance: float

    @property
    def spl(self) -> float:
        if not self.success or self.optimal <= 0.0:
            return 0.0
        return self.optimal / self.travelled


@dataclass
class EvalSummary:
    rows: list[EvalRow] = field(default_factory=list)
    wall_s: float = 0.0

    @property
    def n(self) -> int:
        return len(self.rows)

    @property
    def success_rate(self) -> float:
        return sum(r.success for r in self.rows) / max(1, self.n)

    def rate(self, outcome: str) -> float:
        return sum(r.outcome == outcome for r in self.rows) / max(1, self.n)

    @property
    def spl(self) -> float:
        ok = [r.spl for r in self.rows if r.success]
        return float(np.mean(ok)) if ok else 0.0

    @property
    def mean_time(self) -> float:
        ok = [r.t for r in self.rows if r.success]
        return float(np.mean(ok)) if ok else float("nan")

    def by_difficulty(self) -> dict[str, "EvalSummary"]:
        out: dict[str, EvalSummary] = {}
        for r in self.rows:
            out.setdefault(r.difficulty, EvalSummary()).rows.append(r)
        return out

    def describe(self) -> str:
        parts = [f"{self.n} 张图", f"成功率 {100*self.success_rate:.1f}%"]
        for mode in FAILURE_MODES:
            if self.rate(mode) > 0:
                parts.append(f"{mode} {100*self.rate(mode):.1f}%")
        if self.spl > 0:
            parts.append(f"SPL {self.spl:.3f}")
        if not math.isnan(self.mean_time):
            parts.append(f"平均 {self.mean_time:.1f} s")
        parts.append(f"墙钟 {self.wall_s:.1f} s")
        return "，".join(parts)

    def as_dict(self) -> dict:
        return {
            "n": self.n,
            "success_rate": round(self.success_rate, 4),
            "spl": round(self.spl, 4),
            "mean_time": round(self.mean_time, 3) if not math.isnan(self.mean_time) else None,
            "failure_rates": {m: round(self.rate(m), 4) for m in FAILURE_MODES},
            "wall_s": round(self.wall_s, 2),
            "per_map": [
                {
                    "map_seed": r.map_seed,
                    "difficulty": r.difficulty,
                    "outcome": r.outcome,
                    "t": round(r.t, 2),
                    "steps": r.steps,
                    "travelled": round(r.travelled, 3),
                    "optimal": round(r.optimal, 3),
                    "spl": round(r.spl, 3),
                    "min_clearance": round(r.min_clearance, 3),
                }
                for r in self.rows
            ],
        }


def act(policy: Policy | Predictable, obs: np.ndarray, *, deterministic: bool = True) -> np.ndarray:
    if hasattr(policy, "predict"):
        action, _ = policy.predict(obs, deterministic=deterministic)  # type: ignore[union-attr]
        return np.asarray(action, dtype=np.float64).reshape(2)
    return np.asarray(policy(obs), dtype=np.float64).reshape(2)


def optimal_length(env: EMREnv) -> float:
    """A*（拉直后）长度。只算一次，用来算 SPL。"""
    res = plan(env.grid, env.state[:2], env.goal)
    if not res.success:
        return 0.0
    return float(path_length(smooth_path(res.path, env.grid)))


def run_episode(
    env: EMREnv,
    policy: Policy | Predictable,
    *,
    map_seed: int,
    difficulty: str | None = None,
    deterministic: bool = True,
    max_steps: int = 1200,
) -> EvalRow:
    obs, _ = env.reset(seed=map_seed, options={"map_seed": map_seed})
    spec = env._spec
    assert spec is not None
    diff = spec.difficulty
    opt = optimal_length(env)
    info: dict = {}
    for _ in range(max_steps):
        action = act(policy, obs, deterministic=deterministic)
        obs, _, term, trunc, info = env.step(action)
        if term or trunc:
            break
    return EvalRow(
        map_seed=int(map_seed),
        difficulty=str(diff),
        outcome=str(info.get("outcome", "error")),
        success=bool(info.get("success", False)),
        t=float(info.get("t", 0.0)),
        steps=int(env.tracker.steps),
        travelled=float(info.get("travelled", 0.0)),
        optimal=float(opt),
        min_clearance=float(info.get("min_clearance", 0.0)),
    )


def seeds_for(suite: str, n: int | None = None) -> list[int]:
    """``BENCHMARK`` 里的 suite → 测试地图种子列表。"""
    if suite not in BENCHMARK:
        raise ValueError(f"未知 suite {suite!r}，可选 {list(BENCHMARK)}")
    spec = BENCHMARK[suite]
    start, count = int(spec["start"]), int(spec["count"])
    k = count if n is None else min(n, count)
    return [int(start + i) for i in range(k)]


def difficulty_of(suite: str) -> str:
    return str(BENCHMARK[suite]["difficulty"])


def evaluate_seeds(
    policy: Policy | Predictable,
    seeds: list[int] | tuple[int, ...],
    *,
    difficulty: str,
    deterministic: bool = True,
    noise: bool = True,
    verbose: bool = False,
) -> EvalSummary:
    """在一批指定种子上跑策略（训练中的周期评估用这个）。"""
    seeds = [int(s) for s in seeds]
    if not seeds:
        return EvalSummary()
    env = EMREnv(difficulty=difficulty, map_seed=seeds[0], noise=noise)
    out = EvalSummary()
    t0 = time.perf_counter()
    for k, seed in enumerate(seeds):
        out.rows.append(
            run_episode(env, policy, map_seed=seed, difficulty=difficulty,
                        deterministic=deterministic)
        )
        if verbose and (k + 1) % 10 == 0:
            print(f"  {k + 1}/{len(seeds)}：成功率 {100*out.success_rate:.0f}%")
    env.close()
    out.wall_s = time.perf_counter() - t0
    return out


def evaluate(
    policy: Policy | Predictable,
    *,
    suite: str = "easy50",
    difficulty: str | None = None,
    n: int | None = None,
    deterministic: bool = True,
    noise: bool = True,
    verbose: bool = False,
) -> EvalSummary:
    diff = difficulty or difficulty_of(suite)
    return evaluate_seeds(
        policy, seeds_for(suite, n), difficulty=diff, deterministic=deterministic,
        noise=noise, verbose=verbose,
    )


__all__ = [
    "EvalRow",
    "EvalSummary",
    "Policy",
    "Predictable",
    "act",
    "difficulty_of",
    "evaluate",
    "evaluate_seeds",
    "optimal_length",
    "run_episode",
    "seeds_for",
]
