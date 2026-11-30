"""
主对比表：同一批地图、同一套判据，把六种策略放在一张表里
=========================================================

为什么必须自己做评测器
----------------------
`stage7_ppo.evaluate` 是训练用的快速体检（每次只跑 6 张 val 图，图省事）。
主表不能那样：它必须
- 用 **test 种子**（2000–2499），而不是 val；
- 每个策略在**同一张地图**上跑（配对，才能做 McNemar 与配对 bootstrap）；
- 每回合都新建策略实例（DWA 的卡死检测器、纯跟踪的路径缓存必须清零，
  否则上一张图的状态会渗到下一张）；
- 记录 SPL、最小净空、失败类别，而不只是「成功/失败」。

策略清单（``build_factories``）
-------------------------------
=============  ==========================================================
名字            说明
=============  ==========================================================
random         均匀随机动作，下界
pure_pursuit   A* + 纯跟踪（阶段 3），不看局部动态
dwa            A* + DWA（阶段 5），静态地图
social_dwa     同上 + 行人软约束（阶段 8）
ppo            阶段 7 的策略（只看 123 维观测）
ppo_shield     PPO + 安全层（阶段 3 的 ``SafetyShield``，兜底刹停）
astar_pp       A* + 恒定慢速纯跟踪（有全局地图、无局部避障；不是真上界）
=============  ==========================================================

跑法::

    python -m stage10_eval.benchmark --n 20 --out runs/bench_quick.json
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from stage0_env.config import (
    BENCHMARK,
    CONTROL_DT,
    GOAL_RADIUS,
    SPLITS,
    V_MAX,
    W_MAX,
)
from stage10_eval.stats import Rate, mcnemar, paired_diff_text, wilson_interval

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "runs"

MAX_STEPS = 1200


# ==== 1. 一回合的结果 ======================================================


@dataclass(frozen=True)
class Case:
    """一条「某策略在某张图上」的记录。"""

    policy: str
    suite: str
    map_seed: int
    difficulty: str
    outcome: str
    t: float
    steps: int
    travelled: float
    optimal: float
    min_clearance: float

    @property
    def success(self) -> bool:
        return self.outcome == "reached"

    @property
    def spl(self) -> float:
        """成功且最优长度已知时给 SPL，否则 nan。

        按定义 SPL = 最优长度 / 实际路程，所以理论上不会超过 1。但这里的「最优长度」
        是**栅格上的** A* 拉直长度：A* 的路径要离墙 0.27 m（膨胀掩码），而策略可以
        贴着 0.22 m 的车体半径走，于是实测会出现 1.01 这种「比最优还短」的数字。
        这不是策略超常发挥，是参考长度与策略的可行域不同，所以这里裁到 1.0，
        并在报告里写明口径。
        """
        if not self.success or self.optimal <= 0:
            return float("nan")
        return min(1.0, self.optimal / max(self.travelled, 1e-6))


@dataclass
class BenchResult:
    cases: list[Case] = field(default_factory=list)
    wall_s: float = 0.0

    def subset(self, policy: str, suite: str | None = None) -> list[Case]:
        return [
            c for c in self.cases if c.policy == policy and (suite is None or c.suite == suite)
        ]

    def rate(self, policy: str, suite: str | None = None) -> Rate:
        rows = self.subset(policy, suite)
        return Rate(sum(1 for c in rows if c.success), len(rows))

    def mean_time(self, policy: str, suite: str | None = None) -> float:
        times = [c.t for c in self.subset(policy, suite) if c.success]
        return float(np.mean(times)) if times else float("nan")

    def mean_spl(self, policy: str, suite: str | None = None) -> float:
        vals = [c.spl for c in self.subset(policy, suite) if np.isfinite(c.spl)]
        return float(np.mean(vals)) if vals else float("nan")

    def to_dict(self) -> dict:
        return {
            "wall_s": round(self.wall_s, 1),
            "cases": [asdict(c) for c in self.cases],
        }

    @classmethod
    def from_dict(cls, blob: dict) -> "BenchResult":
        return cls(
            cases=[Case(**row) for row in blob["cases"]],
            wall_s=float(blob.get("wall_s", 0.0)),
        )


# ==== 2. 策略清单 ==========================================================


def build_factories(
    ppo_model=None,
    *,
    seed: int = 0,
    bc_policy=None,
) -> dict[str, Callable]:
    """返回 ``name -> factory(env) -> policy``。PPO 需要外部传模型。"""
    from stage8_dynamic.policies import (
        AStarOraclePolicy,
        DwaPolicy,
        PurePursuitPolicy,
        RandomPolicy,
        SocialDwaPolicy,
    )

    factories: dict[str, Callable] = {
        "random": lambda env: RandomPolicy(seed=seed),
        "pure_pursuit": lambda env: PurePursuitPolicy(env),
        "dwa": lambda env: DwaPolicy(env),
        "social_dwa": lambda env: SocialDwaPolicy(env),
        # 注意：它叫 astar_pp 而不是 oracle —— 实测在拐角内切时会擦墙
        # （easy#2002 最小净空 0.21 m < 0.22 m），所以它是「教科书式上界」，
        # 不是真上界。真上界见阶段 9 的 GroundTruthPolicy。
        "astar_pp": lambda env: AStarOraclePolicy(env, speed=0.30),
    }
    if ppo_model is not None:
        from stage10_eval.shield import ShieldedPolicy

        factories["ppo"] = lambda env: ppo_model
        factories["ppo_shield"] = lambda env: ShieldedPolicy(ppo_model, env)
    if bc_policy is not None:
        # BC 是「学得像但学得莽」的策略（撞墙 60%），用它演示安全层到底有没有用：
        # 同一个策略，加不加 shield 的碰撞率差多少。
        from stage10_eval.shield import ShieldedPolicy

        factories["bc"] = lambda env: bc_policy
        factories["bc_shield"] = lambda env: ShieldedPolicy(bc_policy, env)
    return factories


# ==== 3. 跑一个策略 / 一整个套件 ===========================================


def run_case(
    env, policy, obs: np.ndarray, *, policy_name: str, suite: str, max_steps: int = MAX_STEPS
) -> Case:
    """在已经 reset 好的 env 上跑一回合。"""
    from stage7_ppo.evaluate import act

    t = 0.0
    steps = 0
    outcome = "error"
    min_clear = float("inf")
    while steps < max_steps:
        action = act(policy, obs, deterministic=True)
        obs, _r, terminated, truncated, info = env.step(action)
        steps += 1
        t = float(info.get("t", t + CONTROL_DT))
        min_clear = min(min_clear, float(info.get("min_clearance", min_clear)))
        if terminated or truncated:
            outcome = str(info.get("outcome", "error"))
            break
    return Case(
        policy=policy_name,
        suite=suite,
        map_seed=int(env.map_seed),
        difficulty=str(env.difficulty),
        outcome=outcome,
        t=round(t, 3),
        steps=steps,
        travelled=float(env.tracker.travelled),
        optimal=float(env.optimal_length) if hasattr(env, "optimal_length") else 0.0,
        min_clearance=float(min_clear if np.isfinite(min_clear) else 0.0),
    )


def _optimal_length(env) -> float:
    """参考路径长度：起终点能直视时取直线，否则取 A* 拉直后的折线。

    只用 A* 的折线会低估策略（网格路径比「起终点直线」长），于是 SPL 会
    出现 1.02 这种「比最优还短」的数字——那是参考值选错，不是策略超常发挥。
    """
    from stage4_astar.astar import inflation_mask, line_of_sight, path_length, plan, smooth_path

    start = np.asarray(env._spec.start[:2], dtype=float)
    goal = np.asarray(env._spec.goal, dtype=float)
    straight = float(np.linalg.norm(goal - start))
    mask = inflation_mask(env.grid)
    if line_of_sight(mask, start, goal, env.grid.res):
        return straight
    res = plan(env.grid, start, goal)
    return float(path_length(smooth_path(res.path, env.grid))) if res.success else 0.0


def run_suite(
    factory: Callable,
    policy_name: str,
    suite: str,
    *,
    n: int | None = None,
    max_steps: int = MAX_STEPS,
    verbose: bool = False,
) -> list[Case]:
    """在某个 benchmark 套件上跑一个策略。每个回合新建 env 与策略实例。"""
    from stage6_env.emr_env import EMREnv

    spec = BENCHMARK[suite]
    difficulty = str(spec["difficulty"])
    start, count = int(spec["start"]), int(spec["count"])
    seeds = [start + i for i in range(count if n is None else min(n, count))]

    out: list[Case] = []
    t0 = time.perf_counter()
    for k, seed in enumerate(seeds):
        env = EMREnv(difficulty=difficulty, map_seed=seed, noise=True)
        # 必须把 seed 传给 reset：不传的话 gymnasium 会用系统熵做默认种子，
        # 于是「同一张图、同一份权重」每次跑出的激光噪声不同，回合结局会在
        # collision / timeout 之间跳（实测 easy#2000 两次分别 timeout 与 collision）。
        # 这一行是给全表兜底的可复现性，不是可选项。
        obs, _ = env.reset(seed=seed)
        env.optimal_length = _optimal_length(env)
        policy = factory(env)
        case = run_case(
            env, policy, obs, policy_name=policy_name, suite=suite, max_steps=max_steps
        )
        env.close()
        out.append(case)
        if verbose and (k + 1) % 10 == 0:
            ok = sum(1 for c in out if c.success)
            print(f"  {policy_name:12s} {suite:8s} {k + 1:3d}/{len(seeds)}  成功 {ok}", flush=True)
    if verbose:
        ok = sum(1 for c in out if c.success)
        print(
            f"  {policy_name:12s} {suite:8s} 完成：{ok}/{len(seeds)}，"
            f"{time.perf_counter() - t0:.1f} s",
            flush=True,
        )
    return out


def benchmark(
    factories: dict[str, Callable],
    suites: list[str],
    *,
    n: int | None = None,
    max_steps: int = MAX_STEPS,
    verbose: bool = True,
) -> BenchResult:
    res = BenchResult()
    t0 = time.perf_counter()
    for suite in suites:
        for name, factory in factories.items():
            res.cases.extend(
                run_suite(factory, name, suite, n=n, max_steps=max_steps, verbose=verbose)
            )
    res.wall_s = time.perf_counter() - t0
    return res


# ==== 4. 表与对比 ==========================================================


def main_table(res: BenchResult, *, suites: list[str] | None = None) -> str:
    """Markdown 主表：行 = 策略 × 套件，列 = 成功率（Wilson）、SPL、用时。"""
    suites = suites or sorted({c.suite for c in res.cases})
    policies = sorted({c.policy for c in res.cases})
    lines = [
        "| 策略 | 套件 | 成功率（95% 区间） | SPL | 成功回合用时 | 最小净空 P5 |",
        "|---|---|---|---|---|---|",
    ]
    for pol in policies:
        for suite in suites:
            rows = res.subset(pol, suite)
            if not rows:
                continue
            rate = res.rate(pol, suite)
            lo, hi = rate.interval
            clears = np.asarray([c.min_clearance for c in rows], dtype=float)
            p5 = float(np.quantile(clears, 0.05)) if clears.size else float("nan")
            lines.append(
                f"| {pol} | {suite} | {rate.p * 100:.1f}% [{lo * 100:.1f}, {hi * 100:.1f}] "
                f"(n={rate.n}) | {res.mean_spl(pol, suite):.3f} | "
                f"{res.mean_time(pol, suite):.1f} s | {p5:.3f} m |"
            )
    return "\n".join(lines)


def compare(res: BenchResult, a: str, b: str, *, suite: str) -> dict:
    """配对比较：``a`` 与 ``b`` 在同一批地图上的成功差异 + McNemar。"""
    ca = {c.map_seed: c for c in res.subset(a, suite)}
    cb = {c.map_seed: c for c in res.subset(b, suite)}
    seeds = sorted(set(ca) & set(cb))
    va = np.asarray([1.0 if ca[s].success else 0.0 for s in seeds])
    vb = np.asarray([1.0 if cb[s].success else 0.0 for s in seeds])
    only_a = int(np.sum((va == 1) & (vb == 0)))
    only_b = int(np.sum((va == 0) & (vb == 1)))
    _, p = mcnemar(only_a, only_b)
    return {
        "suite": suite,
        "a": a,
        "b": b,
        "n": len(seeds),
        "rate_a": float(va.mean()) if len(seeds) else float("nan"),
        "rate_b": float(vb.mean()) if len(seeds) else float("nan"),
        "only_a": only_a,
        "only_b": only_b,
        "mcnemar_p": float(p),
        "diff_text": paired_diff_text(va, vb),
    }


# ==== 5. CLI ===============================================================


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="阶段 10：主对比表")
    ap.add_argument("--n", type=int, default=20, help="每个套件跑几张图（默认 20）")
    ap.add_argument("--suites", nargs="*", default=["easy50", "medium50", "hard50"])
    ap.add_argument("--ppo", default=None, help="PPO 模型路径（给了才会加 ppo / ppo_shield）")
    ap.add_argument("--out", default="runs/bench.json")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    ppo = None
    if args.ppo:
        from stable_baselines3 import PPO

        ppo = PPO.load(args.ppo, device="cpu")

    factories = build_factories(ppo)
    res = benchmark(factories, args.suites, n=args.n, verbose=not args.quiet)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res.to_dict(), ensure_ascii=False), encoding="utf-8")

    print()
    print(main_table(res, suites=args.suites))
    if ppo is not None:
        print()
        for suite in args.suites:
            for other in ("dwa", "social_dwa"):
                print(f"{suite}：PPO vs {other} → {compare(res, 'ppo', other, suite=suite)}")
    print()
    print(f"结果写入 {out}（{len(res.cases)} 条记录，{res.wall_s:.1f} s）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
