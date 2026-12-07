"""跑主表：多策略 × 多难度，结果写 runs/bench_main.json。

这就是 REPORT.md §3 那张表的生成脚本。与 ``python -m emr report`` 的区别：
那个是「三分钟演示」（3 张图、三种经典策略），这个是「正式表格」（4 档 × 20 张 × 7 策略）。

用法：
    python tools/bench_main.py --n 20
    python tools/bench_main.py --n 20 --suites easy50 hard50
    python tools/bench_main.py --n 20 --ppo models/ppo_best.zip --out runs/bench_main.json

只重跑一两个策略（PPO 换了权重之后最常用）：
    python tools/bench_main.py --n 20 --policies ppo ppo_shield --merge

`--merge` 会把结果并回已有的 `--out`：同 (suite, policy) 的旧行被新行替换，其余策略原样保留。
没有它就只能整表重跑 560 回合（经典策略的结果不会变，没必要重算）。

耗时：n=20、7 策略、4 档约 9 分钟（单进程，不含 PPO 模型加载）；
只跑 ppo + ppo_shield 四档约 3 分钟。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import importlib  # noqa: E402

_bm = importlib.import_module("stage10_eval.benchmark")
build_factories = _bm.build_factories
BenchResult = _bm.BenchResult
run_suite = _bm.run_suite


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument(
        "--suites",
        nargs="+",
        default=["easy50", "medium50", "hard50", "dynamic50"],
    )
    ap.add_argument(
        "--ppo",
        default=None,
        help="PPO 权重路径；默认自动找 models/ppo_best.zip，找不到就只跑非学习策略",
    )
    ap.add_argument("--out", default="runs/bench_main.json")
    ap.add_argument("--max-steps", type=int, default=1200)
    ap.add_argument(
        "--policies",
        nargs="+",
        default=None,
        help="只跑这些策略（默认全部）；名字见 build_factories 的键",
    )
    ap.add_argument(
        "--merge",
        action="store_true",
        help="把新结果并回已有 --out（同 suite+policy 的行被替换），而不是覆盖整表",
    )
    args = ap.parse_args()

    t0 = time.perf_counter()
    model = None
    ppo_path = args.ppo
    if ppo_path is None:
        default = Path("models/ppo_best.zip")
        ppo_path = str(default) if default.exists() else None
        if ppo_path is None:
            print(
                "[..] 没找到 models/ppo_best.zip：本次只跑非学习策略。"
                "要跑 ppo / ppo_shield，先训练出权重再用 --ppo 指定。",
                flush=True,
            )
    if ppo_path:
        from stable_baselines3 import PPO

        model = PPO.load(ppo_path, device="cpu")
        print(f"[OK] 载入 PPO：{ppo_path}", flush=True)

    factories = build_factories(model, seed=0)
    if args.policies:
        unknown = [p for p in args.policies if p not in factories]
        if unknown:
            print(f"[XX] 未知策略：{unknown}，可选：{sorted(factories)}", flush=True)
            return 2
        factories = {k: v for k, v in factories.items() if k in args.policies}
    print(f"[OK] 策略：{', '.join(factories)}", flush=True)

    rows = []
    if args.merge and Path(args.out).exists():
        old = json.loads(Path(args.out).read_text(encoding="utf-8"))
        stale = {(s, p) for s in args.suites for p in factories}
        rows = [
            r
            for r in old.get("cases", [])
            if (r.get("suite"), r.get("policy")) not in stale
        ]
        print(f"[OK] 合并模式：保留 {len(rows)} 行旧结果", flush=True)

    for suite in args.suites:
        for name, factory in factories.items():
            t = time.perf_counter()
            cases = run_suite(
                factory,
                name,
                suite,
                n=args.n,
                max_steps=args.max_steps,
                verbose=False,
            )
            dt = time.perf_counter() - t
            res = BenchResult(cases=cases, wall_s=dt)
            n_ok = sum(1 for c in cases if c.success)
            r = res.rate(name)
            print(
                f"[RUN] {suite:10s} {name:12s} "
                f"{n_ok:3d}/{len(cases):<3d} {r.text()} SPL {res.mean_spl(name):.3f} "
                f"{res.mean_time(name):5.1f} s  墙钟 {dt:6.1f} s",
                flush=True,
            )
            for c in cases:
                rows.append(
                    {
                        "suite": suite,
                        "policy": name,
                        "map_seed": c.map_seed,
                        "difficulty": c.difficulty,
                        "outcome": c.outcome,
                        "t": c.t,
                        "steps": c.steps,
                        "travelled": c.travelled,
                        "optimal": c.optimal,
                        "min_clearance": c.min_clearance,
                    }
                )
            out = Path(args.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(
                json.dumps({"cases": rows}, ensure_ascii=False, indent=1),
                encoding="utf-8",
            )

    print(f"\n总墙钟 {time.perf_counter() - t0:.1f} s，{len(rows)} 个回合", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
