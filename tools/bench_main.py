"""跑主表：多策略 × 多难度，结果写 runs/bench_main.json。

这就是 REPORT.md §3 那张表的生成脚本。与 ``python -m emr report`` 的区别：
那个是「三分钟演示」（3 张图、三种经典策略），这个是「正式表格」（4 档 × 20 张 × 7 策略）。

用法：
    python tools/bench_main.py --n 20
    python tools/bench_main.py --n 20 --suites easy50 hard50
    python tools/bench_main.py --n 20 --ppo models/ppo_best.zip --out runs/bench_main.json

耗时：n=20、7 策略、4 档约 9 分钟（单进程，不含 PPO 模型加载）。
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
    ap.add_argument("--ppo", default="models/ppo_best.zip")
    ap.add_argument("--out", default="runs/bench_main.json")
    ap.add_argument("--max-steps", type=int, default=1200)
    args = ap.parse_args()

    t0 = time.perf_counter()
    model = None
    if args.ppo:
        from stable_baselines3 import PPO

        model = PPO.load(args.ppo, device="cpu")
        print(f"[OK] 载入 PPO：{args.ppo}", flush=True)

    factories = build_factories(model, seed=0)
    print(f"[OK] 策略：{', '.join(factories)}", flush=True)

    rows = []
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
