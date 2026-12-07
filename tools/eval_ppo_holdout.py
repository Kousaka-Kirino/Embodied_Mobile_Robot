"""在**固定留出集**上评测一份 PPO 权重，并把逐图结果写进 JSON。

为什么单独一个脚本：`tools/sweep_checkpoints.py` 是「在验证集上挑 checkpoint」，
它绝不能碰 test 种子；而「报给外界的数字」必须来自 test、且只跑一次。
这两件事用的是同一套 `evaluate_seeds`，但用途和种子必须分开，所以分成两个脚本、
两个输出文件（`runs/v9_sweep.json` 只能看 val，`stage7_ppo/outputs/stage7_v9_eval.json` 才写 test）。

用法：
    python tools/eval_ppo_holdout.py --model models/ppo_best.zip --name v9_best
    python tools/eval_ppo_holdout.py --model models/ppo_easy_v9.zip --name v9_final --suite easy50 --n 20

输出：
    stage7_ppo/outputs/stage7_v9_eval.json —— {name: {suite: {n, success_rate, spl, ...}}}
                                            会与已有条目合并，不覆盖别的 checkpooint
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stage0_env.config import BENCHMARK  # noqa: E402
from stage7_ppo.evaluate import evaluate_seeds, seeds_for  # noqa: E402

OUT_DEFAULT = ROOT / "stage7_ppo" / "outputs" / "stage7_v9_eval.json"


def summarize(summary, wall_s: float) -> dict:
    """把 EvalSummary 摊平成可入库的 dict（与阶段 7 既有 JSON 同形）。"""
    return {
        "n": summary.n,
        "success_rate": round(summary.success_rate, 4),
        "spl": round(summary.spl, 4),
        "mean_time": round(summary.mean_time, 3),
        "failure_rates": {
            k: round(summary.rate(k), 4)
            for k in ("collision", "timeout", "stuck", "out_of_bounds", "error")
        },
        "wall_s": round(wall_s, 2),
        "per_map": [
            {
                "map_seed": r.map_seed,
                "difficulty": r.difficulty,
                "outcome": r.outcome,
                "t": round(r.t, 3),
                "steps": r.steps,
                "travelled": round(r.travelled, 3),
                "optimal": round(r.optimal, 3),
                "spl": round(r.spl, 4) if r.spl is not None else None,
                "min_clearance": round(r.min_clearance, 3),
            }
            for r in summary.rows
        ],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="在留出集上评测 PPO 权重并写 JSON")
    ap.add_argument("--model", required=True, help="PPO .zip 路径")
    ap.add_argument("--name", required=True, help="写进 JSON 的名字，例如 v9_best")
    ap.add_argument("--suite", default="easy50", help="BENCHMARK 里的 suite 名")
    ap.add_argument("--n", type=int, default=20, help="跑前 n 张（默认 20）")
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    args = ap.parse_args(argv)

    if args.suite not in BENCHMARK:
        print(f"[XX] 未知 suite：{args.suite}，可选 {sorted(BENCHMARK)}")
        return 2
    difficulty = BENCHMARK[args.suite]["difficulty"]
    seeds = seeds_for(args.suite, args.n)

    from stable_baselines3 import PPO

    model = PPO.load(args.model, device="cpu")
    policy = lambda obs: model.predict(obs, deterministic=True)[0]  # noqa: E731

    t0 = time.perf_counter()
    summary = evaluate_seeds(policy, seeds, difficulty=difficulty)
    wall_s = time.perf_counter() - t0

    out_path = Path(args.out).resolve()
    blob = {}
    if out_path.exists():
        blob = json.loads(out_path.read_text(encoding="utf-8"))
    blob.setdefault(args.name, {})[args.suite] = summarize(summary, wall_s)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(blob, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"{args.name} on {args.suite}（{difficulty}，n={summary.n}）："
          f"成功 {summary.success_rate:.1%}、SPL {summary.spl:.3f}、用时 {summary.mean_time:.1f} s")
    for k, v in blob[args.name][args.suite]["failure_rates"].items():
        if v:
            print(f"  {k}: {v:.1%}")
    try:
        shown = out_path.relative_to(ROOT)
    except ValueError:  # --out 指到项目外时，直接打绝对路径
        shown = out_path
    print(f"  → {shown}（墙钟 {wall_s:.1f} s）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
