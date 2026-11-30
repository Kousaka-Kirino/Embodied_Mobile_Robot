"""在验证集上扫 PPO 的 checkpoint，挑出「不是最后一步、但最好」的那个。

背景：阶段 7 的 PPO 到 120 万步时验证集成功率 53%，而 50 万步的 checkpoint 是 70%。
如果只看最后一版，就会把一个更差的模型当成「训练成果」。这个脚本把每个 checkpoint
在 **验证集**（种子 1000–1029，共 30 张图）上各跑一遍，按成功率排序。

用法：
    python tools/sweep_checkpoints.py            # 默认扫 models/checkpoints/ppo_easy_v8_*
    python tools/sweep_checkpoints.py --pattern "models/checkpoints/ppo_easy_v6_*"

输出：
    runs/v8_sweep.json —— 每行 {steps, success, spl, t}
    stdout —— 一张对齐的表

注意：**不要用 test 种子（2000–2999）做这件事**，那就是在测试集上调参。
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stage7_ppo.evaluate import evaluate_seeds  # noqa: E402

VAL_SEEDS = list(range(1000, 1030))


def steps_of(path: str | Path, final: str | Path) -> str:
    """从 checkpoint 文件名里取出步数；认不出来就写 unknown，不许瞎猜。

    文件名长这样：ppo_easy_v8_500000_steps.zip → "500000"。
    早先的版本用 `name.split("_")[-2]`，遇到 `ppo_easy_v8.zip`（final 模型）会得到
    "easy" —— 于是 runs/v8_sweep.json 里多出一行 `steps: "easy"`，画图时当成步数。
    """
    if str(path) == str(final):
        return "final"
    parts = Path(path).stem.split("_")
    if "steps" in parts:
        i = parts.index("steps")
        if i > 0 and parts[i - 1].isdigit():
            return parts[i - 1]
    return "unknown"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="在验证集上扫 PPO checkpoint，按成功率排序")
    ap.add_argument("--pattern", default="models/checkpoints/ppo_easy_v8_*_steps.zip")
    ap.add_argument("--final", default="models/ppo_easy_v8.zip")
    ap.add_argument("--out", default="runs/v8_sweep.json")
    ap.add_argument("--n", type=int, default=30, help="验证集用多少张图")
    args = ap.parse_args(argv)

    from stable_baselines3 import PPO

    paths = sorted(glob.glob(str(ROOT / args.pattern)))
    final = ROOT / args.final
    if final.exists():
        paths.append(str(final))
    if not paths:
        print(f"[XX] 没找到 checkpoint：{args.pattern}")
        return 2

    seeds = VAL_SEEDS[: args.n]
    rows = []
    for path in paths:
        model = PPO.load(path, device="cpu")
        steps = steps_of(path, final)
        t0 = time.perf_counter()
        summary = evaluate_seeds(
            lambda o, m=model: m.predict(o, deterministic=True)[0],
            seeds,
            difficulty="easy",
        )
        dt = time.perf_counter() - t0
        rows.append(
            {
                "steps": steps,
                "success": summary.success_rate,
                "spl": summary.spl,
                "t": summary.mean_time,
                "path": str(Path(path).relative_to(ROOT)),
            }
        )
        print(
            f"{str(steps):>8s}  {summary.success_rate:5.1%}  "
            f"SPL {summary.spl:.3f}  {summary.mean_time:5.1f}s  扫图 {dt:5.1f}s",
            flush=True,
        )

    best = max(rows, key=lambda r: (r["success"], -r["t"]))
    print(f"\n最好：{best['steps']}（{best['success']:.1%}）→ {best['path']}")
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] 写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
