"""
emr.cli · 四个子命令

``map``   画一张地图
``navi``  从起点走到终点（dwa / pursuit / astar）
``demo``  语言指令 → 到达（调阶段 12）
``eval``  多策略对比表（成功率 + Wilson 区间 + SPL）

每个子命令都返回进程退出码：0 成功、1 有回合失败、3 环境缺失。
命令行只做参数解析与打印，逻辑全在 ``emr.api``。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from stage0_env.config import LINE_WIDTH


def _print_nav(results) -> None:
    from stage10_eval.stats import Rate

    for r in results:
        print(r.describe())
    ok = sum(1 for r in results if r.success)
    rate = Rate(ok, len(results))
    print("-" * LINE_WIDTH)
    print(f"成功率 {rate.text()}")


def cmd_map(args: argparse.Namespace) -> int:
    from emr.api import save_map_figure

    path = save_map_figure(args.seed, difficulty=args.difficulty, out=args.out)
    print(f"地图已保存：{path}")
    return 0


def cmd_navi(args: argparse.Namespace) -> int:
    from emr.api import evaluate, navigate

    if args.all:
        results = evaluate(args.policy, n=args.n, difficulty=args.difficulty)
        _print_nav(results)
        return 0 if all(r.success for r in results) else 1
    r = navigate(args.seed, difficulty=args.difficulty, policy=args.policy)
    print(r.describe())
    if r.outcome == "planned":
        print(f"路径 {len(r.path)} 点、{r.travelled:.2f} m")
    return 0 if r.success else 1


def cmd_demo(args: argparse.Namespace) -> int:
    from stage12_language.demo import main as demo_main

    return int(demo_main(["--map-seed", str(args.seed), "--difficulty", args.difficulty]))


def cmd_eval(args: argparse.Namespace) -> int:
    from emr.api import compare_policies
    from stage10_eval.stats import Rate

    table = compare_policies(tuple(args.policies), n=args.n, difficulty=args.difficulty)
    print("=" * LINE_WIDTH)
    print(f"策略对比（{args.n} 张 {args.difficulty} 图）")
    print("=" * LINE_WIDTH)
    print(f"{'策略':<12}{'成功率':<26}{'SPL':>8}{'平均用时':>10}{'最小净空':>10}")
    out = {}
    for policy, results in table.items():
        ok = sum(1 for r in results if r.success)
        rate = Rate(ok, len(results))
        spl = float(sum(r.spl for r in results if r.success)) / max(1, ok)
        mt = float(sum(r.t for r in results)) / max(1, len(results))
        clr = min((r.min_clearance for r in results), default=float("nan"))
        print(f"{policy:<12}{rate.text():<26}{spl:>8.3f}{mt:>9.1f}s{clr:>9.2f}m")
        out[policy] = {"n": len(results), "success": ok, "rate": rate.p, "spl": spl, "mean_t": mt}
    if args.json:
        Path(args.json).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nJSON：{args.json}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from emr.report import main as report_main

    argv = ["--n", str(args.n)]
    if args.quick:
        argv.append("--quick")
    return int(report_main(argv))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m emr", description="具身移动机器人：地图 / 导航 / 语言 / 评测")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("map", help="画一张地图")
    p.add_argument("--seed", type=int, default=2001)
    p.add_argument("--difficulty", default="easy", choices=["easy", "medium", "hard", "dynamic"])
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_map)

    p = sub.add_parser("navi", help="从起点走到终点")
    p.add_argument("--seed", type=int, default=2001)
    p.add_argument("--difficulty", default="easy", choices=["easy", "medium", "hard", "dynamic"])
    p.add_argument("--policy", default="dwa", choices=["dwa", "pursuit", "astar"])
    p.add_argument("--all", action="store_true", help="跑 2000..2000+n-1 一组种子")
    p.add_argument("--n", type=int, default=5)
    p.set_defaults(func=cmd_navi)

    p = sub.add_parser("demo", help="语言指令 → 到达（阶段 12）")
    p.add_argument("--seed", type=int, default=2001)
    p.add_argument("--difficulty", default="easy", choices=["easy", "medium", "hard"])
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("eval", help="多策略对比")
    p.add_argument("--policies", nargs="+", default=["dwa", "pursuit"])
    p.add_argument("--n", type=int, default=5)
    p.add_argument("--difficulty", default="easy", choices=["easy", "medium", "hard"])
    p.add_argument("--json", default=None)
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("report", help="一键重生成总报告图与表")
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--quick", action="store_true")
    p.set_defaults(func=cmd_report)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except ImportError as exc:  # 依赖缺失时给出可执行的提示
        print(f"环境缺失：{exc}", file=sys.stderr)
        print("请用 D:\\Miniconda3\\envs\\emr\\python.exe 运行，或参考 ENVIRONMENT.md", file=sys.stderr)
        return 3


__all__ = ["build_parser", "cmd_demo", "cmd_eval", "cmd_map", "cmd_navi", "cmd_report", "main"]
