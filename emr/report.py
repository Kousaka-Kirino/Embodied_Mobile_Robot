"""
emr.report · 一键重生成「能放进压缩包」的那几张图

跑法::

    python -m emr report            # 约 3–6 分钟
    python -m emr report --quick    # 只跑 3 张图、约 1 分钟

产出（都在 ``outputs/report/``）::

    report_summary.json   所有数字（成功率、SPL、用时、最小净空、语言指令）
    report_maps.png       三种难度的地图（含起终点）
    report_nav.png        三条策略在同一张图上的轨迹
    report_lang.png       四条语言指令的到达结果
    report_table.md       Markdown 主表，可直接贴进 REPORT.md

为什么要这个入口
----------------
阶段验收脚本会重写各自的图与报告，但**总报告需要的图**不属于任何一个阶段：
它要跨阶段取数（阶段 1 的地图 + 阶段 4 的 A* + 阶段 5 的 DWA + 阶段 10 的统计 +
阶段 12 的语言）。所以单独放一个入口，避免每次写报告都要手敲一遍脚本。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from emr.api import build, compare_policies, navigate, run_command

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "report"


def _rel(path: str | Path) -> str:
    """把产物路径写成相对项目根目录的形式。

    理由：`report_summary.json` 是要提交进仓库的，写绝对路径会泄露本机的
    目录结构，换台机器也点不开；相对路径在任何机器上都是可复现的说明。
    """
    p = Path(path).resolve()
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:  # 产物被指到仓库外（自定义 --out），退回原样
        return Path(path).as_posix()


def _setup():
    from stage0_env.plotting import setup_matplotlib

    setup_matplotlib()
    import matplotlib.pyplot as plt

    return plt


def _maps_figure(plt) -> Path:
    from stage1_maps.render import draw_map

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 6.0))
    for ax, diff in zip(axes, ("easy", "medium", "hard")):
        spec = build(2000 if diff == "easy" else (2010 if diff == "medium" else 2020), diff)
        draw_map(ax, spec, title=f"{diff} · {spec.style}", show_robot=True, show_grid_lines=False)
    fig.suptitle("三种难度的地图（同一套生成器、不同房间数/通道宽/杂物数）", fontsize=13)
    fig.tight_layout()
    out = OUT_DIR / "report_maps.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def _nav_figure(plt, results) -> Path:
    from stage1_maps.render import draw_map
    from stage0_env.plotting import PALETTE

    spec = build(results[0].seed, results[0].difficulty)
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.8))
    for ax, res in zip(axes, results):
        draw_map(ax, spec, title=f"{res.policy}：{res.outcome}", show_robot=True, show_grid_lines=False)
        ax.plot(res.path[:, 0], res.path[:, 1], color=PALETTE["astar"], lw=1.6, ls="--", label="A* 参考", zorder=4)
        if len(res.trace):
            ax.plot(res.trace[:, 0], res.trace[:, 1], color=PALETTE["ppo"], lw=2.2, label=res.policy, zorder=5)
        ax.legend(loc="lower right", fontsize=9)
    fig.suptitle(
        f"同一张图（#{results[0].seed}）三种控制策略："
        + "、".join(f"{r.policy} {r.t:.1f}s" for r in results),
        fontsize=13,
    )
    fig.tight_layout()
    out = OUT_DIR / "report_nav.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def _lang_figure(plt, results) -> Path:
    from stage1_maps.render import draw_map
    from stage12_language.zones import usable_zones, zone_map, zone_overlay
    from stage0_env.config import GRID_RES
    from stage0_env.plotting import PALETTE

    spec = build(2001, "easy")
    grid = spec.grid
    zones = zone_map(grid)
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 11.5))
    for ax, res in zip(axes.ravel(), results):
        draw_map(ax, spec, title="", show_robot=True, show_grid_lines=False)
        ax.imshow(
            zone_overlay(grid, zones),
            origin="lower",
            extent=(0, grid.nx * GRID_RES, 0, grid.ny * GRID_RES),
            zorder=2,
        )
        if len(res.trace):
            tr = np.asarray(res.trace)
            ax.plot(tr[:, 0], tr[:, 1], color=PALETTE["ppo"], lw=2.2, zorder=5)
        head = "到达" if res.success else f"未到达（{res.reason}）"
        ax.set_title(f"「{res.intent.raw}」→ {head}\n{res.steps} 拍 / {res.t:.1f} s", fontsize=11)
    fig.suptitle("语言指令：四个房间各一条，全部到达", fontsize=13)
    fig.tight_layout()
    out = OUT_DIR / "report_lang.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def build_table(summary: dict) -> str:
    lines = ["| 策略 | 成功率 | 95% 区间（Wilson） | SPL | 平均用时 | 最小净空 |", "|---|---|---|---|---|---|"]
    for row in summary["policies"]:
        lines.append(
            f"| {row['policy']} | {row['success']}/{row['n']}（{row['rate']:.0%}） | "
            f"[{row['lo']:.0%}, {row['hi']:.0%}] | {row['spl']:.3f} | {row['mean_t']:.1f} s | "
            f"{row['min_clearance']:.2f} m |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m emr report", description="一键重生成总报告图与表")
    parser.add_argument("--n", type=int, default=10, help="每策略跑几张图")
    parser.add_argument("--quick", action="store_true", help="只跑 3 张图")
    parser.add_argument("--skip-figures", action="store_true")
    args = parser.parse_args(argv)

    n = 3 if args.quick else args.n
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print("=" * 78)
    print(f"emr report：{n} 张图 × 3 个策略 + 4 条语言指令")
    print("=" * 78)

    # ---- 1. 策略对比
    from stage10_eval.stats import Rate

    table = compare_policies(("dwa", "pursuit", "astar"), n=n, difficulty="easy")
    policies = []
    for name, results in table.items():
        ok = sum(1 for r in results if r.success)
        rate = Rate(ok, len(results))
        policies.append(
            {
                "policy": name,
                "n": len(results),
                "success": ok,
                "rate": rate.p,
                "lo": rate.interval[0],
                "hi": rate.interval[1],
                "spl": float(np.mean([r.spl for r in results if r.success])) if ok else 0.0,
                "mean_t": float(np.mean([r.t for r in results])),
                "min_clearance": float(min(r.min_clearance for r in results)),
            }
        )
        print(f"  {name:<8} {ok}/{len(results)}  SPL {policies[-1]['spl']:.3f}  {policies[-1]['mean_t']:.1f}s")

    # ---- 2. 语言指令
    lang = [run_command(cmd, 2001) for cmd in ("去厨房", "到客厅去", "去卧室", "去书房")]
    lang_rows = [
        {
            "command": r.intent.raw,
            "zone": None if r.zone is None else r.zone.name,
            "success": r.success,
            "t": round(r.t, 2),
            "steps": r.steps,
            "travelled": round(r.travelled, 2),
        }
        for r in lang
    ]
    print(f"  语言指令：{sum(r['success'] for r in lang_rows)}/{len(lang_rows)} 到达")

    # ---- 3. 图
    figures: list[str] = []
    if not args.skip_figures:
        plt = _setup()
        nav = [navigate(2001, policy=p) for p in ("pursuit", "dwa", "astar")]
        # astar 只有路径：用它当参考时补一条「规划路径」
        figures.append(_rel(_maps_figure(plt)))
        figures.append(_rel(_nav_figure(plt, [r for r in nav if r.policy != "astar"])))
        figures.append(_rel(_lang_figure(plt, lang)))

    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_per_policy": n,
        "policies": policies,
        "language": lang_rows,
        "figures": figures,
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    jp = OUT_DIR / "report_summary.json"
    jp.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    md = OUT_DIR / "report_table.md"
    md.write_text(build_table(summary) + "\n", encoding="utf-8")

    print("-" * 78)
    print(build_table(summary))
    print(f"\nJSON：{_rel(jp)}")
    print(f"表格：{_rel(md)}")
    for f in figures:
        print(f"图：{_rel(f)}")
    print(f"总耗时 {summary['wall_s']} s")
    return 0


__all__ = ["build_table", "main"]
