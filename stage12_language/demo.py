"""
阶段 12 · 一句话跑一次：演示脚本与复盘图

这个模块做三件事：

1. ``run_demo``：给一张地图与一串指令，逐条跑完整状态机，返回可 JSON 化的结果；
2. ``transcript``：把结果排成「人说的话 → 机器做了什么」的对话式日志，
   答辩现场可以直接投屏；
3. ``draw_demo``：2×2 复盘图——每条指令一格，画出语义区域、A* 路径、实际轨迹。

为什么单独做一个 demo 入口
--------------------------
阶段 0–11 的验收都是「检查一组数字」。这一阶段要证明的是**链路**：
一句话进来、一个回合出去。链路的问题只有跑一遍才看得见——比如
「解析成功但目标在墙里」「路径规划成功但车没动」「到了却没停」。
所以这里的主函数是 ``main() -> int``，跑完打印表格，任何一条失败返回 1。
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from stage0_env.config import GRID_RES, LINE_WIDTH
from stage0_env.plotting import PALETTE, save_figure, setup_matplotlib
from stage1_maps.mapgen import make_map
from stage1_maps.render import draw_map
from stage1_maps.grid import GridMap
from stage12_language.language import Intent, parse_command
from stage12_language.task import TaskResult, TaskRunner, route_length
from stage12_language.zones import Zone, describe_zones, usable_zones, zone_map, zone_overlay

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "stage12_language" / "outputs"

#: 默认的四条指令：四个房间各一条。改这里就能改演示内容。
DEFAULT_COMMANDS: tuple[str, ...] = ("去厨房", "到客厅去", "去卧室", "去书房")


def run_demo(
    map_seed: int = 2001,
    *,
    difficulty: str = "easy",
    commands: tuple[str, ...] = DEFAULT_COMMANDS,
    controller: str = "dwa",
    max_t: float = 90.0,
) -> dict:
    """跑一张地图上的全部指令，返回字典（可直接 ``json.dump``）。"""
    spec = make_map(map_seed, difficulty, None)
    grid = spec.grid
    zones = zone_map(grid)
    usable = usable_zones(zones)

    runs: list[dict] = []
    results: list[TaskResult] = []
    for text in commands:
        runner = TaskRunner(grid, spec.start, spec.start_yaw, controller=controller, max_t=max_t)
        t0 = time.perf_counter()
        result = runner.run(usable, parse_command(text))
        wall = time.perf_counter() - t0
        results.append(result)
        runs.append(
            {
                "command": text,
                "intent": {
                    "kind": result.intent.kind,
                    "zone": result.intent.zone,
                    "point": result.intent.point,
                    "confidence": result.intent.confidence,
                    "reason": result.intent.reason,
                },
                "zone": None if result.zone is None else result.zone.name,
                "target": result.target,
                "success": result.success,
                "state": result.state,
                "reason": result.reason,
                "t": round(result.t, 3),
                "steps": result.steps,
                "travelled": round(result.travelled, 3),
                "final_distance": round(result.final_distance, 3),
                "wall_s": round(wall, 3),
                "transitions": [[round(t, 2), a, b] for t, a, b in result.transitions],
            }
        )

    return {
        "map_seed": map_seed,
        "difficulty": difficulty,
        "controller": controller,
        "zones": [
            {
                "name": z.name,
                "center": [round(z.center[0], 3), round(z.center[1], 3)],
                "fraction": round(z.fraction, 4),
                "n_free": z.n_free,
            }
            for z in zones
        ],
        "runs": runs,
        "success_rate": float(np.mean([r.success for r in results])) if results else 0.0,
    }


def transcript(results: list[TaskResult]) -> list[str]:
    """把一次演示排成对话式日志（每条指令五行）。"""
    lines: list[str] = []
    for res in results:
        lines.append("=" * LINE_WIDTH)
        lines.append(f"[用户] {res.intent.raw}")
        lines.append(f"[解析] {res.intent.describe()}")
        if res.zone is not None:
            lines.append(f"[定位] 「{res.zone.name}」代表点 ({res.target[0]:.2f}, {res.target[1]:.2f})")
        elif res.target is not None:
            lines.append(f"[定位] 目标坐标 ({res.target[0]:.2f}, {res.target[1]:.2f})")
        else:
            lines.append("[定位] 没有可用目标")
        lines.append(
            f"[执行] {res.steps} 拍 / {res.t:.1f} s / 走了 {res.travelled:.1f} m"
            f" / 状态切换 {len(res.transitions)} 次"
        )
        lines.append(f"[结果] {res.describe()}")
    lines.append("=" * LINE_WIDTH)
    ok = sum(1 for r in results if r.success)
    lines.append(f"合计 {len(results)} 条指令，到达 {ok} 条（{ok / max(1, len(results)):.0%}）")
    return lines


def _spec_like(spec, grid, start_xy, start_yaw, goal_xy):
    """把「位姿 + 目标」包成 render.draw_map 认的 MapSpec（它只要 start/goal 两个字段）。"""
    from stage1_maps.mapgen import MapSpec

    return MapSpec(
        seed=spec.seed,
        difficulty=spec.difficulty,
        style=spec.style,
        grid=grid,
        start=(float(start_xy[0]), float(start_xy[1])),
        goal=(float(goal_xy[0]), float(goal_xy[1])),
        start_yaw=float(start_yaw),
    )


def draw_demo(
    map_seed: int = 2001,
    *,
    difficulty: str = "easy",
    commands: tuple[str, ...] = DEFAULT_COMMANDS,
    controller: str = "dwa",
    path: Path | None = None,
) -> dict:
    """画 2×2 复盘图：每条指令一格（区域、路径、轨迹）。"""
    setup_matplotlib()
    import matplotlib.pyplot as plt

    spec = make_map(map_seed, difficulty, None)
    grid = spec.grid
    zones = zone_map(grid)
    usable = usable_zones(zones)

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 12.0))
    axes = axes.ravel()
    summary: dict = {"panels": []}

    for ax, text in zip(axes, commands):
        runner = TaskRunner(grid, spec.start, spec.start_yaw, controller=controller)
        result = runner.run(usable, parse_command(text))
        target = result.target if result.target is not None else (0.0, 0.0)
        fake = _spec_like(spec, grid, spec.start, spec.start_yaw, target)
        draw_map(ax, fake, title="", show_robot=True, show_grid_lines=False)

        # 语义区域：只在空地上色（墙保持原样），再写区域名
        ax.imshow(
            zone_overlay(grid, zones),
            origin="lower",
            extent=(0, grid.nx * GRID_RES, 0, grid.ny * GRID_RES),
            interpolation="nearest",
            zorder=2,
        )
        for zone in zones:
            # 标签放在代表点上方 1.6 m，避开横贯中线的墙
            lx = float(np.clip(zone.center[0], 0.9, grid.nx * GRID_RES - 1.2))
            ly = float(np.clip(zone.center[1] + 1.6, 0.6, grid.ny * GRID_RES - 0.8))
            ax.text(
                lx,
                ly,
                zone.name,
                fontsize=13,
                color=zone.color,
                weight="bold",
                ha="center",
                zorder=6,
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.75),
            )

        if result.trace:
            tr = np.asarray(result.trace)
            ax.plot(tr[:, 0], tr[:, 1], color=PALETTE["ppo"], linewidth=2.2, label="实际轨迹", zorder=5)
        if result.target is not None:
            ax.plot(*result.target, marker="*", markersize=16, color=PALETTE["goal"], zorder=6)
        ax.plot(
            [spec.start[0], result.trace[-1][0]] if result.trace else [spec.start[0]],
            [spec.start[1], result.trace[-1][1]] if result.trace else [spec.start[1]],
            linestyle="none",
        )

        head = "到达" if result.success else f"未到达（{result.reason}）"
        ax.set_title(
            f"「{text}」→ {head}\n"
            f"{result.steps} 拍 / {result.t:.1f} s / {result.travelled:.1f} m",
            fontsize=11,
        )
        ax.legend(loc="lower right", fontsize=9, framealpha=0.9)
        summary["panels"].append(
            {"command": text, "success": result.success, "t": result.t, "steps": result.steps}
        )

    fig.suptitle(
        f"阶段 12 · 语言 → 区域 → 路径 → 到达（地图 #{map_seed}，{difficulty}，控制器 {controller}）",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = path if path is not None else OUT_DIR / "stage12_demo.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, out)
    summary["path"] = str(out)
    summary["zones"] = describe_zones(zones)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段 12 演示：一句话 → 一个回合")
    parser.add_argument("--map-seed", type=int, default=2001)
    parser.add_argument("--difficulty", default="easy", choices=["easy", "medium", "hard"])
    parser.add_argument("--commands", nargs="+", default=list(DEFAULT_COMMANDS))
    parser.add_argument("--controller", default="dwa", choices=["dwa", "pursuit"])
    parser.add_argument("--out", default=str(OUT_DIR / "stage12_demo.png"))
    parser.add_argument("--json", default=str(OUT_DIR / "stage12_demo.json"))
    args = parser.parse_args(argv)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = run_demo(
        args.map_seed,
        difficulty=args.difficulty,
        commands=tuple(args.commands),
        controller=args.controller,
    )
    Path(args.json).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    # 重新跑一遍拿 TaskResult（run_demo 只返回可 JSON 化的字典）
    spec = make_map(args.map_seed, args.difficulty, None)
    usable = usable_zones(zone_map(spec.grid))
    results = [
        TaskRunner(spec.grid, spec.start, spec.start_yaw, controller=args.controller).run(
            usable, parse_command(text)
        )
        for text in args.commands
    ]
    for line in transcript(results):
        print(line)
    print(f"\nJSON：{args.json}")
    summary = draw_demo(
        args.map_seed,
        difficulty=args.difficulty,
        commands=tuple(args.commands),
        controller=args.controller,
        path=Path(args.out),
    )
    print(f"图：{summary['path']}；{summary['zones']}")
    return 0 if all(r.success for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())

