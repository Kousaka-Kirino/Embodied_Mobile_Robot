"""
阶段 12 验收：语义区域 + 语言指令 + 状态机 + 一键演示

跑法::

    python -m stage12_language.verify_stage12

判据写死在这里，每项都有数字与阈值；报告写到
``stage12_language/outputs/stage12_report.txt``，图写到同目录下的 PNG。
"""
from __future__ import annotations


import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from stage0_env.config import (  # noqa: E402
    GRID_RES,
    GROUNDING_MIN_ACCURACY,
    GROUNDING_ZERO_SHOT_GAP,
    LINE_WIDTH,
    ROBOT_RADIUS,
)
from stage0_env.plotting import PALETTE, save_figure, setup_matplotlib  # noqa: E402
from stage1_maps.mapgen import make_map  # noqa: E402
from stage1_maps.render import draw_map  # noqa: E402
from stage12_language.demo import DEFAULT_COMMANDS, draw_demo, run_demo, transcript  # noqa: E402
from stage12_language.language import normalize, parse_command  # noqa: E402
from stage12_language.task import (  # noqa: E402
    ARRIVED,
    FAILED,
    PARSE,
    PLAN,
    DRIVE,
    TaskRunner,
    route_length,
)
from stage12_language.zones import (  # noqa: E402
    MIN_ZONE_FRACTION,
    describe_zones,
    nearest_zone,
    usable_zones,
    zone_at,
    zone_map,
    zone_overlay,
)

OUT_DIR = Path(__file__).resolve().parent / "outputs"
SEED = 2001
results: list[tuple[str, str, bool, str]] = []


def check(name: str, ok: bool, detail: str) -> bool:
    results.append((name, detail, bool(ok), ""))
    tag = "[PASS]" if ok else "[FAIL]"
    print(f"{tag} {name}：{detail}")
    return bool(ok)


def _spec():
    return make_map(SEED, "easy", "rooms")


def _runner(spec, zones, controller="dwa"):
    return TaskRunner(spec.grid, spec.start, spec.start_yaw, controller=controller)


# ---------------------------------------------------------------- 1. 区域
def check_zones(spec) -> list:
    zones = zone_map(spec.grid)
    total_cells = sum((z.x1 - z.x0) * (z.y1 - z.y0) for z in zones)
    ok = len(zones) == 4 and total_cells == spec.grid.nx * spec.grid.ny
    check(
        "区域：2×2 四块、面积覆盖整张图",
        ok,
        f"{len(zones)} 块、格数合计 {total_cells} = {spec.grid.nx}×{spec.grid.ny}",
    )
    usable = usable_zones(zones)
    bad = [(z.name, float(spec.grid.clearance(*z.center))) for z in usable if spec.grid.clearance(*z.center) < ROBOT_RADIUS]
    check(
        "区域：代表点在可通行区（净空 ≥ 车半径）",
        not bad,
        f"{len(usable)} 个可用区域、最小净空 {min(spec.grid.clearance(*z.center) for z in usable):.3f} m（阈值 {ROBOT_RADIUS}），违例 {len(bad)}",
    )
    check(
        "区域：空区判定（占比阈值 %.2f）" % MIN_ZONE_FRACTION,
        all(z.fraction >= MIN_ZONE_FRACTION for z in usable),
        "四块占比 " + " / ".join(f"{z.name} {z.fraction:.0%}" for z in zones),
    )
    return zones


def check_zone_lookup(spec, zones) -> None:
    rng = np.random.default_rng(7)
    pts = []
    tries = 0
    while len(pts) < 200 and tries < 20000:
        tries += 1
        x, y = rng.uniform(0.3, 19.7), rng.uniform(0.3, 19.7)
        if spec.grid.clearance(x, y) >= ROBOT_RADIUS:
            pts.append((x, y))
    bad = 0
    for x, y in pts:
        zone = zone_at(zones, x, y, spec.grid)
        if zone is None:
            bad += 1
            continue
        ix, iy = spec.grid.cell_of(x, y)
        if not zone.contains_cell(int(ix), int(iy)):
            bad += 1
    check(
        "区域：200 个可通行点都能归到所属象限",
        bad == 0,
        f"不一致 {bad} 点（试了 {tries} 次找到 200 个可通行点）",
    )
    x, y = zones[0].center
    near = nearest_zone(zones, x + 0.01, y + 0.01)
    check("区域：nearest_zone 对自身代表点返回自己", near.name == zones[0].name, f"({x:.2f},{y:.2f}) → {near.name}")


# ---------------------------------------------------------------- 2. 语言
CASES = [
    ("去厨房", "goto_zone", "厨房"),
    ("到客厅去", "goto_zone", "客厅"),
    ("卧室在哪", "goto_zone", "卧室"),
    ("去书房", "goto_zone", "书房"),
    ("我要去厨房做饭", "goto_zone", "厨房"),
    ("去沙发那边", "goto_zone", "客厅"),
    ("去床", "goto_zone", "卧室"),
    ("去桌子那", "goto_zone", "书房"),
    ("去 12.0, 8.5", "goto_point", None),
    ("前往(3, 4)", "goto_point", None),
    ("停下", "stop", None),
    ("你好呀", "unknown", None),
]


def check_language() -> None:
    wrong = []
    for text, kind, zone in CASES:
        it = parse_command(text)
        if it.kind != kind or (zone is not None and it.zone != zone):
            wrong.append((text, it.kind, it.zone))
    check(
        "语言：12 条指令的意图与区域",
        not wrong,
        f"12 条中错 {len(wrong)} 条" + (f"：{wrong}" if wrong else "；例：" + "、".join(f"{t}→{parse_command(t).kind}" for t, _, _ in CASES[:4])),
    )
    it = parse_command("去 12.0, 8.5")
    ok = it.point is not None and abs(it.point[0] - 12.0) < 1e-9 and abs(it.point[1] - 8.5) < 1e-9
    check("语言：坐标里的逗号不被吞掉", ok, f"x={None if it.point is None else it.point[0]}、y={None if it.point is None else it.point[1]}")
    check("语言：空指令与纯动词都判 unknown", parse_command("").kind == "unknown" and parse_command("去").kind == "unknown", "空串与「去」都返回 unknown")
    check("语言：normalize 保留逗号与小数点", "," in normalize("去 12.0, 8.5") and "." in normalize("去 12.0, 8.5"), repr(normalize("去 12.0, 8.5")))


# ---------------------------------------------------------------- 3. 状态机
def check_stop_and_bad(spec, zones) -> None:
    runner = _runner(spec, zones)
    res = runner.run(usable_zones(zones), parse_command("停下"))
    check(
        "状态机：停车指令 0 拍结束、状态 arrived",
        res.steps == 0 and res.state == ARRIVED and res.reason == "stop",
        f"steps={res.steps}、state={res.state}、reason={res.reason}",
    )
    runner = _runner(spec, zones)
    res = runner.run(usable_zones(zones), parse_command("你好呀"))
    check(
        "状态机：听不懂 → failed / bad_intent、0 拍",
        res.steps == 0 and res.state == FAILED and res.reason == "bad_intent",
        f"steps={res.steps}、state={res.state}、reason={res.reason}",
    )
    # 目标落在墙里：要求被吸附到可通行格
    wall_pt = None
    for iy in range(0, spec.grid.ny, 7):
        for ix in range(0, spec.grid.nx, 7):
            if not spec.grid.free[iy, ix]:
                wall_pt = (float((ix + 0.5) * GRID_RES), float((iy + 0.5) * GRID_RES))
                break
        if wall_pt:
            break
    assert wall_pt is not None
    runner = _runner(spec, zones)
    res = runner.run(usable_zones(zones), parse_command(f"去 {wall_pt[0]:.2f}, {wall_pt[1]:.2f}"))
    ok = res.target is not None and spec.grid.is_free_xy(*res.target)
    check("状态机：墙里的目标点被吸附到可通行格", ok, f"请求 {wall_pt[0]:.2f},{wall_pt[1]:.2f} → 实际 {None if res.target is None else tuple(round(v, 2) for v in res.target)}")


def check_four_commands(spec, zones):
    usable = usable_zones(zones)
    got = []
    traces = []
    for text in DEFAULT_COMMANDS:
        runner = _runner(spec, zones)
        res = runner.run(usable, parse_command(text))
        got.append(res)
        traces.append(np.asarray(res.trace))
    ok = all(r.success for r in got)
    check(
        "状态机：四条房间指令全部到达",
        ok,
        f"{sum(r.success for r in got)}/{len(got)}，用时 " + " / ".join(f"{r.t:.1f}s" for r in got),
    )
    want = [(PARSE, PLAN), (PLAN, DRIVE), (DRIVE, ARRIVED)]
    sequences = [[(a, b) for _, a, b in r.transitions] for r in got]
    check(
        "状态机：每条都是 parse→plan→drive→arrived",
        all(seq == want for seq in sequences),
        f"三种切换的序列一致；示例 {sequences[0]}",
    )
    bad_pts = 0
    for tr in traces:
        for x, y in tr:
            if spec.grid.clearance(float(x), float(y)) <= 0.0:
                bad_pts += 1
    check("状态机：轨迹全程不穿墙（净空 > 0）", bad_pts == 0, f"{sum(len(t) for t in traces)} 个轨迹点、穿墙 {bad_pts} 个")
    return got, traces


def check_determinism(spec, zones) -> None:
    usable = usable_zones(zones)
    a = _runner(spec, zones).run(usable, parse_command("去书房")).trace
    b = _runner(spec, zones).run(usable, parse_command("去书房")).trace
    diff = float(np.abs(np.asarray(a) - np.asarray(b)).max()) if len(a) == len(b) else float("inf")
    check("状态机：同一指令两次跑轨迹逐点相同", diff == 0.0, f"{len(a)} 点、最大差 {diff:.1e}")


def check_budget(spec, zones) -> None:
    usable = usable_zones(zones)
    t0 = time.perf_counter()
    runs = [_runner(spec, zones).run(usable, parse_command(c)) for c in DEFAULT_COMMANDS]
    wall = time.perf_counter() - t0
    slowest = max((r.t for r in runs), default=0.0)
    check(
        "预算：四条指令总墙钟 ≤ 3 s、单回合规划+执行 ≤ 60 s 仿真时间",
        wall <= 3.0 and slowest <= 60.0,
        f"墙钟 {wall:.2f} s、最慢回合仿真 {slowest:.1f} s；每拍平均 {1000 * wall / max(1, sum(r.steps for r in runs)):.2f} ms",
    )


# ---------------------------------------------------------------- 4. 产物
def check_artifacts() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = run_demo(SEED, commands=DEFAULT_COMMANDS)
    jp = OUT_DIR / "stage12_demo.json"
    jp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    ok_json = all(k in data for k in ("map_seed", "zones", "runs", "success_rate"))
    check("产物：JSON 字段齐全、成功率为 1.0", ok_json and abs(data["success_rate"] - 1.0) < 1e-9, f"success_rate={data['success_rate']}、{len(data['runs'])} 条指令、{jp.stat().st_size / 1024:.1f} KB")

    spec = _spec()
    usable = usable_zones(zone_map(spec.grid))
    lines = transcript([_runner(spec, spec).run(usable, parse_command(c)) for c in DEFAULT_COMMANDS])
    has_user = any(line.startswith("[用户]") for line in lines)
    has_result = sum(1 for line in lines if line.startswith("[结果]"))
    check(
        "产物：对话式日志含用户/解析/执行/结果",
        has_user and has_result == len(DEFAULT_COMMANDS),
        f"{len(lines)} 行、[结果] {has_result} 条、合计行「{lines[-1]}」",
    )


def make_figure(spec, zones) -> Path:
    setup_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 7.2), gridspec_kw={"width_ratios": [1.0, 1.0]})

    # 左：区域上色 + 代表点 + 一条 A* 路径
    ax = axes[0]
    target = zones[3].center
    fake = _FakeSpec(spec, spec.start, target)
    draw_map(ax, fake, title="", show_robot=True, show_grid_lines=False)
    ax.imshow(
        zone_overlay(spec.grid, zones),
        origin="lower",
        extent=(0, spec.grid.nx * GRID_RES, 0, spec.grid.ny * GRID_RES),
        zorder=2,
    )
    for z in zones:
        ax.plot(*z.center, marker="o", color=z.color, ms=7, zorder=6)
        ax.text(z.center[0], z.center[1] + 0.9, z.name, color=z.color, fontsize=12, ha="center", weight="bold", zorder=6)
    from stage4_astar.astar import plan as astar_plan

    res = astar_plan(spec.grid, spec.start, target)
    if res.success:
        ax.plot(res.path[:, 0], res.path[:, 1], color=PALETTE["astar"], lw=2.0, zorder=5, label="A* 到「书房」")
    ax.legend(loc="lower right", fontsize=9)
    ax.set_title(f"四个语义区域（地图 #{SEED}）\n{describe_zones(zones)}", fontsize=11)

    # 右：四条指令的用时与路程
    ax = axes[1]
    usable = usable_zones(zones)
    runs = [_runner(spec, zones).run(usable, parse_command(c)) for c in DEFAULT_COMMANDS]
    labels = [c for c in DEFAULT_COMMANDS]
    x = np.arange(len(runs))
    ax.bar(x - 0.2, [r.t for r in runs], width=0.38, color=PALETTE["dwa"], label="到达用时 (s)")
    ax.set_ylabel("到达用时 (s)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, max(10.0, max(r.t for r in runs) * 1.25))
    ax2 = ax.twinx()
    ax2.bar(x + 0.2, [r.travelled for r in runs], width=0.38, color=PALETTE["ppo"], label="实际路程 (m)")
    ax2.set_ylabel("实际路程 (m)")
    ax2.set_ylim(0, max(10.0, max(r.travelled for r in runs) * 1.25))
    ax.set_title("四条指令：全部到达\n" + " / ".join(f"{r.t:.1f}s" for r in runs), fontsize=11)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=9)

    fig.tight_layout()
    out = OUT_DIR / "stage12_zones.png"
    save_figure(fig, out)
    return out


class _FakeSpec:
    """draw_map 只用到 start / start_yaw / goal 三个字段。"""

    def __init__(self, spec, start, goal):
        self.start = (float(start[0]), float(start[1]))
        self.start_yaw = float(getattr(spec, "start_yaw", 0.0))
        self.goal = (float(goal[0]), float(goal[1]))
        self.grid = spec.grid
        self.seed = spec.seed
        self.difficulty = spec.difficulty
        self.style = getattr(spec, "style", "")


def check_figure(fig_path: Path) -> None:
    kb = fig_path.stat().st_size / 1024.0
    check("产物：验收图落盘", fig_path.exists() and kb > 30, f"{fig_path.name} {kb:.0f} KB")
    demo_png = OUT_DIR / "stage12_demo.png"
    summary = draw_demo(SEED, commands=DEFAULT_COMMANDS, path=demo_png)
    kb2 = demo_png.stat().st_size / 1024.0
    check(
        "产物：2×2 演示图落盘（每条指令一格）",
        demo_png.exists() and kb2 > 60 and len(summary["panels"]) == 4,
        f"{demo_png.name} {kb2:.0f} KB、{len(summary['panels'])} 格",
    )


# ------------------------------------------------- 3.5 视觉-语言接地（CLIP）
def check_grounding() -> None:
    """区域名是匿名的，房型靠 CLIP 看图判断——这条链必须真的能跑。"""
    from stage12_language.grounding import evaluate as eval_grounding

    t0 = time.perf_counter()
    res = eval_grounding(3, seed0=3000, with_zero_shot=True)
    wall = time.perf_counter() - t0
    pred = res["type_accuracy"]
    cmd = res["command_accuracy"]
    zs = res["zero_shot_type_accuracy"] or 0.0
    check(
        "CLIP 接地：房型识别 ≥ 90%",
        pred >= GROUNDING_MIN_ACCURACY,
        f"{pred:.1%}（{res['n_zones']} 块区域，门限 {GROUNDING_MIN_ACCURACY:.0%}）；"
        f"全量 48 块的数字见 runs/grounding_dev.json 与 runs/grounding_holdout.json",
    )
    check(
        "CLIP 接地：指令选区域 ≥ 90%",
        cmd >= GROUNDING_MIN_ACCURACY,
        f"{cmd:.1%}（{res['n_commands']} 条指令，门限 {GROUNDING_MIN_ACCURACY:.0%}）",
    )
    check(
        "CLIP 接地：比纯文本零样本至少高 30 pt",
        pred - zs >= GROUNDING_ZERO_SHOT_GAP,
        f"原型 {pred:.1%} vs 零样本 {zs:.1%}（差 {pred - zs:+.1%}，门限 {GROUNDING_ZERO_SHOT_GAP:.0%}）；"
        f"零样本和瞎猜一样，这是这批俯视图的真实结论，编码耗时 {wall:.1f} s",
    )


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * LINE_WIDTH)
    print("阶段 12 验收：语义区域 + 语言指令 + 状态机")
    print("=" * LINE_WIDTH)
    t_start = time.perf_counter()

    spec = _spec()
    zones = check_zones(spec)
    check_zone_lookup(spec, zones)
    check_language()
    check_stop_and_bad(spec, zones)
    check_four_commands(spec, zones)
    check_determinism(spec, zones)
    check_budget(spec, zones)
    check_artifacts()
    fig_path = make_figure(spec, zones)
    check_figure(fig_path)
    check_grounding()

    n_fail = sum(1 for _, _, ok, _ in results if not ok)
    elapsed = time.perf_counter() - t_start
    print("-" * LINE_WIDTH)
    lines = ["阶段 12 验收报告", ""]
    for name, detail, ok, _ in results:
        lines.append(f"[{'PASS' if ok else 'FAIL'}] {name}")
        lines.append(f"        {detail}")
    lines += ["", f"总计 {len(results)} 项，失败 {n_fail} 项，耗时 {elapsed:.1f} s"]
    report = OUT_DIR / "stage12_report.txt"
    report.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[-3:]))
    print(f"报告写入 {report}")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
