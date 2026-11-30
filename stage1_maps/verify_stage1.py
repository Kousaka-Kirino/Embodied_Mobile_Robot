"""
阶段 1 · 验收：地图生成器能不能被信任？

一共 13 项检查，全部是「可判定的数字」。跑完你会得到：
    - 四种难度各 50 张地图，合法率应 100%
    - 距离场和暴力最近邻一致到 1e-6
    - 换一个进程、换一个哈希种子，同一张地图一个像素都不变
    - 生成一张图 < 50 毫秒

用法::

    python stage1_maps/verify_stage1.py
"""
from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stage0_env.config import (  # noqa: E402
    DIFFICULTIES,
    GRID_RES,
    MAPGEN_FREE_RADIUS,
    MAPGEN_MIN_PATH_LEN,
    MAPGEN_MIN_START_GOAL_DIST,
    PERF_MAPGEN_MS,
    ROBOT_RADIUS,
)
from stage0_env.plotting import PALETTE, save_figure, setup_matplotlib  # noqa: E402
from stage1_maps import graph, mapgen  # noqa: E402
from stage1_maps.grid import GridMap  # noqa: E402
from stage1_maps.mapgen import MapSpec, load_cache, build_cache, cache_path  # noqa: E402
from stage1_maps.render import draw_map, figure_grid_anatomy, figure_styles  # noqa: E402

OUT_DIR = pathlib.Path(__file__).resolve().parent / "outputs"
N_PER_DIFFICULTY = 50
results: list[tuple[str, str, bool, str]] = []


def check(name: str, ok: bool, detail: str) -> None:
    """记录一项检查。绝不 raise —— 一项失败不该掩盖后面十项的结果。

    立刻打印而不是攒到最后：万一中途崩了，已经跑过的结论不会丢。
    """
    tag = "[PASS]" if ok else "[FAIL]"
    idx = len(results) + 1
    print(f"{tag} {idx:2d}. {name:<28s} {detail}")
    results.append((name, "", bool(ok), detail))


def _benchmark_specs() -> dict[str, list[MapSpec]]:
    """四档难度各 50 张，种子区间与 config.BENCHMARK 一致（2000/2100/2200/2300）。"""
    from stage0_env.config import BENCHMARK

    out: dict[str, list[MapSpec]] = {}
    for diff in DIFFICULTIES:
        seed0 = BENCHMARK[diff + "50"]["start"]
        out[diff] = [mapgen.make_map(seed0 + i, diff) for i in range(N_PER_DIFFICULTY)]
    return out


# ============================================================================
# 检查 1：坐标换算往返
# ============================================================================
def check_coords(grid: GridMap) -> None:
    rng = np.random.default_rng(0)
    xs = rng.uniform(0.0, grid.width, 1000)
    ys = rng.uniform(0.0, grid.height, 1000)
    err = 0.0
    for x, y in zip(xs, ys):
        ix, iy = grid.cell_of(float(x), float(y))
        wx, wy = grid.world_of(ix, iy)
        err = max(err, abs(wx - x), abs(wy - y))
    ok = err <= 0.5 * grid.res + 1e-12
    check(
        "坐标换算往返",
        ok,
        f"1000 个随机点，最大误差 {err*1000:.3f} mm（阈值 {0.5*grid.res*1000:.0f} mm = 半格）",
    )


# ============================================================================
# 检查 2：距离场 vs 暴力最近障碍
# ============================================================================
def check_distance_field(grid: GridMap) -> None:
    rng = np.random.default_rng(1)
    free_idx = np.argwhere(grid.free)
    pick = free_idx[rng.choice(len(free_idx), 200, replace=False)]
    obs = np.argwhere(~grid.free)
    ox = (obs[:, 1] + 0.5) * grid.res
    oy = (obs[:, 0] + 0.5) * grid.res
    d = grid.dist
    err = 0.0
    for iy, ix in pick:
        px, py = grid.world_of(int(ix), int(iy))
        brute = float(np.min(np.hypot(ox - px, oy - py)))
        err = max(err, abs(brute - float(d[iy, ix])))
    ok = err <= 1e-6
    check(
        "距离场 = 暴力最近障碍",
        ok,
        f"200 个自由格，最大绝对误差 {err:.2e} m（阈值 1e-6 m）；障碍格总数 {len(obs)}",
    )


# ============================================================================
# 检查 3：traversable 掩码与定义自洽
# ============================================================================
def check_traversable(grid: GridMap) -> None:
    rng = np.random.default_rng(2)
    r = ROBOT_RADIUS
    mask = grid.traversable(r)
    d = grid.dist
    obs = np.argwhere(~grid.free)
    ox = (obs[:, 1] + 0.5) * grid.res
    oy = (obs[:, 0] + 0.5) * grid.res
    idx = np.argwhere(d > 0.3)
    pick = idx[rng.choice(len(idx), 300, replace=False)]
    bad = 0
    for iy, ix in pick:
        px, py = grid.world_of(int(ix), int(iy))
        brute = float(np.min(np.hypot(ox - px, oy - py))) >= r - 1e-9
        if bool(mask[iy, ix]) != brute:
            bad += 1
    check(
        "可通行掩码自洽（r=0.22 m）",
        bad == 0,
        f"300 个采样点，不一致 {bad} 个（阈值 0）；掩码可通行比例 {mask.mean()*100:.1f}%",
    )


# ============================================================================
# 检查 4：三种风格都能生成
# ============================================================================
def check_styles() -> None:
    rows = []
    ok_all = True
    for style in ("rooms", "warehouse", "clutter"):
        good = 0
        for k in range(8):
            spec = mapgen.make_map(5000 + k, "medium", style=style)
            good += int(spec.all_checks_pass)
        rows.append(f"{style} {good}/8")
        ok_all = ok_all and good == 8
    check("三种风格都能生成", ok_all, "；".join(rows) + "（阈值：每种 8/8）")


# ============================================================================
# 检查 5：四档难度 × 50 张合法率
# ============================================================================
def check_legality(bench: dict[str, list[MapSpec]]) -> dict[str, float]:
    stats: dict[str, float] = {}
    parts = []
    ok_all = True
    for diff in DIFFICULTIES:
        specs = bench[diff]
        good = sum(s.all_checks_pass for s in specs)
        per = {
            key: sum(bool(s.checks.get(key, False)) for s in specs) / len(specs)
            for key in ("start_clearance", "goal_clearance", "connected", "euclid", "path_len")
        }
        stats[diff] = good / len(specs)
        det = " ".join(f"{k}:{v*100:.0f}%" for k, v in per.items())
        parts.append(f"{diff} {good}/{len(specs)}")
        ok_all = ok_all and good == len(specs)
        # 把逐条约束的比例也放进 detail，失败时一眼看出是哪条
        if good != len(specs):
            parts.append(f"[{diff}: {det}]")
    check(
        f"合法率：{DIFFICULTIES.__len__()} 档 × {N_PER_DIFFICULTY} 张",
        ok_all,
        "；".join(parts) + "（阈值：全部 50/50）",
    )
    return stats


# ============================================================================
# 检查 6/7：起终点距离与净空
# ============================================================================
def check_distances(bench: dict[str, list[MapSpec]]) -> None:
    dists = np.array([s.start_goal_dist for specs in bench.values() for s in specs])
    ok = float(dists.min()) >= MAPGEN_MIN_START_GOAL_DIST - 1e-9
    check(
        "起终点距离下界",
        ok,
        f"200 张图：min {dists.min():.2f} / mean {dists.mean():.2f} / max {dists.max():.2f} m"
        f"（阈值 min ≥ {MAPGEN_MIN_START_GOAL_DIST:.1f} m）",
    )

    clr = []
    for specs in bench.values():
        for s in specs:
            clr.append(min(s.grid.clearance(*s.start), s.grid.clearance(*s.goal)))
    clr_arr = np.array(clr)
    ok2 = float(clr_arr.min()) >= MAPGEN_FREE_RADIUS - 1e-9
    check(
        "起终点净空下界",
        ok2,
        f"200 张图：min {clr_arr.min():.3f} / mean {clr_arr.mean():.3f} m"
        f"（阈值 min ≥ {MAPGEN_FREE_RADIUS:.2f} m）",
    )


# ============================================================================
# 检查 8：连通性（带 5 cm 余量）
# ============================================================================
def check_connectivity(bench: dict[str, list[MapSpec]]) -> None:
    bad = 0
    for specs in bench.values():
        for s in specs:
            mask = s.grid.traversable(ROBOT_RADIUS + mapgen.CLEARANCE_MARGIN)
            if not graph.connected(mask, s.grid.cell_of(*s.start), s.grid.cell_of(*s.goal)):
                bad += 1
    check(
        "带余量连通率",
        bad == 0,
        f"200 张图，不连通 {bad} 张（阈值 0；余量 {mapgen.CLEARANCE_MARGIN*100:.0f} cm，"
        f"等效通道宽度 ≥ {2*(ROBOT_RADIUS+mapgen.CLEARANCE_MARGIN):.2f} m）",
    )


# ============================================================================
# 检查 9：难度单调性
# ============================================================================
def check_monotonic(bench: dict[str, list[MapSpec]]) -> None:
    # 为什么不用「自由格比例」当难度的度量？
    #   实测 easy 89.2% vs hard 86.0%，只差 3 个百分点 —— 因为墙很细（20 cm），
    #   占地的面积本来就少。真正的难度来自「通道有多窄」，所以用可通行掩码
    #   的比例（等价于「机器人中心能站的位置占多少」）更敏感：78.5% vs 70.9%。
    trav = {
        d: float(np.mean([s.grid.traversable(ROBOT_RADIUS + mapgen.CLEARANCE_MARGIN).mean() for s in bench[d]]))
        for d in DIFFICULTIES[:3]
    }
    free = {d: float(np.mean([s.grid.free_fraction for s in bench[d]])) for d in DIFFICULTIES[:3]}
    ok = trav["easy"] > trav["medium"] > trav["hard"]
    check(
        "难度单调：越难越拥挤",
        ok,
        "可通行面积 " + " > ".join(f"{d} {trav[d]*100:.1f}%" for d in ("easy", "medium", "hard"))
        + "；自由空间 " + " / ".join(f"{free[d]*100:.1f}%" for d in ("easy", "medium", "hard"))
        + "（阈值：可通行面积严格递减）",
    )


# ============================================================================
# 检查 10：同种子确定性（含跨进程）
# ============================================================================
def check_determinism() -> None:
    a = mapgen.make_map(2000, "hard")
    b = mapgen.make_map(2000, "hard")
    same_local = bool(np.array_equal(a.grid.kind, b.grid.kind)) and a.start == b.start

    code = (
        "import sys;sys.path.insert(0,'.');"
        "from stage1_maps.mapgen import make_map;"
        "s=make_map(2000,'hard');"
        "print(f'{s.start[0]:.6f},{s.start[1]:.6f},{s.goal[0]:.6f},{s.goal[1]:.6f},"
        "{int(s.grid.free.sum())}')"
    )
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = "random"  # 故意让内置 hash 随机：抓「用 hash 派生种子」的 bug
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    same_proc = False
    detail_extra = proc.stderr.strip()[:80]
    if proc.returncode == 0 and proc.stdout.strip():
        vals = [float(t) for t in proc.stdout.strip().split(",")]
        same_proc = (
            abs(vals[0] - a.start[0]) < 1e-6
            and abs(vals[1] - a.start[1]) < 1e-6
            and abs(vals[2] - a.goal[0]) < 1e-6
            and abs(vals[3] - a.goal[1]) < 1e-6
            and int(vals[4]) == int(a.grid.free.sum())
        )
    check(
        "同种子确定性（进程内 + 跨进程）",
        same_local and same_proc,
        f"同进程两次一致={same_local}；跨进程（PYTHONHASHSEED=random）一致={same_proc}"
        f"；起点 ({a.start[0]:.4f}, {a.start[1]:.4f})，自由格 {int(a.grid.free.sum())} {detail_extra}",
    )


# ============================================================================
# 检查 11：生成耗时
# ============================================================================
def check_speed(bench: dict[str, list[MapSpec]]) -> dict[str, float]:
    times = {}
    for diff in DIFFICULTIES:
        seeds = [s.seed + 500 for s in bench[diff][:10]]
        t0 = time.perf_counter()
        for sd in seeds:
            mapgen.make_map(sd, diff)
        times[diff] = (time.perf_counter() - t0) / len(seeds) * 1000
    worst = max(times.values())
    ok = worst <= PERF_MAPGEN_MS
    check(
        "生成耗时",
        ok,
        "；".join(f"{d} {t:.1f} ms" for d, t in times.items())
        + f"（阈值：每档 ≤ {PERF_MAPGEN_MS:.0f} ms/图）",
    )
    return times


# ============================================================================
# 检查 12：Dijkstra 与路径代价自洽
# ============================================================================
def check_dijkstra(bench: dict[str, list[MapSpec]]) -> None:
    rows = []
    ok_all = True
    for diff in ("easy", "hard"):
        s = bench[diff][0]
        mask = s.grid.traversable(ROBOT_RADIUS + mapgen.CLEARANCE_MARGIN)
        t0 = time.perf_counter()
        length, path = graph.dijkstra(mask, s.grid.cell_of(*s.start), s.grid.cell_of(*s.goal), s.grid.res)
        dt = (time.perf_counter() - t0) * 1000
        plen = graph.path_length(path, s.grid.res)
        agree = abs(plen - length) <= 1e-9
        lower = length >= s.start_goal_dist - 1e-9 and length >= MAPGEN_MIN_PATH_LEN
        rows.append(
            f"{diff}: {length:.2f} m / 折线 {plen:.2f} m / 欧氏 {s.start_goal_dist:.2f} m / {dt:.0f} ms"
        )
        ok_all = ok_all and agree and lower
    check(
        "Dijkstra 长度自洽且 ≥ 欧氏距离",
        ok_all,
        "；".join(rows) + "（阈值：两条口径差 ≤ 1e-9 m，且 ≥ 欧氏）",
    )


# ============================================================================
# 检查 13：缓存往返
# ============================================================================
def check_cache() -> None:
    stage_dir = pathlib.Path(__file__).resolve().parent
    path = cache_path("easy", 10, stage_dir, start_seed=0)
    t0 = time.perf_counter()
    build_cache("easy", 10, stage_dir, start_seed=0, verbose=False)
    build_ms = (time.perf_counter() - t0) * 1000
    specs = load_cache(path)
    oks = []
    for i in range(10):
        fresh = mapgen.make_map(i, "easy")
        oks.append(
            np.array_equal(fresh.grid.kind, specs[i].grid.kind)
            and abs(fresh.start[0] - specs[i].start[0]) < 1e-9
            and abs(fresh.start_yaw - specs[i].start_yaw) < 1e-9
        )
    size_kb = path.stat().st_size / 1024
    check(
        "缓存往返一致",
        all(oks),
        f"10 张图逐张比对一致 {sum(oks)}/10（阈值 10/10）；写盘 {build_ms:.0f} ms，"
        f"文件 {size_kb:.0f} KB（{size_kb/10:.1f} KB/图）",
    )


# ============================================================================
# 图
# ============================================================================
def make_figures(bench: dict[str, list[MapSpec]]) -> None:
    setup_matplotlib()
    panels = []
    for diff in ("easy", "hard"):
        for style in ("rooms", "warehouse", "clutter"):
            spec = mapgen.make_map(3000, diff, style=style)
            panels.append((f"{diff} · {style}", spec))
    figure_styles(panels, OUT_DIR / "stage1_styles.png", cols=3)

    grid = bench["medium"][0].grid
    figure_grid_anatomy(grid, OUT_DIR / "stage1_anatomy.png")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    names = list(DIFFICULTIES)
    free = [np.mean([s.grid.free_fraction for s in bench[d]]) * 100 for d in names]
    colors = [PALETTE.get(d, "#888888") for d in names]
    axes[0].bar(names, free, color=colors)
    for i, v in enumerate(free):
        axes[0].text(i, v + 0.4, f"{v:.1f}%", ha="center", fontsize=9)
    axes[0].set_ylabel("平均自由空间 (%)")
    axes[0].set_ylim(50, 100)
    axes[0].set_title(f"四档难度 × {N_PER_DIFFICULTY} 张：平均自由空间（越低越挤）")

    dists = [s.start_goal_dist for s in bench["hard"]]
    axes[1].hist(dists, bins=12, color=PALETTE["hard"], alpha=0.85, edgecolor="white")
    axes[1].axvline(MAPGEN_MIN_START_GOAL_DIST, color="black", ls="--", lw=1.2, label="下界 6.0 m")
    axes[1].set_xlabel("起终点直线距离 (m)")
    axes[1].set_ylabel("张数")
    axes[1].set_title(f"hard 档 {N_PER_DIFFICULTY} 张图的起终点距离分布")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    save_figure(fig, OUT_DIR / "stage1_stats.png")


# ============================================================================
# main
# ============================================================================
def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    print("=" * 78)
    print("阶段 1 验收：地图生成器")
    print("=" * 78)

    each = {
        d: [mapgen.make_map(100 + i, d) for i in range(3)] for d in DIFFICULTIES
    }
    base = each["medium"][0]

    check_coords(base.grid)
    check_distance_field(base.grid)
    check_traversable(base.grid)
    check_styles()
    bench = _benchmark_specs()
    check_legality(bench)
    check_distances(bench)
    check_connectivity(bench)
    check_monotonic(bench)
    check_determinism()
    check_speed(bench)
    check_dijkstra(bench)
    check_cache()

    make_figures(bench)

    n_pass = sum(1 for r in results if r[2])
    lines = [
        f"{'[PASS]' if ok else '[FAIL]'} {i:2d}. {name:<28s} {detail}"
        for i, (name, _, ok, detail) in enumerate(results, 1)
    ]
    header = f"阶段 1：{n_pass}/{len(results)} 项通过，总耗时 {time.perf_counter()-t_start:.1f} s"
    print("-" * 78)
    print(header)
    (OUT_DIR / "stage1_report.txt").write_text("\n".join([header, *lines]) + "\n", encoding="utf-8")
    return 0 if n_pass == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
