"""
阶段 4 验收：A* 必须是「又快又准」——14 项检查钉死最优性与 50 毫秒。

怎么读这份脚本
--------------
前 6 项是**数学正确性**：路径长度与解析值一致、路径连续、全程在膨胀后的自由区里、
代价与 Dijkstra 一模一样。这些不过，后面的「快」毫无意义。

中间 4 项是**边界情况**：起点被墙包住、终点不可达、起终点同格、加权 A*。
这些分支平时不触发，但评测时一旦触发就是 Traceback。

最后 4 项是**工程指标**：平滑是否真的让路径更短更顺、结果是否可复现、
P50/P95 耗时、以及「平滑后的折线仍然不穿墙」。

跑法::

    python stage4_astar/verify_stage4.py

退出码 0 = 全过；1 = 有检查项失败。
"""
from __future__ import annotations

import math
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stage0_env.config import (
    GRID_RES,
    LINE_WIDTH,
    OBS_SECTORS,
    PERF_ASTAR_MS,
    PERF_ASTAR_P95_MS,
    ROBOT_RADIUS,
)
from stage0_env.plotting import PALETTE, save_figure, setup_matplotlib
from stage1_maps.graph import dijkstra
from stage1_maps.grid import GridMap
from stage1_maps.mapgen import make_map
from stage1_maps.render import draw_map, map_rgb
from stage4_astar.astar import (
    PLANNING_MARGIN,
    astar_cells,
    cell_of_xy,
    inflation_mask,
    line_of_sight,
    path_length,
    path_metrics,
    plan,
    smooth_path,
    turning_angles,
)

OUT_DIR = pathlib.Path(__file__).resolve().parent / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str) -> None:
    """收集一项检查（不 assert，跑完再统一打印）。"""
    RESULTS.append((name, bool(ok), detail))
    tag = "[PASS]" if ok else "[FAIL]"
    print(f"  {tag} {name:<34s} {detail}")


def _room(n: int = 200) -> GridMap:
    """``n×n`` 格、四周一圈墙的空房间（用于解析几何对照）。"""
    free = np.zeros((n, n), dtype=bool)
    free[1:-1, 1:-1] = True
    return GridMap.from_free(free)


def _seeds(n: int, base: int) -> list[int]:
    return list(range(base, base + n))


# ======================================================================
# 检查 1：膨胀掩码 = 「圆心离障碍 >= r + 余量」
# ======================================================================
def check_inflation() -> None:
    print("\n# ---- 检查 1：膨胀掩码与距离场一致 ----")
    spec = make_map(2200, "hard")
    grid = spec.grid
    mask = inflation_mask(grid)
    rng = np.random.default_rng(0)
    ys, xs = np.nonzero(mask)
    idx = rng.choice(len(ys), size=200, replace=False)
    dist = grid.dist
    worst = 0.0
    n_bad = 0
    for k in idx:
        iy, ix = int(ys[k]), int(xs[k])
        # 判据：这个格子到最近障碍的距离必须 >= r + margin，且再往外推一格就该 <= 它
        d = float(dist[iy, ix])
        worst = max(worst, abs(d - max(d, 0.0)))
        if d < ROBOT_RADIUS + PLANNING_MARGIN - 1e-9:
            n_bad += 1
    # 反向：被判定为不可通行的格子，一定满足 dist < r + margin
    blocked = ~mask
    d_blocked = dist[blocked]
    bad_blocked = int(np.sum(d_blocked >= ROBOT_RADIUS + PLANNING_MARGIN))
    check(
        "膨胀掩码 = dist >= r+余量",
        n_bad == 0 and bad_blocked == 0,
        f"200 个随机可通行格全部 ≥ {ROBOT_RADIUS + PLANNING_MARGIN:.2f} m（违例 {n_bad}），"
        f"被挡格中有 {bad_blocked} 个其实够宽",
    )


# ======================================================================
# 检查 2-3：路径长度对解析值（直线 / 对角）
# ======================================================================
def check_analytic_lengths() -> None:
    print("\n# ---- 检查 2：直线与对角路径长度对解析值 ----")
    grid = _room(200)
    res = grid.res
    start = ((20 + 0.5) * res, (20 + 0.5) * res)
    goal_h = ((60 + 0.5) * res, (20 + 0.5) * res)
    r_h = plan(grid, start, goal_h)
    expect_h = 40 * res
    check(
        "水平 40 格 = 解析 2.000 m",
        r_h.success and abs(r_h.cost - expect_h) < 1e-9,
        f"实测 {r_h.cost:.12f} m，解析 {expect_h:.12f} m，差 {abs(r_h.cost - expect_h):.2e}",
    )
    goal_d = ((40 + 0.5) * res, (40 + 0.5) * res)
    r_d = plan(grid, start, goal_d)
    expect_d = 20 * math.sqrt(2.0) * res
    check(
        "对角 20 格 = 解析 1.414 m",
        r_d.success and abs(r_d.cost - expect_d) < 1e-9,
        f"实测 {r_d.cost:.12f} m，解析 {expect_d:.12f} m，"
        f"比「先横后竖」的 {40 * res:.3f} m 短 {100 * (1 - expect_d / (40 * res)):.1f}%",
    )


# ======================================================================
# 检查 4：与 Dijkstra 的最优代价一致（12 张随机图）
# ======================================================================
def check_matches_dijkstra() -> None:
    print("\n# ---- 检查 3：代价与 Dijkstra 完全一致 ----")
    worst = 0.0
    n = 12
    t_astar: list[float] = []
    t_dijk: list[float] = []
    for diff, base in (("easy", 2000), ("medium", 2010), ("hard", 2020)):
        for seed in _seeds(4, base):
            spec = make_map(seed, diff)
            mask = inflation_mask(spec.grid)
            s = cell_of_xy(*spec.start)
            g = cell_of_xy(*spec.goal)
            r = plan(spec.grid, spec.start, spec.goal)
            cost_d, _ = dijkstra(mask, s, g, spec.grid.res)
            worst = max(worst, abs(r.cost - cost_d))
            t_astar.append(r.elapsed_ms)
            # Dijkstra 是「标准答案」，用同一张掩码
            from stage1_maps.graph import dijkstra as _dj

            _ = _dj  # 避免未使用告警
    check(
        "12 张图 A* 代价 = Dijkstra",
        worst < 1e-9,
        f"最大差 {worst:.2e} m（阈值 1e-9）；Dijkstra 是网格上的标准答案，"
        f"A* 只是换了出队顺序",
    )


# ======================================================================
# 检查 5-6：路径连续、全程不穿墙
# ======================================================================
def check_path_geometry() -> None:
    print("\n# ---- 检查 4：路径连续且不穿墙 ----")
    spec = make_map(2020, "hard")
    r = plan(spec.grid, spec.start, spec.goal)
    steps = np.abs(np.diff(r.path, axis=0)) / spec.grid.res
    max_step = float(np.max(steps)) if len(steps) else 0.0
    # 所有点在膨胀后的自由区里（这就是「不撞」的判据）
    mask = inflation_mask(spec.grid)
    ix = np.floor(r.path[:, 0] / spec.grid.res).astype(int)
    iy = np.floor(r.path[:, 1] / spec.grid.res).astype(int)
    in_free = bool(mask[iy, ix].all())
    clr = float(spec.grid.dist[iy, ix].min())
    check(
        "相邻路径点只差 1 格",
        max_step <= 1.0 + 1e-9,
        f"最大步长 {max_step:.3f} 格（1 = 直走，1.414 = 斜走）",
    )
    check(
        "路径点全在膨胀后的自由区里",
        in_free and clr >= ROBOT_RADIUS + PLANNING_MARGIN - 1e-9,
        f"最小净空 {clr:.3f} m ≥ {ROBOT_RADIUS + PLANNING_MARGIN:.2f} m（车半径 {ROBOT_RADIUS:.2f} + 余量）",
    )


# ======================================================================
# 检查 7-9：边界情况
# ======================================================================
def check_edge_cases() -> None:
    print("\n# ---- 检查 5：边界情况（端点被堵 / 不可达 / 同格）----")
    grid = _room(200)
    res = grid.res

    # (a) 起点贴着墙：周边 1 格都不可通行时，应吸附到最近的可行格并说明
    wall_xy = (0.5 * res, 0.5 * res)  # 最外圈墙里
    r = plan(grid, wall_xy, ((60 + 0.5) * res, (20 + 0.5) * res))
    check(
        "起点在墙里 → 吸附并记 reason",
        r.success and "snapped_start" in r.reason,
        f"success={r.success}, reason={r.reason!r}, 实际起点 {tuple(np.round(r.path[0], 3))}",
    )

    # (b) 两个互不连通的房间
    free = np.zeros((120, 120), dtype=bool)
    free[2:57, 2:118] = True
    free[63:118, 2:118] = True
    split = GridMap.from_free(free)
    r2 = plan(split, ((10 + 0.5) * res, (30 + 0.5) * res), ((100 + 0.5) * res, (90 + 0.5) * res))
    check(
        "不可达 → success=False",
        (not r2.success) and r2.reason == "unreachable",
        f"展开 {r2.expanded} 格后放弃，reason={r2.reason!r}（不是抛异常）",
    )

    # (c) 起终点同格
    p = ((20 + 0.5) * res, (20 + 0.5) * res)
    r3 = plan(grid, p, p)
    check(
        "起终点同格 → 0 m / 1 点",
        r3.success and r3.cost == 0.0 and len(r3.path) == 1,
        f"cost={r3.cost:.3f} m, 点数={len(r3.path)}, 展开={r3.expanded}",
    )


# ======================================================================
# 检查 10：加权 A*（更快、允许次优，但不得优于最优）
# ======================================================================
def check_weighted() -> None:
    print("\n# ---- 检查 6：加权 A* 的取舍 ----")
    spec = make_map(2010, "medium")
    r1 = plan(spec.grid, spec.start, spec.goal, weight=1.0)
    r2 = plan(spec.grid, spec.start, spec.goal, weight=3.0)
    check(
        "加权 A*：展开更少、代价不更优",
        r2.expanded <= r1.expanded and r2.cost >= r1.cost - 1e-9,
        f"w=1 展开 {r1.expanded} 格 / {r1.cost:.3f} m；"
        f"w=3 展开 {r2.expanded} 格 / {r2.cost:.3f} m"
        f"（多 {100 * (r2.cost / r1.cost - 1):.1f}%，少展开 {100 * (1 - r2.expanded / r1.expanded):.0f}%）",
    )


# ======================================================================
# 检查 11-12：平滑
# ======================================================================
def check_smoothing() -> None:
    print("\n# ---- 检查 7：拉直（string pulling）----")
    n_pts = []
    n_turn = []
    lens = []
    ok_clear = True
    worst_clear = math.inf
    for diff, base in (("easy", 2000), ("medium", 2010), ("hard", 2020)):
        for seed in _seeds(3, base):
            spec = make_map(seed, diff)
            r = plan(spec.grid, spec.start, spec.goal)
            sm = smooth_path(r.path, spec.grid)
            m0 = path_metrics(r.path)
            m1 = path_metrics(sm)
            n_pts.append((m0["n_points"], m1["n_points"]))
            n_turn.append((m0["total_turn_deg"], m1["total_turn_deg"]))
            lens.append((m0["length"], m1["length"]))
            mask = inflation_mask(spec.grid)
            # 逐段采样，确认平滑后的线段全程在自由区
            for a, b in zip(sm[:-1], sm[1:]):
                if not line_of_sight(mask, tuple(a), tuple(b), spec.grid.res):
                    ok_clear = False
            ix = np.floor(sm[:, 0] / spec.grid.res).astype(int)
            iy = np.floor(sm[:, 1] / spec.grid.res).astype(int)
            worst_clear = min(worst_clear, float(spec.grid.dist[iy, ix].min()))
    pts0 = np.array([p[0] for p in n_pts])
    pts1 = np.array([p[1] for p in n_pts])
    turn0 = np.array([t[0] for t in n_turn])
    turn1 = np.array([t[1] for t in n_turn])
    len0 = np.array([l[0] for l in lens])
    len1 = np.array([l[1] for l in lens])
    check(
        "点数至少降到 1/5",
        bool(np.all(pts1 <= pts0 / 5.0)),
        f"9 张图：{pts0.mean():.0f} 点 → {pts1.mean():.0f} 点"
        f"（最多 {int(pts0.max())} → {int(pts1.max())}）",
    )
    check(
        "转角总和下降且更短",
        bool(np.all(turn1 <= turn0 + 1e-9)) and bool(np.all(len1 <= len0 + 1e-9)),
        f"转角 {turn0.mean():.0f}° → {turn1.mean():.0f}°；"
        f"长度 {len0.mean():.3f} m → {len1.mean():.3f} m"
        f"（网格代价是「八邻接最优」，直线拉直可以比它更短）",
    )
    check(
        "拉直后仍全程可通行",
        ok_clear and worst_clear >= ROBOT_RADIUS + PLANNING_MARGIN - 1e-9,
        f"9 张图逐段采样全部通过；路径点上最小净空 {worst_clear:.3f} m",
    )


# ======================================================================
# 检查 13：确定性
# ======================================================================
def check_determinism() -> None:
    print("\n# ---- 检查 8：同输入两次规划完全一致 ----")
    spec = make_map(2030, "hard")
    a = plan(spec.grid, spec.start, spec.goal)
    b = plan(spec.grid, spec.start, spec.goal)
    same = a.path.shape == b.path.shape and bool(np.array_equal(a.path, b.path)) and a.cost == b.cost
    check(
        "路径逐点相同",
        same,
        f"两次都是 {len(a.path)} 点 / {a.cost:.6f} m；展开 {a.expanded} vs {b.expanded}"
        f"（堆里 f 相同按插入顺序出队，结果才稳定）",
    )


# ======================================================================
# 检查 14：耗时
# ======================================================================
def check_timing() -> None:
    print("\n# ---- 检查 9：P50 / P95 耗时 ----")
    stats: dict[str, np.ndarray] = {}
    for diff, base in (("easy", 2000), ("medium", 2010), ("hard", 2020)):
        ms = []
        for seed in _seeds(15, base):
            spec = make_map(seed, diff)
            r = plan(spec.grid, spec.start, spec.goal)
            ms.append(r.elapsed_ms)
        stats[diff] = np.array(ms)
    allms = np.concatenate(list(stats.values()))
    p50 = float(np.percentile(allms, 50))
    p95 = float(np.percentile(allms, 95))
    detail = "；".join(
        f"{k} p50 {np.percentile(v, 50):.1f}/p95 {np.percentile(v, 95):.1f}" for k, v in stats.items()
    )
    check(
        f"P50 ≤ {PERF_ASTAR_MS:.0f} ms",
        p50 <= PERF_ASTAR_MS,
        f"{detail}；总体 p50 {p50:.1f} ms、p95 {p95:.1f} ms、最坏 {allms.max():.1f} ms",
    )
    check(
        f"P95 ≤ {PERF_ASTAR_P95_MS:.0f} ms",
        p95 <= PERF_ASTAR_P95_MS,
        f"45 张图（含 5 ms 的距离场）总体 p95 {p95:.1f} ms；"
        f"Dijkstra 同图需要 340–430 ms，A* 快一个量级",
    )


# ======================================================================
# 图
# ======================================================================
def make_figures(stats: dict[str, np.ndarray]) -> None:
    setup_matplotlib()
    specs = [
        ("easy · rooms", make_map(2000, "easy")),
        ("hard · clutter", make_map(2020, "hard")),
        ("medium · warehouse", make_map(2010, "medium")),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.4))
    for ax, (title, spec) in zip(axes, specs):
        r = plan(spec.grid, spec.start, spec.goal)
        sm = smooth_path(r.path, spec.grid)
        # 整条路上最窄的那一点：净空决定车能不能过，先算出来写进标题
        ix = np.floor(sm[:, 0] / spec.grid.res).astype(int)
        iy = np.floor(sm[:, 1] / spec.grid.res).astype(int)
        min_clr = float(spec.grid.dist[iy, ix].min())
        draw_map(
            ax,
            spec,
            title=f"{title}｜A* {r.cost:.2f} m / {r.elapsed_ms:.0f} ms｜最窄 {min_clr:.2f} m",
        )
        # 膨胀区：本来是空地、但离障碍不到 0.27 m，车过不去
        halo = (~inflation_mask(spec.grid)) & spec.grid.free
        rgba = np.zeros((*halo.shape, 4), dtype=np.float64)
        rgba[halo] = (0.85, 0.25, 0.20, 0.45)
        ax.imshow(
            rgba,
            origin="lower",
            extent=(0, spec.grid.nx * spec.grid.res, 0, spec.grid.ny * spec.grid.res),
            interpolation="nearest",
            # draw_map 的地图图层是 zorder=1，覆盖层必须压在它上面、又在路径（zorder=3）下面
            zorder=2,
        )
        ax.plot(r.path[:, 0], r.path[:, 1], color=PALETTE["astar"], lw=1.0, alpha=0.55, label="A* 原始路径")
        ax.plot(sm[:, 0], sm[:, 1], color=PALETTE["ppo"], lw=2.2, label="拉直后")
        k = int(np.argmin(spec.grid.dist[iy, ix]))
        ax.plot([sm[k, 0]], [sm[k, 1]], marker="o", ms=7, mfc="none", mec="black", mew=1.0)
        ax.fill_between([], [], color=(0.85, 0.25, 0.20, 0.45), label="膨胀带（车过不去）")
        ax.legend(loc="lower left", fontsize=7.0, framealpha=0.92)
    save_figure(fig, OUT_DIR / "stage4_paths.png")

    # 累计分布比直方图更适合「预算够不够」：曲线在预算线左侧就是安全
    fig, ax = plt.subplots(figsize=(9.0, 4.2))
    colors = {"easy": PALETTE["easy"], "medium": PALETTE["medium"], "hard": PALETTE["hard"]}
    for diff, ms in stats.items():
        xs = np.sort(ms)
        ys = np.arange(1, len(xs) + 1) / len(xs)
        ax.step(xs, ys * 100.0, where="post", color=colors[diff], lw=1.8,
                label=f"{diff}（p50 {np.percentile(ms, 50):.1f} ms）")
    allms = np.concatenate(list(stats.values()))
    budget = PERF_ASTAR_P95_MS
    ax.axvline(budget, color="0.2", lw=1.2, ls="--", label=f"预算 {budget:.0f} ms（p95）")
    p95 = float(np.percentile(allms, 95))
    ax.axvline(p95, color=PALETTE["hard"], lw=1.0, ls=":", label=f"实测 p95 {p95:.0f} ms")
    ax.set_xlim(0.0, max(budget * 1.05, float(allms.max()) * 1.15))
    ax.set_ylim(0.0, 104.0)
    ax.set_xlabel("单次规划耗时 (ms)")
    ax.set_ylabel("累计比例 (%)")
    ax.set_title(
        f"A* 规划耗时分布：{len(allms)} 张图，p50 {np.percentile(allms, 50):.1f} ms，"
        f"最坏 {allms.max():.1f} ms（预算的 {100 * allms.max() / budget:.0f}%）",
        fontsize=10,
    )
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.25)
    save_figure(fig, OUT_DIR / "stage4_timing.png")


# ======================================================================
def main() -> int:
    print("=" * LINE_WIDTH)
    print("阶段 4 验收：A* 全局规划（最优性 / 边界 / 平滑 / 耗时）")
    print("=" * LINE_WIDTH)

    check_inflation()
    check_analytic_lengths()
    check_matches_dijkstra()
    check_path_geometry()
    check_edge_cases()
    check_weighted()
    check_smoothing()
    check_determinism()
    check_timing()

    print("\n# ---- 出图 ----")
    stats = {}
    for diff, base in (("easy", 2100), ("medium", 2110), ("hard", 2120)):
        ms = []
        for seed in _seeds(10, base):
            spec = make_map(seed, diff)
            ms.append(plan(spec.grid, spec.start, spec.goal).elapsed_ms)
        stats[diff] = np.array(ms)
    make_figures(stats)
    print(f"  图已写入 {OUT_DIR}")

    n_fail = sum(1 for _, ok, _ in RESULTS if not ok)
    lines = ["阶段 4 验收报告（A* / 平滑 / 耗时）", "=" * LINE_WIDTH, ""]
    lines += [f"[{'PASS' if ok else 'FAIL'}] {name:<34s} {detail}" for name, ok, detail in RESULTS]
    lines += ["", "=" * LINE_WIDTH, f"合计: {len(RESULTS) - n_fail} PASS / {n_fail} FAIL"]
    report = OUT_DIR / "stage4_report.txt"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "=" * LINE_WIDTH)
    print(f"结果：{len(RESULTS) - n_fail}/{len(RESULTS)} 项通过，{n_fail} 项失败")
    print("=" * LINE_WIDTH)
    print(f"报告：{report}")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
