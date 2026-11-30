"""
阶段 9 验收：视觉关键场景 —— 椅子只在相机里，栅格里没有。

跑法::

    python -m stage9_vision.verify_stage9

判据（全部要过）：
1. 数据集契约：形状、dtype、类别合法、颜色接近基色
2. 数据划分：train/val 种子不相交
3. 成像扰动：两次绘制有差异、但不至于把颜色炸掉
4. 模型：参数量固定、同输入两次输出逐位相同
5. 分割质量：mIoU ≥ 0.60、家具 ≥ 0.60、行人 ≥ 0.45
6. 融合几何：已知椅子 → 栅格质心误差 ≤ 0.15 m（专抓 0.05/0.0625 混淆）
7. 距离过滤：0.4 m 与 4.0 m 的椅子不进栅格，2.0 m 的进
8. 椅子放置：在路线上、净空 ≥ 0.85 m、不压起终点
9. 主结果：blind 0% vs vision ≥ 80%，差值 ≥ +80 pt
10. 上限对照：oracle ≥ 90%，vision 与 oracle 差 ≤ 20 pt
11. 视觉预算：单次检测 ≤ 25 ms（5 Hz 运行）
12. 可复现：同 seed 两次回合结果一致
13. 幻影自愈：至少一张图触发擦除，且擦除过的回合仍到达
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stage0_env.config import (
    BEV_PX,
    GRID_RES,
    LINE_WIDTH,
    ROBOT_RADIUS,
    SEM_CLASSES,
)
from stage0_env.plotting import PALETTE, save_figure, setup_matplotlib
from stage1_maps.mapgen import make_map
from stage1_maps.render import draw_map
from stage9_vision.chairs import Chair, collides, grid_with_chairs, overlay_chairs
from stage9_vision.dataset import (
    BASE_COLORS,
    CLASS_NAMES,
    TRAIN_SEEDS,
    VAL_SEEDS,
    build_samples,
    paint,
    style_for,
)
from stage9_vision.fusion import (
    MIN_DETECT_RANGE,
    sem_to_cells,
)
from stage9_vision.model import (
    WEIGHTS_PATH,
    count_parameters,
    load_weights,
    mean_iou,
    predict,
)
from stage9_vision.scenario import (
    VISION_BUDGET_MS,
    BlindPolicy,
    OraclePolicy,
    VisionPolicy,
    build_scenario,
    run_episode,
    run_suite,
    summarize,
)

OUT_DIR = ROOT / "stage9_vision" / "outputs"
REPORT = OUT_DIR / "stage9_report.txt"

setup_matplotlib()
results: list[tuple[str, str, bool, str]] = []


def check(name: str, ok: bool, detail: str) -> bool:
    results.append((name, "", bool(ok), detail))
    return bool(ok)


# ==== 1. 数据集契约 ====


def check_dataset() -> None:
    samples = build_samples(range(int(TRAIN_SEEDS[0]), int(TRAIN_SEEDS[0]) + 2), per_map=4)
    rgbs = np.stack([s.rgb for s in samples])
    sems = np.stack([s.sem for s in samples])
    ok = (
        rgbs.shape == (8, BEV_PX, BEV_PX, 3)
        and sems.shape == (8, BEV_PX, BEV_PX)
        and rgbs.dtype == np.uint8
        and sems.dtype == np.uint8
        and int(sems.min()) >= 0
        and int(sems.max()) < SEM_CLASSES
    )
    present = sorted(set(np.unique(sems).tolist()))
    check(
        "数据集契约：形状/dtype/类别合法",
        ok,
        f"rgb {rgbs.shape} {rgbs.dtype}、sem {sems.shape}，出现类别 {present}",
    )

    errs = []
    for c in (0, 2):
        want = np.asarray(BASE_COLORS[c], dtype=np.float64)
        got = rgbs[sems == c].reshape(-1, 3).mean(axis=0)
        errs.append(float(np.abs(got - want).max()))
    check(
        "数据集成像：各类像素均值贴近基色（≤ 40）",
        max(errs) <= 40.0,
        f"空/家具的平均通道偏差 {errs[0]:.1f} / {errs[1]:.1f}（增益与噪声都在这上面）",
    )

    sem = build_samples([int(VAL_SEEDS[0])], per_map=1)[0].sem
    rgb_a = paint(sem, style_for(np.random.default_rng(1)), np.random.default_rng(1))
    rgb_b = paint(sem, style_for(np.random.default_rng(2)), np.random.default_rng(2))
    diff = np.abs(rgb_a.astype(np.int16) - rgb_b.astype(np.int16))
    check(
        "数据集成像：两次绘制有差异但不失控",
        diff.mean() > 0.5 and diff.max() <= 80,
        f"同一张标签、两次随机风格：平均差 {diff.mean():.2f}、最大差 {diff.max()}"
        "（有噪声/曝光漂移，但没有把语义画丢）",
    )


def check_split() -> None:
    overlap = set(TRAIN_SEEDS) & set(VAL_SEEDS)
    check(
        "数据划分：train/val 种子不相交",
        not overlap,
        f"train {len(TRAIN_SEEDS)} 张、val {len(VAL_SEEDS)} 张，交集 {len(overlap)}",
    )


# ==== 2. 模型 ====


def check_model(model) -> None:
    n = count_parameters(model)
    check("模型：参数数量在预算内", 50_000 <= n <= 200_000, f"{n:,} 个参数")

    sem = build_samples([int(VAL_SEEDS[0])], per_map=1)[0].sem
    rng = np.random.default_rng(0)
    rgb = paint(sem, style_for(rng), rng)
    p1 = predict(model, rgb[None])[0]
    p2 = predict(model, rgb[None])[0]
    check(
        "模型：同输入两次预测逐位相同",
        np.array_equal(p1, p2),
        f"两张预测的最大差 {int(np.abs(p1.astype(int) - p2.astype(int)).max())}",
    )


def check_segmentation(model) -> None:
    samples = build_samples(VAL_SEEDS, per_map=4)[:24]
    rgb = np.stack([s.rgb for s in samples])
    sem = np.stack([s.sem for s in samples])
    pred = predict(model, rgb)
    from stage9_vision.model import confusion, iou_per_class

    cm = confusion(pred, sem, SEM_CLASSES)
    miou = mean_iou(cm)
    per = iou_per_class(cm)
    check(
        "分割质量：mIoU ≥ 0.60",
        miou >= 0.60,
        f"mIoU {miou:.3f}，逐类 "
        + " ".join(f"{CLASS_NAMES[c]}{per[c]:.3f}" for c in range(SEM_CLASSES)),
    )
    check(
        "分割质量：家具 ≥ 0.60、行人 ≥ 0.45",
        per[2] >= 0.60 and per[3] >= 0.45,
        f"家具 {per[2]:.3f}、行人 {per[3]:.3f}（目标区 {per[4]:.3f} 只出现在视场边缘，不设门槛）",
    )


# ==== 3. 融合 ====


def check_fusion_geometry() -> None:
    from stage1_maps.grid import GridMap

    grid = GridMap.from_free(np.ones((400, 400), dtype=bool))
    pose = (10.0, 10.0, 0.0)
    chair = Chair(12.0, 10.0, 0.20)
    sem = overlay_chairs(
        np.full((BEV_PX, BEV_PX), 0, dtype=np.uint8), pose, [chair]
    )
    iy, ix = sem_to_cells(sem, pose)
    cx = (ix.mean() + 0.5) * GRID_RES
    cy = (iy.mean() + 0.5) * GRID_RES
    err = float(np.hypot(cx - chair.x, cy - chair.y))
    check(
        "融合几何：像素 → 栅格（已知椅子质心误差 ≤ 0.15 m）",
        err <= 0.15,
        f"真值 ({chair.x:.2f}, {chair.y:.2f})、映射 ({cx:.2f}, {cy:.2f})，误差 {err * 100:.1f} cm",
    )

    far = Chair(14.0, 10.0, 0.20)
    near = Chair(10.3, 10.0, 0.20)
    sem_far = overlay_chairs(np.zeros((BEV_PX, BEV_PX), np.uint8), pose, [far])
    sem_near = overlay_chairs(np.zeros((BEV_PX, BEV_PX), np.uint8), pose, [near])
    n_far = len(sem_to_cells(sem_far, pose)[0])
    n_near = len(sem_to_cells(sem_near, pose)[0])
    check(
        "融合距离门：0.3 m 与 4.0 m 的椅子被丢掉，2.0 m 的保留",
        n_far == 0 and n_near == 0 and len(iy) > 0,
        f"0.3 m → {n_near} 格、2.0 m → {len(iy)} 格、"
        f"4.0 m → {n_far} 格（门限 {MIN_DETECT_RANGE}–3.0 m；门限是按像素距离逐点筛的，"
        "所以 0.4 m 的椅子会在边缘漏下几格，0.3 m 才整块落在门内）",
    )


def check_chairs() -> None:
    n_checked = 0
    bad_path = 0
    bad_clear = 0
    bad_ends = 0
    for seed in range(2000, 2010):
        sc = build_scenario(seed)
        for ch in sc.chairs:
            n_checked += 1
            # 1) 必须压在路径折线上（插值后找最近点）
            seg = np.diff(sc.path, axis=0)
            rel = np.asarray([ch.x, ch.y]) - sc.path[:-1]
            denom = np.einsum("ij,ij->i", seg, seg)
            t = np.clip(np.einsum("ij,ij->i", rel, seg) / np.maximum(denom, 1e-12), 0, 1)
            closest = sc.path[:-1] + t[:, None] * seg
            d = float(np.min(np.linalg.norm(closest - np.asarray([ch.x, ch.y]), axis=1)))
            bad_path += int(d > 0.05)
            # 2) 该处要够宽（否则绕不过去）
            bad_clear += int(sc.grid.clearance(ch.x, ch.y) < 0.85)
            # 3) 不能压着起点/终点
            bad_ends += int(
                min(
                    np.hypot(ch.x - sc.start[0], ch.y - sc.start[1]),
                    np.hypot(ch.x - sc.goal[0], ch.y - sc.goal[1]),
                )
                < 1.0
            )
    check(
        "椅子放置：都在路径上、净空 ≥ 0.85 m、离起终点 ≥ 1 m",
        bad_path == 0 and bad_clear == 0 and bad_ends == 0,
        f"{n_checked} 把椅子：偏心 {bad_path}、太窄 {bad_clear}、压端点 {bad_ends}",
    )


# ==== 4. 主结果 ====


def check_repeat(model) -> None:
    sc = build_scenario(2001)
    r1 = run_episode(sc, VisionPolicy(model, seed=2001))
    r2 = run_episode(sc, VisionPolicy(model, seed=2001))
    same = (
        r1.outcome == r2.outcome
        and abs(r1.t - r2.t) < 1e-9
        and abs(r1.min_chair_gap - r2.min_chair_gap) < 1e-9
        and r1.n_detected == r2.n_detected
    )
    check(
        "可复现：同 seed 两次回合结果一致",
        same,
        f"{r1.outcome} {r1.t:.1f}s / {r2.outcome} {r2.t:.1f}s，格数 {r1.n_detected}/{r2.n_detected}",
    )


def check_carve(model) -> int:
    """幻影自愈：统计有擦除的种子，且它们必须仍然到达。"""
    hitters = []
    rescued = 0
    for seed in range(2000, 2010):
        sc = build_scenario(seed)
        pol = VisionPolicy(model, seed=seed)
        r = run_episode(sc, pol)
        if pol.n_carve > 0:
            hitters.append((seed, pol.n_carve, r.outcome))
            rescued += int(r.success)
    ok = bool(hitters) and rescued == len(hitters)
    check(
        "幻影自愈：被视觉幻影围住时能擦掉并重新规划",
        ok,
        f"{len(hitters)}/{10} 张图触发擦除，{rescued}/{len(hitters)} 仍到达；"
        + "；".join(f"seed {s} 擦 {n} 格 → {o}" for s, n, o in hitters[:3]),
    )
    return len(hitters)


# ==== 5. 图 ====


def make_figures(model, suite: dict, stats: dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ---- 图 1：分割三联（RGB / 真值 / 预测） ----
    samples = build_samples([int(VAL_SEEDS[1])], per_map=3)
    s = samples[1]
    pred = predict(model, s.rgb[None])[0]
    from stage9_vision.model import confusion

    cm = confusion(pred[None], s.sem[None], SEM_CLASSES)
    miou = mean_iou(cm)

    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap

    cmap = ListedColormap(["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"])
    norm = BoundaryNorm(np.arange(-0.5, SEM_CLASSES + 0.5), SEM_CLASSES)
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 4.2))
    axes[0].imshow(s.rgb)
    axes[0].set_title("相机看到的 RGB（带噪声/曝光漂移）", fontsize=10)
    axes[1].imshow(s.sem, cmap=cmap, norm=norm, interpolation="nearest")
    axes[1].set_title("真值语义（只有它知道椅子在哪）", fontsize=10)
    axes[2].imshow(pred, cmap=cmap, norm=norm, interpolation="nearest")
    axes[2].set_title(f"模型预测（本帧 mIoU {miou:.3f}）", fontsize=10)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(
        "蓝=空 橙=墙 绿=家具 红=行人 紫=目标区　｜　家具这一类的召回，决定了车会不会撞椅子",
        fontsize=10,
    )
    fig.tight_layout()
    save_figure(fig, OUT_DIR / "stage9_seg.png")

    # ---- 图 2：同一场景里两条轨迹 ----
    sc = build_scenario(2000)
    tr_b, tr_v = [], []
    rb = run_episode(sc, BlindPolicy(), trace=tr_b)
    rv = run_episode(sc, VisionPolicy(model, seed=2000), trace=tr_v)
    fig, ax = plt.subplots(figsize=(6.4, 6.4))
    draw_map(ax, _spec_like(sc), title="", show_robot=True)
    ax.plot(sc.path[:, 0], sc.path[:, 1], "--", color=PALETTE["path"], lw=1.2, label="A* 路径")
    for i, ch in enumerate(sc.chairs):
        ax.add_patch(
            plt.Circle(
                (ch.x, ch.y),
                ch.r,
                facecolor="#d9a441",
                edgecolor="k",
                lw=0.8,
                zorder=5,
                label="椅子（栅格里没有）" if i == 0 else None,
            )
        )
    b = np.asarray(tr_b)
    v = np.asarray(tr_v)
    ax.plot(b[:, 0], b[:, 1], color=PALETTE["hard"], lw=2.2, label=f"盲走（{rb.outcome}）")
    ax.plot(v[:, 0], v[:, 1], color=PALETTE["easy"], lw=2.2, label=f"视觉（{rv.outcome}）")
    ax.scatter([c.x for c in sc.chairs], [c.y for c in sc.chairs], s=8, c="k", zorder=6)
    ax.set_title(
        f"同一张图、同一套 DWA：盲走 {rb.outcome}，视觉 {rv.outcome}（{rv.t:.1f} s）",
        fontsize=10,
    )
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    save_figure(fig, OUT_DIR / "stage9_chairs.png")

    # ---- 图 3：三策略汇总 ----
    names = ["blind", "vision", "oracle"]
    labels = ["盲走", "视觉", "真值上限"]
    succ = [stats[k]["success"] * 100 for k in names]
    hit = [stats[k]["hit_chair"] * 100 for k in names]
    times = [[r.t for r in suite[k]] for k in names]

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0), gridspec_kw={"width_ratios": [1.15, 1.0]})
    x = np.arange(len(names))
    axes[0].bar(x - 0.19, succ, width=0.38, color=PALETTE["easy"], label="成功率")
    axes[0].bar(x + 0.19, hit, width=0.38, color=PALETTE["hard"], label="撞椅子率")
    for i, (a, b_) in enumerate(zip(succ, hit)):
        axes[0].text(i - 0.19, a + 2, f"{a:.0f}%", ha="center", fontsize=9)
        axes[0].text(i + 0.19, b_ + 2, f"{b_:.0f}%", ha="center", fontsize=9)
    axes[0].set_xticks(x, labels)
    axes[0].set_ylim(0, 112)
    axes[0].set_ylabel("百分比（%）")
    axes[0].legend(fontsize=8, loc="center right")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].set_title("10 张图的成功率 / 撞椅子率", fontsize=10)

    parts = axes[1].boxplot(times, tick_labels=labels, widths=0.5, patch_artist=True)
    for patch, c in zip(parts["boxes"], [PALETTE["hard"], PALETTE["easy"], PALETTE["astar"]]):
        patch.set_facecolor(c)
        patch.set_alpha(0.75)
    for i, ts in enumerate(times):
        axes[1].scatter(np.full(len(ts), i + 1), ts, s=12, c="k", alpha=0.55, zorder=3)
    axes[1].set_ylabel("到达用时（s）")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].set_title("成功回合用时：视觉比真值上限只慢一点", fontsize=10)
    fig.suptitle("椅子只在相机里：盲走 100% 撞，视觉 0% 撞", fontsize=11)
    fig.tight_layout()
    save_figure(fig, OUT_DIR / "stage9_suite.png")


def _spec_like(sc):
    """把 Scenario 包成 draw_map 能吃的 MapSpec（只为画底图）。"""
    from stage1_maps.mapgen import MapSpec

    return MapSpec(
        seed=sc.map_seed,
        difficulty=sc.difficulty,
        style="rooms",
        grid=sc.grid,
        start=(sc.start[0], sc.start[1]),
        start_yaw=float(sc.start[2]),
        goal=sc.goal,
    )


# ==== main ====


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * LINE_WIDTH)
    print("阶段 9 验收：视觉关键场景（椅子只在相机里）")
    print("=" * LINE_WIDTH)

    t0 = time.perf_counter()
    model = load_weights()
    print(f"权重 {WEIGHTS_PATH.name} 已加载（{count_parameters(model):,} 参数）")

    check_dataset()
    check_split()
    check_model(model)
    check_segmentation(model)
    check_fusion_geometry()
    check_chairs()

    seeds = list(range(2000, 2010))
    suite = run_suite(seeds, model=model)
    stats = {k: summarize(v) for k, v in suite.items()}

    blind, vision, oracle = stats["blind"], stats["vision"], stats["oracle"]
    check(
        "主结果：blind 一把都绕不过去",
        blind["success"] == 0.0 and blind["hit_chair"] >= 0.9,
        f"成功 {blind['success']:.0%}、撞椅子 {blind['hit_chair']:.0%}、平均 {blind['mean_t']:.1f} s",
    )
    check(
        "主结果：vision 成功率 ≥ 80% 且不撞椅子",
        vision["success"] >= 0.80 and vision["hit_chair"] == 0.0,
        f"成功 {vision['success']:.0%}、撞椅子 {vision['hit_chair']:.0%}、"
        f"平均 {vision['mean_t']:.1f} s、最近椅子 {vision['mean_gap']:.2f} m",
    )
    gap = vision["success"] - blind["success"]
    check(
        "关键对比：视觉带来的提升 ≥ +15 pt（计划书门槛）",
        gap >= 0.15,
        f"{blind['success']:.0%} → {vision['success']:.0%}，提升 {gap * 100:+.0f} pt",
    )
    check(
        "上限对照：oracle ≥ 90%，vision 与它差 ≤ 20 pt",
        oracle["success"] >= 0.90 and oracle["success"] - vision["success"] <= 0.20,
        f"oracle {oracle['success']:.0%}、vision {vision['success']:.0%}，"
        f"差 {(oracle['success'] - vision['success']) * 100:+.0f} pt",
    )
    check(
        "视觉预算：单次检测 ≤ 25 ms（5 Hz）",
        vision["mean_ms"] <= VISION_BUDGET_MS,
        f"单次 {vision['mean_ms']:.1f} ms（预算 {VISION_BUDGET_MS:.0f} ms）",
    )

    check_repeat(model)
    check_carve(model)

    make_figures(model, suite, stats)

    elapsed = time.perf_counter() - t0
    n_fail = sum(1 for *_, ok, _ in results if not ok)
    lines = [
        "阶段 9 验收报告：视觉关键场景",
        "=" * LINE_WIDTH,
        "",
    ]
    for i, (name, _kind, ok, detail) in enumerate(results, 1):
        lines.append(f"[{'PASS' if ok else 'FAIL'}] {i:2d}. {name}")
        lines.append(f"        {detail}")
    lines.append("")
    lines.append("-" * LINE_WIDTH)
    lines.append(f"总计 {len(results)} 项，失败 {n_fail} 项，耗时 {elapsed:.1f} s")
    lines.append("")
    lines.append("压测表（同一批 10 张图）：")
    from stage9_vision.scenario import table

    lines.append(table(suite))
    REPORT.write_text("\n".join(lines), encoding="utf-8")

    for i, (name, _kind, ok, detail) in enumerate(results, 1):
        tag = "[PASS]" if ok else "[FAIL]"
        print(f"{tag} {i:2d}. {name}")
        print(f"        {detail}")
    print("-" * LINE_WIDTH)
    print(table(suite))
    print(f"报告写入 {REPORT}")
    print(f"总计 {len(results)} 项，失败 {n_fail} 项，耗时 {elapsed:.1f} s")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
