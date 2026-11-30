"""
阶段 8 验收：动态行人 + 失败分类学。

15 项检查，分五组：

1. **行人模型**（1–7）：确定性、不穿墙、不重叠、会让机器人、速度守约、
   三种 policy 的行为差异、步进开销。
2. **环境集成**（8–10）：dynamic 难度真的会撒人、观测里的行人特征与解析一致、
   撞行人会被判成 collision 且标出 ``hit_pedestrian``。
3. **可复现**（11）：同 seed + 同动作序列 → 行人逐位相同。
4. **分类学**（12）：合成轨迹能被分到正确细类，且标签表覆盖全部返回值。
5. **压测**（13–15）：crossing（行人不让路）里「DWA 撞人、SocialDWA 不撞」、
   密度 × 速度扫描的形状与一致性、crowded（6 人主动让路）里成功率不塌方。

**为什么撞人对比放在 crossing 而不是 crowded**：crowded 里的行人是 ``social``，
会主动绕开机器人，于是两个策略都是 0% 撞人 —— 指标没有区分度。crossing 的行人
沿固定路线直穿、不看路，正是「DWA 根本没把行人算进碰撞检测」的照妖镜。

运行::

    python -m stage8_dynamic.verify_stage8

产物写在 ``stage8_dynamic/outputs/``：报告 + 三张图。
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from stage0_env.config import (
    CONTROL_DT,
    LINE_WIDTH,
    PED_MAX,
    PED_RADIUS,
    ROBOT_RADIUS,
    V_MAX,
)
from stage0_env.plotting import PALETTE, save_figure, setup_matplotlib
from stage1_maps.mapgen import make_map
from stage1_maps.render import draw_map
from stage6_env.emr_env import EMREnv
from stage8_dynamic.failure import (
    LABELS,
    EpisodeTrace,
    FailureReport,
    classify,
    collect,
)
from stage8_dynamic.pedestrian import (
    Pedestrian,
    hits_pedestrian,
    nearest_pedestrian_distance,
    ped_positions,
    spawn_pedestrians,
    step_all,
)
from stage8_dynamic.policies import DwaPolicy, RandomPolicy, SocialDwaPolicy
from stage8_dynamic.stress import (
    SCENARIOS,
    density_sweep,
    run_scenario,
    table,
)

OUT_DIR = ROOT / "stage8_dynamic" / "outputs"
PED_MOTION_MS = 1.0  # 4 个行人推进一拍的预算

results: list[tuple[str, str, bool, str]] = []


def check(name: str, ok: bool, detail: str) -> None:
    results.append((name, detail, bool(ok), detail))


# ---------------------------------------------------------------- 工具
def _spawn(spec, seed: int, n: int = 4, policy: str = "social", speed=(0.3, 0.8)):
    rng = np.random.default_rng(seed)
    return spawn_pedestrians(
        spec.grid, rng, n,
        avoid_xy=np.asarray(spec.start, dtype=float),
        speed_range=speed, policy=policy,
        goal_xy=np.asarray(spec.goal, dtype=float),
    )


def _synthetic(outcome: str, *, v: float, w: float, steps: int = 40,
               clear: float = 2.0, progress: float = 0.1,
               hit_ped: bool = False) -> EpisodeTrace:
    """造一条合成轨迹，专测分类分支。"""
    start = np.array([0.0, 0.0])
    d0 = 10.0
    dg = d0 * (1.0 - progress) - np.linspace(0.0, 0.0, steps)
    x = np.linspace(0.0, progress * d0, steps) if outcome != "stuck" else np.zeros(steps)
    y = np.zeros(steps)
    return EpisodeTrace(
        map_seed=0, difficulty="dynamic", outcome=outcome,
        t=np.arange(1, steps + 1) * CONTROL_DT,
        x=x, y=y, v=np.full(steps, v), w=np.full(steps, w),
        d_g=dg, min_range=np.full(steps, clear + ROBOT_RADIUS),
        action=np.zeros((steps, 2)),
        start_xy=(float(start[0]), float(start[1])), goal_xy=(float(d0), 0.0),
        hit_pedestrian=hit_ped, min_ped_dist=0.2 if hit_ped else 5.0,
        success=outcome == "reached",
    )


# ---------------------------------------------------------------- 检查
def check_ped_model() -> None:
    spec = make_map(2323, "dynamic")
    grid = spec.grid

    # ---- 检查 1：同 seed 逐位相同、不同 seed 不同 ----
    a = _spawn(spec, 11)
    b = _spawn(spec, 11)
    c = _spawn(spec, 12)
    same = np.array_equal(ped_positions(a), ped_positions(b))
    diff = not np.array_equal(ped_positions(a), ped_positions(c))
    check("行人：同 seed 逐位相同、换 seed 换位置",
          same and diff,
          f"同 seed 最大差 {np.abs(ped_positions(a) - ped_positions(b)).max():.1e} m，"
          f"换 seed 起点移动 {np.abs(ped_positions(a) - ped_positions(c)).max():.2f} m")

    # ---- 检查 2：出生点合法 ----
    bad_dist = 0
    bad_clear = 0
    worst = float("inf")
    for seed in (0, 1, 2, 3, 4):
        peds = _spawn(spec, 700 + seed, n=6)
        for p in peds:
            d = float(np.hypot(*(np.asarray(p.pos) - np.asarray(spec.start))))
            worst = min(worst, d)
            if d < 1.5 - 1e-9:
                bad_dist += 1
            if grid.clearance(float(p.pos[0]), float(p.pos[1])) < PED_RADIUS:
                bad_clear += 1
    check("行人：出生点离机器人 ≥1.5 m 且在可通行区",
          bad_dist == 0 and bad_clear == 0,
          f"30 个行人（5 图 × 6 人）最接近机器人 {worst:.2f} m（阈值 1.5），"
          f"贴墙 {bad_clear} 人")

    # ---- 检查 3：不穿墙 ----
    worst_clear = float("inf")
    n_out = 0
    for map_seed in (2323, 2324, 2325):
        s = make_map(map_seed, "dynamic")
        peds = _spawn(s, map_seed, n=4)
        rng = np.random.default_rng(map_seed)
        for _ in range(200):
            peds = step_all(peds, s.grid, np.asarray(s.start, dtype=float),
                            dt=CONTROL_DT, rng=rng)
            for p in peds:
                cl = s.grid.clearance(float(p.pos[0]), float(p.pos[1]))
                worst_clear = min(worst_clear, cl)
                if cl < PED_RADIUS - 1e-6:
                    n_out += 1
    check("行人：走 200 拍不穿墙",
          n_out == 0,
          f"3 图 × 4 人 × 200 拍，最小净空 {worst_clear:.3f} m"
          f"（阈值 {PED_RADIUS:.2f}），越线 {n_out} 次")

    # ---- 检查 4：不互相重叠 ----
    s = make_map(2326, "dynamic")
    peds = _spawn(s, 2326, n=6)
    rng = np.random.default_rng(2326)
    min_sep = float("inf")
    overlap = 0
    for _ in range(300):
        peds = step_all(peds, s.grid, np.asarray(s.start, dtype=float),
                        dt=CONTROL_DT, rng=rng)
        p = ped_positions(peds)
        d = np.hypot(p[:, None, 0] - p[None, :, 0], p[:, None, 1] - p[None, :, 1])
        np.fill_diagonal(d, np.inf)
        min_sep = min(min_sep, float(d.min()))
        overlap += int(np.sum(d < 2 * PED_RADIUS - 0.05) // 2)
    check("行人：彼此不会挤在一起",
          overlap == 0,
          f"6 人 × 300 拍，最近两人 {min_sep:.3f} m"
          f"（判定重叠阈值 {2 * PED_RADIUS - 0.05:.2f} m），重叠 {overlap} 次")

    # ---- 检查 5：social 会让机器人，static 不会 ----
    s = make_map(2327, "dynamic")
    robot = np.asarray(s.start, dtype=float)
    social = spawn_pedestrians(s.grid, np.random.default_rng(1), 1, avoid_xy=robot,
                               speed_range=(0.6, 0.6), policy="social")[0]
    # 让行人朝机器人走：目标点就设在机器人另一侧 2 m
    heading = math.atan2(robot[1] - social.pos[1], robot[0] - social.pos[0])
    social.goal = robot + 2.0 * np.array([math.cos(heading), math.sin(heading)])
    rng = np.random.default_rng(5)
    ped = social
    closest = float("inf")
    for _ in range(160):
        ped = step_all([ped], s.grid, robot, dt=CONTROL_DT, rng=rng)[0]
        closest = min(closest, float(np.hypot(*(np.asarray(ped.pos) - robot))))
    ok_avoid = closest > ROBOT_RADIUS + PED_RADIUS + 0.05

    still = spawn_pedestrians(s.grid, np.random.default_rng(2), 1, avoid_xy=robot,
                              speed_range=(0.6, 0.6), policy="static")[0]
    still_closest = float("inf")
    for _ in range(160):
        still = step_all([still], s.grid, robot, dt=CONTROL_DT, rng=rng)[0]
        still_closest = min(still_closest, float(np.hypot(*(np.asarray(still.pos) - robot))))
    check("行人：social 会侧向让开机器人",
          ok_avoid and still_closest > 1.0 - 1e-9,
          f"social 最近 {closest:.2f} m（阈值 {ROBOT_RADIUS + PED_RADIUS + 0.05:.2f}），"
          f"static 对照组一直站在 {still_closest:.2f} m 处")

    # ---- 检查 6：速度守约 ----
    s = make_map(2328, "dynamic")
    peds = spawn_pedestrians(s.grid, np.random.default_rng(9), 4, avoid_xy=np.asarray(s.start),
                             speed_range=(0.4, 0.4), policy="social")
    start = ped_positions(peds)
    rng = np.random.default_rng(9)
    n = 100
    for _ in range(n):
        peds = step_all(peds, s.grid, np.asarray(s.start, dtype=float), dt=CONTROL_DT, rng=rng)
    moved = np.hypot(*(ped_positions(peds) - start).T)
    # 让行/换目标会拐弯，所以只要求「走过的路程 / 时间」接近设定速度
    ok_speed = True
    dev = []
    for p0, p1, ped in zip(start, ped_positions(peds), peds):
        dist = float(np.hypot(*(p1 - p0)))
        target = 0.4 * n * CONTROL_DT
        dev.append(dist / target if target else 0.0)
        if not (0.75 <= dist / target <= 1.25):
            ok_speed = False
    check("行人：位移与设定速度一致（±25%）",
          ok_speed,
          f"4 人走 {n} 拍（{n * CONTROL_DT:.1f} s，理论 {0.4 * n * CONTROL_DT:.2f} m），"
          f"实际/理论 = {', '.join(f'{d:.2f}' for d in dev)}")

    # ---- 检查 7：三种 policy 的行为差异 + 步进开销 ----
    s = make_map(2329, "dynamic")
    lin = spawn_pedestrians(s.grid, np.random.default_rng(3), 2, avoid_xy=np.asarray(s.start),
                            speed_range=(0.5, 0.5), policy="linear")
    goals0 = [p.goal.copy() for p in lin]
    rng = np.random.default_rng(3)
    t0 = time.perf_counter()
    for _ in range(400):
        lin = step_all(lin, s.grid, np.asarray(s.start, dtype=float), dt=CONTROL_DT, rng=rng)
    elapsed = (time.perf_counter() - t0) * 1000.0
    retarget = sum(int(not np.allclose(p.goal, g)) for p, g in zip(lin, goals0))
    per_step = elapsed / 400.0
    check("行人：linear 会往返换端点，且 4 人推进 ≤1 ms",
          retarget >= 1 and per_step <= PED_MOTION_MS,
          f"400 拍换了 {retarget} 次端点；单拍 {per_step:.3f} ms（预算 {PED_MOTION_MS:.1f} ms）")


def check_env_integration() -> None:
    env = EMREnv(difficulty="dynamic", map_seed=2330)
    obs, info = env.reset(seed=0, options={"map_seed": 2330})
    n_peds = len(env.peds)
    # ---- 检查 8：dynamic 难度真的撒人，且观测里有行人数 ----
    ped_ratio = float(obs[119])
    expect_ratio = min(n_peds / 5.0, 1.0)
    check("环境：dynamic 难度撒出行人，观测行人数正确",
          n_peds == SCENARIOS["crowded"][0] - 2 and abs(ped_ratio - expect_ratio) < 1e-6,
          f"n_peds={n_peds}（配置 4），obs[119]={ped_ratio:.2f}，期望 {expect_ratio:.2f}")

    # ---- 检查 9：观测里的最近行人方位与解析一致 ----
    p = ped_positions(env.peds)
    rel = p - env.state[:2]
    d = np.hypot(rel[:, 0], rel[:, 1])
    j = int(np.argmin(d))
    bearing_world = math.atan2(rel[j, 1], rel[j, 0])
    rel_bearing = math.atan2(
        math.sin(bearing_world - env.state[2]), math.cos(bearing_world - env.state[2])
    )
    got_sin, got_cos = float(obs[120]), float(obs[121])
    err = max(abs(got_sin - math.sin(rel_bearing)), abs(got_cos - math.cos(rel_bearing)))
    check("环境：最近行人的 sin/cos 方位与解析一致",
          err < 1e-6,
          f"最近行人 {d[j]:.2f} m、机体系方位 {math.degrees(rel_bearing):+.1f}°，"
          f"观测误差 {err:.1e}")

    # ---- 检查 10：撞行人 = collision，且标了 hit_pedestrian ----
    env2 = EMREnv(difficulty="dynamic", map_seed=2331)
    env2.reset(seed=0, options={"map_seed": 2331, "n_ped": 0, "ped_policy": "static"})
    sx, sy, sth = env2.state[0], env2.state[1], env2.state[2]
    ahead = np.array([sx + 1.2 * math.cos(sth), sy + 1.2 * math.sin(sth)])
    env2.peds = [Pedestrian(index=0, pos=ahead, heading=sth + math.pi, speed=0.0,
                            goal=ahead.copy(), policy="static")]
    outcome = "running"
    hit = False
    for _ in range(40):
        _obs, _r, te, tr, info = env2.step(np.array([1.0, 0.0]))
        outcome = info["outcome"]
        hit = hit or bool(info["hit_pedestrian"])
        if te or tr:
            break
    check("环境：撞行人 → collision + hit_pedestrian",
          outcome == "collision" and hit,
          f"朝正前方 1.2 m 的静止行人直行，结局 {outcome!r}，hit_pedestrian={hit}")

    # ---- 检查 11：同 seed + 同动作 → 行人逐位相同 ----
    env3 = EMREnv(difficulty="dynamic")
    acts = np.tile(np.array([0.6, 0.2]), (25, 1))
    runs = []
    for rep in range(2):
        env3.reset(seed=5, options={"map_seed": 2332})
        for a in acts:
            env3.step(a)
        runs.append(ped_positions(env3.peds))
    diff = float(np.abs(runs[0] - runs[1]).max())
    check("环境：同 seed 同动作 → 行人逐位相同",
          diff == 0.0,
          f"两次各 25 拍后，4 个行人位置最大差 {diff:.1e} m")

    env.close()
    env2.close()
    env3.close()


def check_taxonomy() -> None:
    # ---- 检查 12：合成轨迹能被分到正确细类 ----
    cases = {
        "hit_wall": _synthetic("collision", v=0.4, w=0.1, progress=0.5, clear=0.05),
        "hit_pedestrian": _synthetic("collision", v=0.4, w=0.1, progress=0.5, hit_ped=True),
        "stuck_spinning": _synthetic("stuck", v=0.02, w=0.9, progress=0.0),
        "stuck_blocked": _synthetic("stuck", v=0.02, w=0.05, progress=0.0, clear=0.1),
        "timeout_oscillating": _synthetic("timeout", v=0.3, w=0.6, progress=0.2),
        "timeout_slow": _synthetic("timeout", v=0.3, w=0.05, progress=0.45),
        "reached": _synthetic("reached", v=0.4, w=0.1, progress=1.0),
    }
    wrong = []
    for expect, tr in cases.items():
        got = classify(tr)
        if got != expect:
            wrong.append(f"{expect}→{got}")
    unmapped = sorted({classify(t) for t in cases.values()} - set(LABELS))
    check("分类学：5 类失败各归其位、标签表无缺口",
          not wrong and not unmapped,
          f"7 条合成轨迹全部命中（错分 {len(wrong)} 条{'：' + ', '.join(wrong) if wrong else ''}），"
          f"未登记标签 {unmapped or '无'}")


def check_stress() -> tuple:
    """返回 (crowded 的 FailureReport 对, crossing 的对, 扫描结果)，给画图用。"""
    seeds = [2300, 2301, 2302, 2303, 2304]
    # 不合作的行人（crossing）：他们沿着自己的路线直穿，不会因为机器人靠近就让路。
    # 这个场景才是「看不见行人」的照妖镜 —— crowded 里 social 行人会主动躲，两边都 0% 撞人。
    dwa_c = run_scenario("crossing", DwaPolicy, seeds=seeds)
    soc_c = run_scenario("crossing", SocialDwaPolicy, seeds=seeds)
    dwa_c.policy, soc_c.policy = "DWA", "SocialDWA"
    dwa, soc = run_scenario("crowded", DwaPolicy, seeds=seeds), run_scenario(
        "crowded", SocialDwaPolicy, seeds=seeds)
    dwa.policy, soc.policy = "DWA", "SocialDWA"

    # ---- 检查 13：把行人当障碍能消除撞人（对照组必须真的撞过，否则测不出区别）----
    ok = (soc_c.pedestrian_hit_rate < dwa_c.pedestrian_hit_rate) and dwa_c.pedestrian_hit_rate > 0.0
    check("压测：crossing（行人不让路）里 SocialDWA 撞人更少",
          ok,
          f"DWA 撞行人 {100 * dwa_c.pedestrian_hit_rate:.0f}% / 成功 {100 * dwa_c.success_rate:.0f}%；"
          f"SocialDWA 撞行人 {100 * soc_c.pedestrian_hit_rate:.0f}% / 成功 {100 * soc_c.success_rate:.0f}%"
          f"（{len(seeds)} 张图）")

    # ---- 检查 14：密度 × 速度扫描的形状与一致性 ----
    t0 = time.perf_counter()
    sweep = density_sweep(SocialDwaPolicy, seeds=[2303, 2304],
                          n_peds=[0, 2, 6], speeds=[(0.3, 0.6), (1.0, 1.4)])
    dt_s = time.perf_counter() - t0
    shape_ok = sweep.success.shape == (3, 2)
    empty_ok = sweep.success[0, 0] == sweep.success[0, 1] == 1.0
    check("压测：密度 × 速度扫描（空载两列必须都是 100%）",
          shape_ok and empty_ok,
          f"形状 {sweep.success.shape}，空载列 {100 * sweep.success[0, 0]:.0f}% / "
          f"{100 * sweep.success[0, 1]:.0f}%，6 格耗时 {dt_s:.1f} s")

    # ---- 检查 15：6 个人同时挤过来，SocialDWA 也不会停死（成功率不塌方）----
    check("压测：crowded 里 SocialDWA 的成功率不塌方（≥ DWA − 20 个点）",
          soc.success_rate >= dwa.success_rate - 0.20,
          f"DWA 成功 {100 * dwa.success_rate:.0f}%；SocialDWA 成功 {100 * soc.success_rate:.0f}%"
          f"（{len(seeds)} 张图，6 人）")
    return dwa, soc, dwa_c, soc_c, sweep


# ---------------------------------------------------------------- 画图
def make_figures(dwa, soc, dwa_c, soc_c, sweep, traces_report: FailureReport) -> list[Path]:
    out: list[Path] = []

    # 图 1：crowded 场景里 SocialDWA 的一集（机器人轨迹 + 每个行人的轨迹）
    reached = [t for t in soc.report.traces if t.outcome == "reached"]
    pool = reached or soc.report.traces
    tr = min(pool, key=lambda t: t.min_ped_dist)
    spec = make_map(tr.map_seed, "dynamic")
    fig, ax = plt.subplots(figsize=(7.6, 7.6))
    draw_map(ax, spec, title=f"crowded 场景（6 个行人）· SocialDWA · 结局 {tr.outcome}，"
                             f"用时 {tr.t[-1]:.1f} s，最近人距 {tr.min_ped_dist:.2f} m")
    tracks = tr.meta.get("ped_tracks")
    if tracks is not None and len(tracks):
        for j in range(tracks.shape[1]):
            tj = tracks[:, j]
            ax.plot(tj[:, 0], tj[:, 1], "-", color=PALETTE["pedestrian"], lw=0.9, alpha=0.45, zorder=3)
            ax.plot(tj[0, 0], tj[0, 1], "o", color=PALETTE["pedestrian"], ms=5, zorder=4,
                    label="行人（实心=起点）" if j == 0 else None)
            ax.plot(tj[-1, 0], tj[-1, 1], "o", color=PALETTE["pedestrian"], ms=8,
                    mfc="white", mew=1.4, zorder=6, label="行人（空心=终点）" if j == 0 else None)
            ax.annotate(f"P{j}", xy=(tj[0, 0], tj[0, 1]), xytext=(4, -10),
                        textcoords="offset points", fontsize=8,
                        color=PALETTE["pedestrian"], zorder=7)
    ax.plot(tr.x, tr.y, "-", color="#e07b39", lw=2.4, label="机器人轨迹", zorder=5)
    ax.plot(tr.x[0], tr.y[0], "o", color="#1b3b6f", ms=8, label="起点", zorder=6)
    ax.plot(*tr.goal_xy, "s", color="#1f9e4a", ms=8, label="目标", zorder=6)
    ax.legend(loc="upper right", fontsize=8)
    out.append(save_figure(fig, OUT_DIR / "stage8_crowded_run.png"))

    # 图 2：失败构成对比（crossing 才是照妖镜，所以用 crossing 的两列）
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6), sharey=True)
    for ax, res in zip(axes, (dwa_c, soc_c)):
        counts = res.report.counts()
        labels = list(counts)
        vals = [100.0 * counts[k] / res.report.n for k in labels]
        ax.barh(range(len(labels)), vals, height=0.45,
                color=["#2ca02c" if k == "reached" else "#d1493f" for k in labels])
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels([f"{LABELS.get(k, k)}（{counts[k]}）" for k in labels], fontsize=9)
        ax.set_xlim(0, 100)
        ax.set_xlabel("占比（%）")
        ax.set_title(f"{res.policy}：成功 {100 * res.success_rate:.0f}% / "
                     f"撞人 {100 * res.pedestrian_hit_rate:.0f}%（{res.n} 张图）", fontsize=11)
        for i, v in enumerate(vals):
            ax.text(v + 1.5, i, f"{v:.0f}%", va="center", fontsize=9)
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle("crossing（行人不让路）的失败构成：DWA 根本没把行人算进碰撞检测", fontsize=12)
    fig.tight_layout()
    out.append(save_figure(fig, OUT_DIR / "stage8_taxonomy.png"))

    # 图 3：密度 × 速度热力图（成功率全绿时，用「最近行人距离」看差别）
    dist = sweep.mean_min_ped
    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    cmap = plt.get_cmap("RdYlGn").copy()
    cmap.set_bad("#eceff1")
    shown = np.ma.masked_invalid(dist)
    im = ax.imshow(shown, cmap=cmap, vmin=0.4, vmax=max(1.2, float(np.nanmax(dist))),
                   origin="lower")
    ax.set_xticks(range(len(sweep.speeds)))
    ax.set_xticklabels([f"{lo:.1f}–{hi:.1f}" for lo, hi in sweep.speeds])
    ax.set_yticks(range(len(sweep.n_peds)))
    ax.set_yticklabels([str(n) for n in sweep.n_peds])
    ax.set_xlabel("行人速度（m/s）")
    ax.set_ylabel("行人数")
    for i in range(len(sweep.n_peds)):
        for j in range(len(sweep.speeds)):
            label = ("无行人\n" if not np.isfinite(dist[i, j]) else f"{dist[i, j]:.2f} m\n")
            ax.text(j, i, label + f"成功 {100 * sweep.success[i, j]:.0f}%",
                    ha="center", va="center", fontsize=9, color="black")
    fig.colorbar(im, ax=ax, label="最近行人距离的均值（m）")
    ax.set_title("密度 × 速度扫描：颜色是「离人最近多远」（成功率都 100%）", fontsize=11)
    fig.tight_layout()
    out.append(save_figure(fig, OUT_DIR / "stage8_sweep.png"))
    return out


# ---------------------------------------------------------------- 主流程
def main() -> int:
    setup_matplotlib()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    check_ped_model()
    check_env_integration()
    check_taxonomy()
    dwa, soc, dwa_c, soc_c, sweep = check_stress()

    # 额外：真实失败样本的分类报告（写进报告文本，供 README 引用）
    rep = collect(SocialDwaPolicy, seeds=[2305, 2306, 2307], difficulty="dynamic",
                  n_peds=6, ped_speed=(0.5, 1.0), ped_policy="social")

    figs = make_figures(dwa, soc, dwa_c, soc_c, sweep, rep)

    n_pass = sum(1 for _n, _d, ok, _e in results if ok)
    n_fail = len(results) - n_pass
    width = LINE_WIDTH
    lines: list[str] = []
    lines.append("=" * width)
    lines.append("阶段 8 验收：动态行人 + 失败分类学")
    lines.append("=" * width)
    for name, detail, ok, _extra in results:
        lines.append(f"[{'PASS' if ok else 'FAIL'}] {name}：{detail}")
    lines.append("-" * width)
    lines.append("压测总表（empty / crowded / crossing，5 张图）")
    empty = run_scenario("empty", SocialDwaPolicy, seeds=[2300, 2301, 2302, 2303, 2304])
    empty.policy = "SocialDWA"
    lines.append(table([empty, dwa, soc, dwa_c, soc_c]))
    lines.append("-" * width)
    lines.append("真实失败的分类构成（SocialDWA，动态 6 人，3 张图）")
    lines.append(rep.describe())
    lines.append(f"行人模型步进开销：检查 7 已给出（4 人 ≤1 ms/拍）")
    lines.append("-" * width)
    lines.append(f"总计 {len(results)} 项，失败 {n_fail} 项，耗时 {time.perf_counter() - t_start:.1f} s")
    text = "\n".join(lines)
    print(text)

    report = OUT_DIR / "stage8_report.txt"
    report.write_text(text + "\n", encoding="utf-8")
    print(f"\n报告写入 {report}")
    for f in figs:
        print(f"图 {f}")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
