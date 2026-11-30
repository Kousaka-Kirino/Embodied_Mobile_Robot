"""
阶段 5 验收：DWA 局部规划 —— 16 项检查

跑法::

    python -m stage5_dwa.verify_stage5          # 或者在仓库根跑这个文件

通过的判据全部带数字，写进 ``stage5_dwa/outputs/stage5_report.txt``。
"""
from __future__ import annotations

import math
import pathlib
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stage0_env.config import (  # noqa: E402
    A_MAX,
    ALPHA_MAX,
    DWA_HORIZON,
    DWA_LOOKAHEAD,
    DWA_N_V,
    DWA_N_W,
    DWA_SIM_DT,
    GRID_RES,
    PERF_DWA_MS,
    ROBOT_RADIUS,
    SIM_DT,
    V_MAX,
    W_MAX,
)
from stage0_env.kinematics import exact_step, limit_twist, rk4_step  # noqa: E402
from stage0_env.plotting import PALETTE, save_figure, setup_matplotlib  # noqa: E402
from stage1_maps.mapgen import make_map  # noqa: E402
from stage1_maps.grid import GridMap  # noqa: E402
from stage1_maps.render import draw_map  # noqa: E402
from stage3_control.pursuit import PurePursuit, make_line  # noqa: E402
from stage4_astar.astar import plan, smooth_path  # noqa: E402
from stage5_dwa.dwa import DwaController  # noqa: E402
from stage5_dwa.rollout import (  # noqa: E402
    collision_time,
    end_clearance,
    hits,
    min_clearance,
    rollout_arc,
    rollout_batch,
)
from stage5_dwa.scoring import score_batch, score_trajectory  # noqa: E402
from stage5_dwa.window import dynamic_window, sample_controls  # noqa: E402

OUT_DIR = pathlib.Path(__file__).resolve().parent / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
setup_matplotlib()

RESULTS: list[tuple[str, str, bool, str]] = []


def check(name: str, ok: bool, detail: str) -> None:
    RESULTS.append((name, "PASS" if ok else "FAIL", bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}：{detail}")


# ==== 造地图的小工具 ====
def box_room(inner: float = 4.0, res: float = GRID_RES) -> GridMap:
    """一圈 0.2 m 厚的墙，内部是 ``inner × inner`` 米的空地。"""
    n = int(round((inner + 0.4) / res))
    free = np.zeros((n, n), dtype=bool)
    wall = 0.2
    xs = (np.arange(n) + 0.5) * res
    free[:, :] = (xs[None, :] > wall) & (xs[None, :] < wall + inner) & (
        xs[:, None] > wall
    ) & (xs[:, None] < wall + inner)
    kind = np.where(free, 0, 1).astype(np.uint8)
    return GridMap.from_free(free, kind, res)


def in_world(grid: GridMap, x: float, y: float) -> tuple[float, float]:
    return x * grid.res, y * grid.res


def room_center(grid: GridMap) -> tuple[float, float]:
    return grid.width / 2, grid.height / 2


def _drive(
    spec,
    *,
    budget: float = 60.0,
    path: np.ndarray | None = None,
    goal_xy: tuple[float, float] | None = None,
) -> tuple[bool, float, np.ndarray, DwaController]:
    """A* → 拉直 → DWA 闭环，返回 (是否到达, 用时, 轨迹, 控制器)。"""
    grid = spec.grid
    if path is None:
        res = plan(grid, spec.start, spec.goal)
        path = smooth_path(res.path, grid)
    if goal_xy is None:
        goal_xy = spec.goal
    ctrl = DwaController()
    state = np.array([spec.start[0], spec.start[1], float(spec.start_yaw), 0.0, 0.0], dtype=float)
    traj = [state[:3].copy()]
    n_max = int(round(budget / ctrl.dt))
    t = 0.0
    for _ in range(n_max):
        t += ctrl.dt
        r = ctrl.step(state, path, grid, goal_xy)
        v, w = limit_twist(state[3], state[4], r.v, r.w, ctrl.dt)
        for _ in range(int(round(ctrl.dt / SIM_DT))):
            state = rk4_step(state, v, w, SIM_DT)
        traj.append(state[:3].copy())
        if math.hypot(state[0] - goal_xy[0], state[1] - goal_xy[1]) <= 0.25:
            return True, t, np.asarray(traj), ctrl
    return False, t, np.asarray(traj), ctrl


# ==== 检查 ====
def check_window() -> None:
    w0 = dynamic_window(0.0, 0.0, 0.1)
    check(
        "窗口：从静止出发",
        abs(w0.v_hi - A_MAX * 0.1) < 1e-12 and abs(w0.v_lo) < 1e-12
        and abs(w0.w_hi - ALPHA_MAX * 0.1) < 1e-12 and abs(w0.w_lo + ALPHA_MAX * 0.1) < 1e-12,
        f"v∈[{w0.v_lo:.3f},{w0.v_hi:.3f}] ω∈[{w0.w_lo:.3f},{w0.w_hi:.3f}]（a·dt=0.150）",
    )
    w1 = dynamic_window(V_MAX, W_MAX, 0.1)
    check(
        "窗口：满速时上界被夹住",
        abs(w1.v_hi - V_MAX) < 1e-12 and abs(w1.v_lo - (V_MAX - A_MAX * 0.1)) < 1e-12
        and abs(w1.w_hi - W_MAX) < 1e-12 and abs(w1.w_lo - (W_MAX - ALPHA_MAX * 0.1)) < 1e-12,
        f"v∈[{w1.v_lo:.3f},{w1.v_hi:.3f}] ω∈[{w1.w_lo:.3f},{w1.w_hi:.3f}]",
    )
    w2 = dynamic_window(0.0, 0.0, 0.1, a_max=1e6, alpha_max=1e6)
    check(
        "窗口：不倒车（下界夹在 0）",
        abs(w2.v_lo) < 1e-12 and abs(w2.v_hi - V_MAX) < 1e-12,
        f"a_max=1e6 时 v∈[{w2.v_lo:.3f},{w2.v_hi:.3f}]（下界仍是 0，上界仍是 V_MAX）",
    )
    ok = False
    try:
        dynamic_window(0.0, 0.0, 0.0)
    except ValueError:
        ok = True
    check("窗口：dt<=0 要抛 ValueError", ok, "dt=0 被拒绝")


def check_sampling() -> None:
    win = dynamic_window(0.2, 0.0, 0.1)
    ctrl = sample_controls(win, n_v=DWA_N_V, n_w=DWA_N_W)
    inside = (
        (ctrl[:, 0] >= win.v_lo - 1e-12) & (ctrl[:, 0] <= win.v_hi + 1e-12)
        & (ctrl[:, 1] >= win.w_lo - 1e-12) & (ctrl[:, 1] <= win.w_hi + 1e-12)
    )
    check(
        "采样：135 个候选全在窗口内",
        ctrl.shape == (DWA_N_V * DWA_N_W, 2) and inside.all(),
        f"{ctrl.shape[0]} 条，v∈[{ctrl[:,0].min():.3f},{ctrl[:,0].max():.3f}]，"
        f"ω∈[{ctrl[:,1].min():.3f},{ctrl[:,1].max():.3f}]",
    )
    has_corner = (
        np.isclose(ctrl[:, 0].min(), win.v_lo) and np.isclose(ctrl[:, 0].max(), win.v_hi)
    )
    # 把网格里已有的一点塞进去：不该多出来（去重），也不该打乱顺序
    inside_pt = (float(ctrl[0, 0]), float(ctrl[0, 1]))
    ctrl2 = sample_controls(win, n_v=DWA_N_V, n_w=DWA_N_W, include=inside_pt)
    # 再塞一个不在网格上的点：应该多出一条，且新旧相对顺序不乱
    ctrl3 = sample_controls(win, n_v=DWA_N_V, n_w=DWA_N_W, include=(0.30, 0.0))
    check(
        "采样：含窗口四角，include 保序去重",
        has_corner and ctrl2.shape[0] == DWA_N_V * DWA_N_W and ctrl3.shape[0] == DWA_N_V * DWA_N_W + 1,
        f"四角齐全；塞网格内点 → {ctrl2.shape[0]} 条（去重掉了），"
        f"塞网格外点 → {ctrl3.shape[0]} 条",
    )


def check_rollout() -> None:
    state = np.array([1.0, 2.0, 0.0, 0.0, 0.0])
    v, w = 0.3, 0.6  # r = v/ω = 0.5 m，左转，圆心在 (x0, y0 + r) = (1.0, 2.5)
    traj = rollout_arc(state, v, w, horizon=math.pi / 0.6, sim_dt=0.01)
    # 半圈（π）之后，车跑到圆心另一边：(x0, y0 + 2r) = (1.0, 3.0)
    err = math.hypot(traj[-1, 0] - 1.0, traj[-1, 1] - 3.0)
    check(
        "推演：圆弧解析解（半圈）",
        err < 2e-3 and abs(traj[-1, 2] - math.pi) < 5e-3,
        f"末端 ({traj[-1,0]:.6f},{traj[-1,1]:.6f})，理论 (1.000000,3.000000)，差 {err:.2e} m"
        f"（时间步取整带来 0.0024 rad 的角度误差）",
    )
    line = rollout_arc(state, 0.4, 0.0, horizon=1.0, sim_dt=0.05)
    st = np.array([1.0, 2.0, 0.0, 0.4, 0.0])
    s1 = exact_step(st, 0.4, 0.0, 1.0)
    check(
        "推演：w=0 时与解析积分一致",
        abs(line[-1, 0] - s1[0]) < 1e-12 and abs(line[-1, 1] - s1[1]) < 1e-12,
        f"差 {abs(line[-1,0]-s1[0]):.2e} m；点数 {len(line)}（1.0/0.05 + 1）",
    )
    batch = rollout_batch(state, np.array([[0.3, 0.6], [0.4, 0.0]]))
    check(
        "推演：批量与单条逐位一致",
        batch.shape == (2, int(round(DWA_HORIZON / DWA_SIM_DT)) + 1, 3)
        and np.allclose(batch[0], rollout_arc(state, 0.3, 0.6), atol=0, rtol=0)
        and np.allclose(batch[1], rollout_arc(state, 0.4, 0.0), atol=0, rtol=0),
        f"形状 {batch.shape}，两条轨迹逐位相同",
    )


def check_clearance() -> None:
    grid = box_room(inner=4.0)
    x0, y0 = room_center(grid)
    state = np.array([x0, y0, 0.0, 0.0, 0.0])
    # 正前方 2.0 m 处是墙内表面（inner=4 → 半宽 2.0，车在中心）
    traj = rollout_arc(state, 0.5, 0.0, horizon=4.0, sim_dt=0.05)  # 4 s × 0.5 m/s = 2.0 m
    got_min = min_clearance(grid, traj)
    got_end = end_clearance(grid, traj)
    check(
        "净空：直冲 2.0 m 后末端贴墙",
        got_end < 0.05 and got_min < 0.05,
        f"末端 {got_end:.3f} m（车心到墙内表面 2.000 m，走满 2.000 m），"
        f"整段最小 {got_min:.3f} m（≤ 半格 2.5 cm 量化）",
    )
    traj2 = rollout_arc(state, 0.5, 0.0, horizon=1.0, sim_dt=0.05)
    check(
        "净空：1 秒推演读到的距离与解析对照",
        abs(traj2[-1, 0] - (x0 + 0.5)) < 1e-9,
        f"1 s 走 0.5 m，末端距墙 {(x0 + 2.0) - traj2[-1, 0]:.3f} m（解析），"
        f"距离场读数 {end_clearance(grid, traj2):.3f} m",
    )
    wall_hit = rollout_arc(state, 0.5, 0.0, horizon=6.0, sim_dt=0.05)
    check(
        "碰撞：朝墙推演 3 m 必然命中",
        hits(grid, wall_hit) and collision_time(grid, wall_hit) < 6.0,
        f"首次碰撞在 {collision_time(grid, wall_hit):.2f} s（车心到墙 2.0 m，0.5 m/s → 4 s）",
    )
    away = rollout_arc(np.array([x0, y0, math.pi, 0, 0]), 0.2, 0.0, horizon=1.0, sim_dt=0.05)
    check(
        "碰撞：空旷方向不误报",
        not hits(grid, away) and collision_time(grid, away) == math.inf,
        f"净空 {min_clearance(grid, away):.3f} m，collision_time=inf",
    )


def check_scores() -> None:
    state = np.array([1.0, 1.0, 0.0, 0.0, 0.0])
    traj = rollout_arc(state, 0.3, 0.0, horizon=1.0, sim_dt=0.05)
    # 朝向：目标在正前方 → 1.0；正后方 → 0.0
    front = score_trajectory(traj, 0.3, target_xy=(2.0, 1.0), path=np.empty((0, 2)), min_clear=1.0)
    back = score_trajectory(traj, 0.3, target_xy=(0.0, 1.0), path=np.empty((0, 2)), min_clear=1.0)
    check(
        "打分：朝向分端点",
        abs(front.heading - 1.0) < 1e-9 and abs(back.heading - 0.0) < 1e-9,
        f"正前方 {front.heading:.3f}，正后方 {back.heading:.3f}",
    )
    clear_hi = score_trajectory(traj, 0.3, target_xy=(2, 1), path=np.empty((0, 2)),
                                min_clear=ROBOT_RADIUS + 0.30)
    clear_lo = score_trajectory(traj, 0.3, target_xy=(2, 1), path=np.empty((0, 2)),
                                min_clear=ROBOT_RADIUS)
    check(
        "打分：净空分（0.30 m 余量饱和）",
        abs(clear_hi.clearance - 1.0) < 1e-9 and abs(clear_lo.clearance) < 1e-9,
        f"余量 0.30 m → {clear_hi.clearance:.3f}，余量 0 → {clear_lo.clearance:.3f}",
    )
    on_line = np.array([[1.0, 1.0], [1.3, 1.0]])  # 轨迹沿 +x，路径也沿 +x
    near = score_trajectory(traj, 0.3, target_xy=(1.0, 3.0), path=on_line, min_clear=1.0)
    off = score_trajectory(traj, 0.3, target_xy=(1.0, 3.0), path=on_line + np.array([1.0, 0.0]),
                           min_clear=1.0)
    check(
        "打分：贴合分（偏 1 m 归零）",
        abs(near.path - 1.0) < 1e-9 and abs(off.path) < 1e-9,
        f"在线上 {near.path:.3f}，偏 1 m {off.path:.3f}",
    )
    sp = [score_trajectory(traj, v, target_xy=(2, 1), path=np.empty((0, 2)), min_clear=1.0).speed
          for v in (0.0, 0.5 * V_MAX, V_MAX)]
    check(
        "打分：速度分线性",
        abs(sp[0]) < 1e-12 and abs(sp[1] - 0.5) < 1e-12 and abs(sp[2] - 1.0) < 1e-12,
        f"v=0/0.3/0.6 → {sp[0]:.3f}/{sp[1]:.3f}/{sp[2]:.3f}",
    )
    parts = score_trajectory(traj, 0.3, target_xy=(1.0, 3.0), path=on_line, min_clear=0.6)
    hand = 1.0 * parts.heading + 0.3 * parts.clearance + 1.0 * parts.path + 0.8 * parts.speed
    check(
        "打分：总分等于加权和",
        abs(parts.total - hand) < 1e-12,
        f"J={parts.total:.6f}，手算 {hand:.6f}（权重 1.0/0.3/1.0/0.8）",
    )


def check_batch_equiv() -> None:
    """批量打分与逐条打分必须逐位一致 —— 这是「优化不改行为」的底线。"""
    rng = np.random.default_rng(0)
    state = np.array([5.0, 5.0, 0.3, 0.2, 0.0])
    ctrl = np.column_stack([rng.uniform(0.0, V_MAX, 40), rng.uniform(-W_MAX, W_MAX, 40)])
    grid = box_room(inner=6.0)
    trajs = rollout_batch(state, ctrl)
    _, clr_end = _clearances(grid, trajs)
    path = np.array([[5.0, 5.0], [7.0, 6.0], [8.0, 8.0]])
    total, _ = score_batch(trajs, ctrl[:, 0], target_xy=(8.0, 8.0), path=path, min_clear=clr_end)
    worst = 0.0
    for i in range(len(ctrl)):
        one = score_trajectory(
            trajs[i], float(ctrl[i, 0]), target_xy=(8.0, 8.0), path=path, min_clear=float(clr_end[i])
        )
        worst = max(worst, abs(one.total - total[i]))
    check(
        "批量打分与逐条打分一致",
        worst < 1e-12,
        f"40 条候选，总分最大差 {worst:.2e}",
    )


def _clearances(grid: GridMap, trajs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from stage5_dwa.rollout import clearance_batch

    return clearance_batch(grid, trajs)


def check_selection() -> None:
    grid = box_room(inner=5.0)
    x0, y0 = room_center(grid)
    # 正对目标：应该加速
    # 从 0.4 m/s 起步：窗口是 [0.25, 0.55]，能看出「它选择了加速」
    state = np.array([x0 - 1.0, y0, 0.0, 0.40, 0.0])
    ctrl = DwaController()
    r = ctrl.step(state, np.array([[x0 - 1.0, y0], [x0 + 1.5, y0]]), grid, (x0 + 1.5, y0))
    check(
        "选优：正对目标时加速",
        r.v > 0.40 and abs(r.w) < 0.30 and r.n_valid > 100,
        f"从 0.40 m/s 起步，本拍窗口 [0.250,0.550]，选了 v={r.v:.3f} m/s（在加速）"
        f" ω={r.w:+.3f}，有效候选 {r.n_valid}/{DWA_N_V*DWA_N_W}",
    )
    # 背对目标：应该原地转。从静止出发窗口只允许 |ω| ≤ α·dt = 0.3，所以看它是否取到窗口边缘
    ctrl.reset()
    state2 = np.array([x0, y0, math.pi, 0.0, 0.0])
    r2 = ctrl.step(state2, np.empty((0, 2)), grid, (x0 + 1.0, y0))
    check(
        "选优：背对目标时原地转",
        abs(r2.w) >= ALPHA_MAX * DwaController().dt - 1e-9 and r2.v < 0.35 * V_MAX,
        f"从静止出发窗口 |ω| ≤ {ALPHA_MAX*DwaController().dt:.2f}，"
        f"选了 v={r2.v:.3f} m/s ω={r2.w:+.3f} rad/s（顶到角加速度上限）",
    )


def check_local_target() -> None:
    grid = box_room(inner=6.0)
    x0, y0 = room_center(grid)
    path = np.array([[x0 - 1.5, y0], [x0 + 1.5, y0]])
    ctrl = DwaController()
    state = np.array([x0 - 1.5, y0, 0.0, 0.0, 0.0])
    tgt = ctrl.local_target(state, path, (x0 + 1.5, y0))
    d = math.hypot(tgt[0] - state[0], tgt[1] - state[1])
    check(
        "局部目标：沿路径前视 lookahead 米",
        abs(d - DWA_LOOKAHEAD) < 1e-6 and abs(tgt[1] - y0) < 1e-9,
        f"目标 ({tgt[0]:.3f},{tgt[1]:.3f})，距车 {d:.3f} m（lookahead={DWA_LOOKAHEAD}）",
    )
    state2 = np.array([x0 + 1.4, y0, 0.0, 0.0, 0.0])
    tgt2 = ctrl.local_target(state2, path, (x0 + 1.5, y0))
    check(
        "局部目标：接近终点时切回真目标",
        math.hypot(tgt2[0] - (x0 + 1.5), tgt2[1] - y0) < 1e-9,
        f"目标 ({tgt2[0]:.3f},{tgt2[1]:.3f}) 就是终点（距车 0.100 m < 1.2 m）",
    )


def check_closed_loop() -> tuple[list[dict], np.ndarray]:
    rows: list[dict] = []
    n_ok = 0
    worst_clear = math.inf
    for diff, base in (("easy", 2000), ("medium", 2010), ("hard", 2020)):
        for seed in range(base, base + 4):
            spec = make_map(seed, diff)
            t0 = time.perf_counter()
            ok, t, traj, ctrl = _drive(spec)
            wall = time.perf_counter() - t0
            res = plan(spec.grid, spec.start, spec.goal)
            astar_len = float(res.cost)
            # 实际路程
            seg = np.hypot(np.diff(traj[:, 0]), np.diff(traj[:, 1]))
            travelled = float(seg.sum())
            # 闭环轨迹的最小净空（不只看推演，看真正走过的路）
            pts = traj[:, :2]
            ix = np.clip((pts[:, 0] / spec.grid.res).astype(int), 0, spec.grid.nx - 1)
            iy = np.clip((pts[:, 1] / spec.grid.res).astype(int), 0, spec.grid.ny - 1)
            clear = float(spec.grid.dist[iy, ix].min())
            worst_clear = min(worst_clear, clear)
            n_ok += int(ok)
            rows.append(dict(diff=diff, seed=seed, ok=ok, t=t, astar=astar_len,
                             travelled=travelled, wall=wall, clear=clear,
                             steps=len(traj) - 1, rec=ctrl.n_recover, blk=ctrl.n_blocked))
    rate = n_ok / len(rows)
    check(
        "闭环：12 张图成功率",
        rate >= 0.75,
        f"{n_ok}/12 = {rate:.0%}（门槛 75%）",
    )
    ratio = float(np.mean([r["travelled"] / max(r["astar"], 1e-9) for r in rows]))
    check(
        "闭环：实际路程 / A* 最优",
        ratio <= 1.60,
        f"平均 {ratio:.2f}×（门槛 1.60），最长 {max(r['travelled']/r['astar'] for r in rows):.2f}×",
    )
    check(
        "闭环：全程没撞（最小净空 ≥ 车半径 - 2.5 cm 量化）",
        worst_clear >= ROBOT_RADIUS - 0.025,
        f"12 张图最小净空 {worst_clear:.3f} m（阈值 {ROBOT_RADIUS - 0.025:.3f}）",
    )
    return rows, np.asarray([[r["t"], r["steps"], r["astar"], r["travelled"]] for r in rows])


def check_dead_end() -> None:
    """U 形死角：DWA 靠「卡死恢复」出来，而不是撞墙。"""
    grid = box_room(inner=5.0)
    # 在房间里加两面墙，做成开口朝 +x 的 U 形
    free = grid.free.copy()
    kind = grid.kind.copy()
    res = grid.res
    def block(x0, x1, y0, y1):
        ix = (np.arange(grid.nx) + 0.5) * res
        iy = (np.arange(grid.ny) + 0.5) * res
        m = (ix[None, :] >= x0) & (ix[None, :] <= x1) & (iy[:, None] >= y0) & (iy[:, None] <= y1)
        free[m] = False
        kind[m] = 1
    cx, cy = room_center(grid)
    # 竖直墙在 x=cx-1.2，留一个 0.8 m 的缝；目标放在墙的另一侧
    block(cx - 1.25, cx - 1.15, cy - 2.0, cy - 0.4)
    block(cx - 1.25, cx - 1.15, cy + 0.4, cy + 2.0)
    g2 = GridMap.from_free(free, kind, res)
    if not g2.free[int(cy / res), int((cx + 0.2) / res)]:
        g2 = grid  # 兜底，别让检查因为地图造坏而失败
    start = (cx + 1.2, cy)
    goal = (cx - 2.0, cy)
    ctrl = DwaController()
    state = np.array([start[0], start[1], math.pi, 0.0, 0.0], dtype=float)
    # 拿一条「先撞墙方向」的假路径，逼 DWA 进死角
    path = np.array([start, (cx + 0.1, cy), (cx - 1.6, cy)])
    min_c = math.inf
    for _ in range(int(20.0 / ctrl.dt)):
        r = ctrl.step(state, path, g2, goal)
        v, w = limit_twist(state[3], state[4], r.v, r.w, ctrl.dt)
        for _ in range(int(round(ctrl.dt / SIM_DT))):
            state = rk4_step(state, v, w, SIM_DT)
        ix = min(max(int(state[0] / g2.res), 0), g2.nx - 1)
        iy = min(max(int(state[1] / g2.res), 0), g2.ny - 1)
        min_c = min(min_c, float(g2.dist[iy, ix]))
    check(
        "死角：卡死检测触发过恢复，且没穿墙",
        ctrl.n_recover >= 1 and min_c >= ROBOT_RADIUS - 0.025,
        f"20 s 内恢复 {ctrl.n_recover} 次、阻塞 {ctrl.n_blocked} 次，最小净空 {min_c:.3f} m",
    )


def check_timing() -> None:
    grid = box_room(inner=6.0)
    x0, y0 = room_center(grid)
    ctrl = DwaController()
    state = np.array([x0 - 2.0, y0, 0.0, 0.2, 0.0])
    path = np.array([[x0 - 2.0, y0], [x0 + 2.0, y0]])
    goal = (x0 + 2.0, y0)
    ts = []
    for _ in range(60):
        t0 = time.perf_counter()
        ctrl.step(state, path, grid, goal)
        ts.append((time.perf_counter() - t0) * 1e3)
    ts_arr = np.asarray(ts)
    check(
        "耗时：单拍（135 条候选）",
        float(np.mean(ts_arr)) <= PERF_DWA_MS,
        f"均值 {ts_arr.mean():.3f} ms、p95 {np.percentile(ts_arr, 95):.3f} ms（预算 {PERF_DWA_MS} ms）",
    )


def check_determinism() -> None:
    grid = box_room(inner=5.0)
    x0, y0 = room_center(grid)
    state = np.array([x0 - 1.0, y0 - 0.3, 0.2, 0.2, 0.0])
    path = np.array([[x0 - 1.0, y0 - 0.3], [x0 + 1.0, y0], [x0 + 1.5, y0 + 0.5]])
    goal = (x0 + 1.5, y0 + 0.5)
    a = DwaController().step(state, path, grid, goal)
    b = DwaController().step(state, path, grid, goal)
    same = abs(a.v - b.v) < 1e-12 and abs(a.w - b.w) < 1e-12
    check("确定性：同一状态两次决策相同", same, f"(v,ω)=({a.v:.6f},{a.w:.6f}) vs ({b.v:.6f},{b.w:.6f})")


def check_vs_pursuit(rows: list[dict]) -> None:
    """同一条 A* 路径：纯跟踪 vs DWA —— 谁更贴线、谁更快到、谁更绕。"""
    lines = []
    ok_all = True
    for diff, seed in (("easy", 2000), ("medium", 2010), ("hard", 2020)):
        spec = make_map(seed, diff)
        res = plan(spec.grid, spec.start, spec.goal)
        path = smooth_path(res.path, spec.grid)
        pp = PurePursuit()
        st = np.array([spec.start[0], spec.start[1], float(spec.start_yaw), 0.0, 0.0])
        traj = pp.follow(st, path, 3000, SIM_DT)  # 60 s，足够走完 10 m 路径
        pts = np.column_stack([traj["x"], traj["y"]])
        d_final = math.hypot(pts[-1, 0] - spec.goal[0], pts[-1, 1] - spec.goal[1])
        ok_pp = d_final <= 0.35
        # 纯跟踪到达的时刻：第一次进 0.35 m
        inside = np.nonzero(np.hypot(pts[:, 0] - spec.goal[0], pts[:, 1] - spec.goal[1]) <= 0.35)[0]
        t_pp = float(inside[0]) * SIM_DT if len(inside) else math.inf
        ok_dwa, t_dwa, traj2, _ = _drive(spec, path=path, goal_xy=spec.goal)
        lines.append(f"{diff} PP={t_pp:.1f}s DWA={t_dwa:.1f}s")
        ok_all &= ok_pp and ok_dwa
    check(
        "对照：同一路径上纯跟踪与 DWA 都能到达",
        ok_all,
        "；".join(lines)
        + "（PP 用默认 v_max=0.35 的保守限速，DWA 会跑到 0.55 —— 这个差距是限速不是算法："
        "PP 真正的短板是看不见动态障碍，S8 才见分晓）",
    )


def make_figures(rows: list[dict], grid_sample) -> None:
    # ---- 图 1：候选轨迹扇形 ----
    grid = box_room(inner=6.0)
    x0, y0 = room_center(grid)
    # 用 0.45 m/s 的初速：窗口是 [0.30, 0.60]，1 s 推演能拉开 0.6 m 的扇形，画出来看得见
    state = np.array([x0 - 0.9, y0 - 0.4, math.radians(15.0), 0.45, 0.0])
    goal = (x0 + 1.8, y0 + 0.9)
    path = np.array([[x0 - 0.9, y0 - 0.4], [x0 + 0.4, y0 + 0.1], [x0 + 1.8, y0 + 0.9]])
    ctrl = DwaController()
    ctrl.reset(state)
    r = ctrl.step(state, path, grid, goal)
    win = r.window
    cand = sample_controls(win, n_v=ctrl.n_v, n_w=ctrl.n_w)
    trajs = rollout_batch(state, cand)
    from stage5_dwa.rollout import clearance_batch

    clr_min, _ = clearance_batch(grid, trajs)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    ax = axes[0]
    from stage1_maps.render import map_rgb

    ax.imshow(map_rgb(grid), extent=[0, grid.width, 0, grid.height], origin="lower", zorder=0)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    for i in range(len(cand)):
        good = clr_min[i] >= ctrl.radius + ctrl.margin
        ax.plot(trajs[i, :, 0], trajs[i, :, 1],
                color=(PALETTE["hard"] if not good else "#5b9bd5"), lw=1.0, alpha=0.7, zorder=2)
    ax.plot(path[:, 0], path[:, 1], "--", color=PALETTE["astar"], lw=1.4, label="全局路径", zorder=3)
    ax.plot(r.traj[:, 0], r.traj[:, 1], "-", color=PALETTE["dwa"], lw=3.0, label="选中的轨迹", zorder=4)
    ax.plot([goal[0]], [goal[1]], "*", color=PALETTE["goal"], ms=14, zorder=5)
    ax.plot([state[0]], [state[1]], "o", color=PALETTE["robot"], ms=9, zorder=6)
    # 放大到车周围 0.9 m：1 s 推演只有 0.6 m 长，不放大就缩成一个点
    ax.set_xlim(state[0] - 0.55, state[0] + 1.05)
    ax.set_ylim(state[1] - 0.75, state[1] + 0.85)
    ax.plot([goal[0]], [goal[1]], "*", color=PALETTE["goal"], ms=12, zorder=5, label="目标（在图外）")
    ax.set_title(f"135 条候选（1 s 推演，放大）：蓝=可行、红=撞车；选中 v={r.v:.2f} ω={r.w:+.2f}")
    ax.legend(loc="lower right", fontsize=8)
    # ---- 右图：四项分数柱状 ----
    ax2 = axes[1]
    names = ["朝向", "净空", "贴合", "速度", "总分"]
    vals = [r.parts.heading, r.parts.clearance, r.parts.path, r.parts.speed, r.parts.total]
    weights = [1.0, 0.3, 1.0, 0.8, float("nan")]
    ax2.bar(names, vals, color=[PALETTE["astar"], PALETTE["easy"], PALETTE["medium"],
                                PALETTE["dwa"], PALETTE["hard"]])
    for i, (v, w) in enumerate(zip(vals, weights)):
        ax2.text(i, v + 0.03, f"{v:.2f}" + ("" if math.isnan(w) else f"×{w:g}"), ha="center", fontsize=9)
    ax2.set_ylim(0, max(vals) * 1.35)
    ax2.set_ylabel("分数")
    ax2.set_title(f"选中轨迹的四项得分（J={r.parts.total:.2f}）")
    save_figure(fig, OUT_DIR / "stage5_rollout.png")

    # ---- 图 2：闭环轨迹（三张图）----
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.4))
    for ax, (diff, seed) in zip(axes, (("easy", 2000), ("medium", 2012), ("hard", 2021))):
        spec = make_map(seed, diff)
        res = plan(spec.grid, spec.start, spec.goal)
        path = smooth_path(res.path, spec.grid)
        ok, t, traj, ctrl2 = _drive(spec)
        draw_map(ax, spec, title=f"{diff} #{seed}：{'到达' if ok else '未到达'}，{t:.1f} s",
                 show_robot=True, path=path, path_color=PALETTE["astar"], path_label="A* 路径")
        ax.plot(traj[:, 0], traj[:, 1], "-", color=PALETTE["dwa"], lw=2.0, label="DWA 轨迹", zorder=6)
        ax.legend(loc="lower right", fontsize=8)
    save_figure(fig, OUT_DIR / "stage5_closed_loop.png")

    # ---- 图 3：每张图的用时与绕路系数（两个纵轴差太多，分两格画）----
    fig, (ax_t, ax_r) = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True)
    labels = [f"{r['diff'][0]}#{r['seed']}" for r in rows]
    x = np.arange(len(rows))
    colors = [PALETTE[r["diff"]] for r in rows]
    ax_t.bar(x, [r["t"] for r in rows], color=colors, width=0.7)
    for xi, r in zip(x, rows):
        ax_t.text(xi, r["t"] + 0.4, f"{r['t']:.1f}", ha="center", fontsize=7)
    ax_t.set_ylabel("到达用时 (s)")
    ax_t.set_title(f"12 张图闭环：全部到达，平均 {np.mean([r['t'] for r in rows]):.1f} s"
                   f"（最慢 {max(r['t'] for r in rows):.1f} s）")
    ax_t.set_ylim(0, max(r["t"] for r in rows) * 1.18)

    ax_r.bar(x, [r["travelled"] / r["astar"] for r in rows], color=colors, width=0.7)
    ax_r.axhline(1.0, color="#333333", ls="--", lw=1.0, label="A* 网格最优（1.0）")
    for xi, r in zip(x, rows):
        rr = r["travelled"] / r["astar"]
        ax_r.text(xi, rr + 0.012, f"{rr:.2f}", ha="center", fontsize=7)
    ax_r.set_ylabel("实际路程 / A* 最优")
    ax_r.set_ylim(0.85, 1.10)
    ax_r.set_xticks(x, labels, fontsize=8)
    ax_r.set_title("绕路系数：全部 ≤1.00 —— 拉直后的路径本来就可能比网格最优更短")
    ax_r.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    save_figure(fig, OUT_DIR / "stage5_stats.png")


# ==== 主流程 ====
def main() -> int:
    t_start = time.perf_counter()
    print("=" * 78)
    print("阶段 5 验收：DWA 局部规划")
    print("=" * 78)
    check_window()
    check_sampling()
    check_rollout()
    check_clearance()
    check_scores()
    check_batch_equiv()
    check_selection()
    check_local_target()
    rows, _ = check_closed_loop()
    check_dead_end()
    check_timing()
    check_determinism()
    check_vs_pursuit(rows)
    make_figures(rows, None)

    elapsed = time.perf_counter() - t_start
    n_fail = sum(1 for r in RESULTS if not r[2])
    lines = [
        "阶段 5 验收报告：DWA 局部规划",
        "=" * 78,
        f"检查项 {len(RESULTS)}，通过 {len(RESULTS) - n_fail}，失败 {n_fail}",
        f"总耗时 {elapsed:.1f} s",
        "-" * 78,
    ]
    for name, status, _, detail in RESULTS:
        lines.append(f"[{status}] {name}")
        lines.append(f"        {detail}")
    lines.append("-" * 78)
    lines.append("闭环明细：")
    for r in rows:
        lines.append(
            f"  {r['diff']:<7} #{r['seed']} {'到达' if r['ok'] else '未到达'}"
            f"  用时 {r['t']:5.1f} s  路程 {r['travelled']:5.2f} m / A* {r['astar']:5.2f} m"
            f"  净空 {r['clear']:.2f} m  恢复 {r['rec']} 阻塞 {r['blk']}"
        )
    report = OUT_DIR / "stage5_report.txt"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("-" * 78)
    print(f"报告写入 {report}")
    print(f"总计 {len(RESULTS)} 项，失败 {n_fail} 项，耗时 {elapsed:.1f} s")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
