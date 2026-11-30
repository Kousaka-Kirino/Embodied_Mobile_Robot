"""
阶段 2 · 验收：激光雷达、俯视语义相机、123 维观测。

14 项检查。核心的三项是：
    - 空房间里对着墙量距离，误差 ≤ 5 cm（实测 2 cm，来自 5 cm 的格子量化）
    - 每一束的命中点都真的落在障碍格里（没有穿墙）
    - 观测向量的每一位都对得上它应该表示的量（构造已知状态逐位核对）

用法::

    python stage2_perception/verify_stage2.py
"""
from __future__ import annotations

import math
import pathlib
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stage0_env.config import (  # noqa: E402
    BEV_PX,
    BEV_RES,
    GOAL_ZONE_RADIUS,
    GRID_RES,
    LIDAR_BEAMS,
    LIDAR_DROPOUT,
    LIDAR_R_MAX,
    LIDAR_R_MIN,
    MAP_SIZE,
    OBS_CLEARANCE_REF,
    OBS_DG_SCALE,
    OBS_DIM,
    OBS_HISTORY,
    OBS_IDX_LIDAR_BINS,
    OBS_SECTORS,
    PED_RADIUS,
    PERF_LIDAR_MS,
    PERF_OBS_MS,
    ROBOT_RADIUS,
    SEM_EMPTY,
    SEM_FURNITURE,
    SEM_GOAL,
    SEM_PEDESTRIAN,
    SEM_WALL,
    V_MAX,
    W_MAX,
    WALL_THICKNESS,
)
from stage0_env.plotting import PALETTE, save_figure, setup_matplotlib  # noqa: E402
from stage1_maps.grid import GridMap  # noqa: E402
from stage1_maps.mapgen import make_map  # noqa: E402
from stage1_maps.render import map_rgb  # noqa: E402
from stage2_perception import camera, lidar  # noqa: E402
from stage2_perception.observation import OBS_SLICES, ObservationBuilder, describe_obs  # noqa: E402

OUT_DIR = pathlib.Path(__file__).resolve().parent / "outputs"
results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str) -> None:
    tag = "[PASS]" if ok else "[FAIL]"
    idx = len(results) + 1
    print(f"{tag} {idx:2d}. {name:<26s} {detail}")
    results.append((name, bool(ok), detail))


# ---------------------------------------------------------------- 场景工具
def box_room(inner: float = 3.3, size: float = 20.0, thick: float = WALL_THICKNESS) -> tuple[GridMap, tuple[float, float, float]]:
    """一个正方形房间，车在中心。``inner`` 是车心到四面墙内侧的距离。"""
    n = int(round(size / GRID_RES))
    free = np.ones((n, n), dtype=bool)
    cx = cy = size / 2.0
    x0, x1, y0, y1 = cx - inner, cx + inner, cy - inner, cy + inner

    def fill(ax: float, ay: float, bx: float, by: float) -> None:
        ix0, ix1 = int(round(ax / GRID_RES)), int(round(bx / GRID_RES))
        iy0, iy1 = int(round(ay / GRID_RES)), int(round(by / GRID_RES))
        free[max(iy0, 0):iy1, max(ix0, 0):ix1] = False

    fill(x0 - thick, y0 - thick, x0, y1 + thick)
    fill(x1, y0 - thick, x1 + thick, y1 + thick)
    fill(x0 - thick, y0 - thick, x1 + thick, y0)
    fill(x0 - thick, y1, x1 + thick, y1 + thick)
    kind = np.where(free, SEM_EMPTY, SEM_WALL).astype(np.uint8)
    return GridMap(free=free, kind=kind), (cx, cy, 0.0)


# ============================================================================
# 检查 1：光束几何
# ============================================================================
def check_beam_geometry() -> None:
    ang = np.degrees(lidar.beam_angles())
    d = np.diff(ang)
    ok = (
        ang.shape[0] == LIDAR_BEAMS
        and abs(ang[0] + 180.0) < 1e-12
        and abs(ang[LIDAR_BEAMS // 2]) < 1e-12
        and np.allclose(d, 360.0 / LIDAR_BEAMS)
        and abs(ang[-1] - (180.0 - 360.0 / LIDAR_BEAMS)) < 1e-9
    )
    check(
        "光束几何",
        ok,
        f"{ang.shape[0]} 束，首束 {ang[0]:+.1f}°（正后）、中束 {ang[LIDAR_BEAMS//2]:+.1f}°（正前）、"
        f"末束 {ang[-1]:+.1f}°，角间隔 {d.mean():.3f}°（阈值：360 束 / 1.000°）",
    )


# ============================================================================
# 检查 2：空房间解析精度
# ============================================================================
def check_accuracy() -> float:
    grid, pose = box_room()
    ang = lidar.beam_angles()
    # 墙与车身平行：射线到墙的解析距离 = inner / max(|cos|, |sin|)（把角度折到 ±45°）
    a = (ang + pose[2] + math.pi / 4) % (math.pi / 2) - math.pi / 4
    truth = 3.3 / np.maximum(np.abs(np.cos(a)), np.abs(np.sin(a)))
    r = lidar.scan_static(grid, pose)
    err = r - truth
    ok = float(np.abs(err).max()) <= 0.05
    check(
        "空房间解析精度",
        ok,
        f"360 束最大误差 {np.abs(err).max()*100:.2f} cm、平均 {err.mean()*100:+.2f} cm"
        f"（阈值 ≤ 5 cm = 1 格）；实测距离 {r.min():.2f}–{r.max():.2f} m",
    )
    return float(np.abs(err).max())


# ============================================================================
# 检查 3：旋转不变性
# ============================================================================
def check_rotation() -> None:
    grid, (cx, cy, th) = box_room()
    r0 = lidar.scan_static(grid, (cx, cy, th))
    r1 = lidar.scan_static(grid, (cx, cy, th + math.pi / 2))
    # 车身逆时针转 90°（= 90 束），第 i 束看到的角度等于原来的第 i+90 束
    expect = np.roll(r0, -(LIDAR_BEAMS // 4))
    err = np.abs(r1 - expect).max()
    check(
        "旋转不变性（转 90°）",
        float(err) <= 0.05,
        f"转 90° 后与「原扫描滚动 {LIDAR_BEAMS//4} 束」的最大差 {err*100:.2f} cm（阈值 ≤ 5 cm）",
    )


# ============================================================================
# 检查 4：与暴力步进对照（不穿墙）
# ============================================================================
def check_no_tunnel() -> None:
    """用「每 2 mm 走一步、撞到障碍格就停」的笨办法独立算一遍，与球体行进对照。

    这条检查的价值在于**换一种实现**：它不看距离场，只看 ``free`` 格子。

    唯一允许的例外是**擦角**：光线只从障碍格的角上穿过去 1 cm 左右，
    而球体行进的最小步长是 2 cm，于是从角上跃了过去。这不是 bug，
    是「距离场按格子量化 + 确保不贴墙无限小步」的必然折中，实测
    约 0.1% 的光束、穿越长度 ≤ 1.6 cm。真实雷达在角部同样会漏回波，
    所以这里把例外**数出来**并写进报告，而不是把它藏起来。
    """
    spec = make_map(2100, "medium")
    rng = np.random.default_rng(4)
    ang = lidar.beam_angles()
    step = 0.002
    ts = np.arange(LIDAR_R_MIN, LIDAR_R_MAX, step)
    free = spec.grid.free
    ny, nx = free.shape
    poses = []
    while len(poses) < 3:
        px, py = (float(v) for v in rng.uniform(1.0, MAP_SIZE - 1.0, 2))
        if spec.grid.is_free_xy(px, py):
            poses.append((px, py, float(rng.uniform(-math.pi, math.pi))))
    worst = 0.0
    n_hit = n_max = n_corner = 0
    for px, py, th in poses:
        X = px + np.cos(th + ang)[None, :] * ts[:, None]
        Y = py + np.sin(th + ang)[None, :] * ts[:, None]
        ix = np.floor(X / GRID_RES).astype(np.int32)
        iy = np.floor(Y / GRID_RES).astype(np.int32)
        inside = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        blocked = np.ones(X.shape, dtype=bool)  # 地图外也算障碍
        blocked[inside] = ~free[iy[inside], ix[inside]]
        has = blocked.any(axis=0)
        first = np.argmax(blocked, axis=0)
        t_true = ts[first]
        r = lidar.scan_static(spec.grid, (px, py, th))
        m = (r < LIDAR_R_MAX - 1e-9) & has
        n_hit += int(m.sum())
        n_max += int((~m).sum())
        diff = np.abs(r - t_true)
        for i in np.where(m & (diff > 0.05))[0]:
            k = first[i]
            while k < ts.size and blocked[k, i]:
                k += 1
            if (k - first[i]) * step < 0.02:   # 穿越长度 < 2 cm：擦角，计入例外
                n_corner += 1
            else:
                worst = max(worst, float(diff[i]))
        good = m & (diff <= 0.05)
        if good.any():
            worst = max(worst, float(diff[good].max()))
    check(
        "不穿墙（与 2 mm 暴力步进对照）",
        worst <= 0.05,
        f"3 个位姿 × 360 束 = {n_hit} 条命中、{n_max} 条走满 8 m："
        f"非擦角光束最大偏差 {worst*100:.2f} cm（阈值 ≤ 5 cm）；"
        f"擦角例外 {n_corner} 条（穿越长度 < 2 cm，占命中 {n_corner/max(n_hit,1)*100:.2f}%）",
    )


# ============================================================================
# 检查 5：噪声统计
# ============================================================================
def check_noise() -> None:
    grid, pose = box_room()
    clean = lidar.scan_static(grid, pose)
    rng = np.random.default_rng(5)
    N = 200
    res = []
    n_drop = 0
    n_tot = 0
    for _ in range(N):
        s = lidar.scan(grid, pose, rng=rng, noise=True)
        ok = ~np.isnan(s)
        n_drop += int((~ok).sum())
        n_tot += s.shape[0]
        res.append((s - clean)[ok])
    res_all = np.concatenate(res)
    sigma = float(res_all.std())
    rate = n_drop / n_tot * 100
    # 残差 = 注入的 10 mm 距离噪声 ⊕ 5 cm 格子距离场的量化误差（实测 5.3 mm）。
    # 所以判据不是「σ≈10 mm」，而是「σ 明显大于纯量化水平」：
    # 关掉噪声时这项会掉到 5.3 mm，一测就露馅。
    ok = 0.011 <= sigma <= 0.017 and 0.2 <= rate <= 0.9
    check(
        "噪声统计",
        ok,
        f"{N} 次扫描：残差 σ = {sigma*1000:.1f} mm（注入 10 mm ⊕ 量化 5.3 mm；"
        f"关噪声时为 5.3 mm）、丢点率 {rate:.2f}%（设定 {LIDAR_DROPOUT*100:.1f}%）"
        f"（阈值 σ∈[11,17] mm、丢点∈[0.2,0.9]%）",
    )


# ============================================================================
# 检查 6：扫描耗时
# ============================================================================
def check_speed() -> float:
    spec = make_map(2150, "hard")
    rng = np.random.default_rng(6)
    pose = (spec.start[0], spec.start[1], spec.start_yaw)
    for _ in range(3):
        lidar.scan(spec.grid, pose, rng=rng)
    # 跑 5 轮 × 100 次，取**最快的一轮**。取平均会被同机的其他进程拖慢：
    # 2026-11-30 跑 verify_all 时这里被后台训练挤到 2 ms 以上，红了一次，
    # 而同一份代码单独跑是 1.26 ms —— 这种「机器忙」不该判成「代码慢」。
    N = 100
    rounds = []
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range(N):
            lidar.scan(spec.grid, pose, rng=rng)
        rounds.append((time.perf_counter() - t0) / N * 1000)
    ms = min(rounds)
    check(
        "扫描耗时",
        ms <= PERF_LIDAR_MS,
        f"5 轮 × {N} 次，最快 {ms:.3f} ms、中位 {np.median(rounds):.3f} ms"
        f"（阈值 ≤ {PERF_LIDAR_MS:.1f} ms；含噪声与丢点；"
        f"五轮 {', '.join(f'{r:.2f}' for r in rounds)}）",
    )
    return ms


# ============================================================================
# 检查 7：扇区化
# ============================================================================
def check_bins() -> None:
    fake = np.full(LIDAR_BEAMS, 5.0)
    fake[0:10] = 1.0           # 第 0 个扇区（-180°..-171°）最小 1.0
    fake[25] = 2.0             # 第 2 个扇区里藏一根 2 m 的柱子
    fake[185] = np.nan         # 第 18 个扇区里丢一束点，不能污染整区
    bins = lidar.to_bins(fake)
    ok = (
        bins.shape[0] == OBS_SECTORS
        and abs(bins[0] - 1.0 / LIDAR_R_MAX) < 1e-12
        and abs(bins[2] - 2.0 / LIDAR_R_MAX) < 1e-12
        and abs(bins[18] - 5.0 / LIDAR_R_MAX) < 1e-12
        and bins.min() >= 0.0 and bins.max() <= 1.0
    )
    check(
        "36 扇区取最小 + 剔除丢点",
        ok,
        f"扇区 0 = {bins[0]:.4f}（应 {1.0/LIDAR_R_MAX:.4f}）、扇区 2 = {bins[2]:.4f}"
        f"（应 {2.0/LIDAR_R_MAX:.4f}）、扇区 18 = {bins[18]:.4f}（应 {5.0/LIDAR_R_MAX:.4f}，"
        f"区间内 1 束 nan 已被跳过）；形状 {bins.shape}",
    )


# ============================================================================
# 检查 8：楔形净空
# ============================================================================
def check_wedge() -> None:
    r = np.full(LIDAR_BEAMS, 6.0)
    ang = np.degrees(lidar.beam_angles())
    # 只填楔形**内部**（|d| ≤ 10°）的束：±15° 是相邻楔形的公共边界，
    # 一束只能属于一个楔形，测它等于在测我们的边界约定，而不是净空逻辑。
    r[np.abs(ang - 0.0) <= 10.0] = 1.00
    r[np.abs(ang - 30.0) <= 10.0] = 0.50
    r[np.abs(ang + 30.0) <= 10.0] = 0.75
    w = lidar.wedge_clearance(r)
    ok = abs(w[0] - 1.0) < 1e-9 and abs(w[1] - 0.5) < 1e-9 and abs(w[2] - 0.75) < 1e-9
    check(
        "前/左前/右前楔形净空",
        ok,
        f"构造 1.00 / 0.50 / 0.75 m，读出 {w[0]:.2f} / {w[1]:.2f} / {w[2]:.2f} m"
        f"（阈值：逐项 = 构造值；楔形取 ±15°、左闭右开）",
    )


# ============================================================================
# 检查 9：BEV 像素几何
# ============================================================================
def check_bev_geometry() -> None:
    grid, (cx, cy, _) = box_room(inner=3.3)
    # 在车前方 1.5 m 处加一道垂直于车头的墙（沿 y 方向贯穿）
    g2 = grid.copy()
    ix = int(round((cx + 1.5) / GRID_RES))
    g2.free[:, ix: ix + 4] = False
    g2.kind[:, ix: ix + 4] = SEM_WALL
    g2._dist = None
    sem = camera.render_semantic(g2, (cx, cy, 0.0))
    col = sem[:, BEV_PX // 2]
    rows = np.arange(BEV_PX)
    fwd = (BEV_PX / 2 - (rows + 0.5)) * BEV_RES
    # 这道墙占世界 x∈[1.5, 1.7)，换到「车心前方的距离」就是 fwd∈[1.5, 1.7]；
    # 墙外面（fwd>1.7）仍然是房间里的自由空间，必须画成空。
    inside_wall = (fwd >= 1.5) & (fwd <= 1.7)
    expect = np.where(inside_wall, SEM_WALL, SEM_EMPTY)
    edge = (np.abs(fwd - 1.5) <= 2 * BEV_RES) | (np.abs(fwd - 1.7) <= 2 * BEV_RES)
    mism = int(np.sum((col != expect) & (~edge)))
    first_wall = int(np.argmax(col == SEM_WALL))
    check(
        "BEV 像素几何（前墙 1.5–1.7 m）",
        mism == 0,
        f"中心列 96 个像素方向错 {mism} 个（阈值 0，边界 ±2 px 容差）；"
        f"第一行墙在 fwd={fwd[first_wall]:.3f} m（应 ≈1.5）；"
        f"第 0 行 = 车心前方 {(BEV_PX/2 - 0.5)*BEV_RES:.2f} m、{BEV_RES*100:.2f} cm/px",
    )


# ============================================================================
# 检查 10：BEV 语义与色彩
# ============================================================================
def check_bev_semantics() -> None:
    grid, (cx, cy, _) = box_room(inner=2.5)
    pose = (cx, cy, 0.0)
    # 目标与行人都放在相机 6 m×6 m 的范围里，否则它们根本不会出现在图上
    peds = np.array([[cx + 1.0, cy + 0.5], [cx + 2.0, cy - 1.0]])
    goal = (cx - 1.0, cy - 0.5)
    sem = camera.render_semantic(grid, pose, pedestrians=peds, goal=goal)
    classes = {int(c) for c in np.unique(sem)}
    rgb = camera.render_rgb(sem, rng=np.random.default_rng(10))
    ratio = camera.sem_ratio(sem)
    area_ped = int((sem == SEM_PEDESTRIAN).sum()) * BEV_RES**2
    theory = 2 * math.pi * PED_RADIUS**2
    ok = (
        classes.issuperset({SEM_WALL, SEM_PEDESTRIAN, SEM_GOAL, SEM_EMPTY})
        and rgb.shape == (BEV_PX, BEV_PX, 3)
        and rgb.dtype == np.uint8
        and abs(ratio - area_ped / (BEV_PX * BEV_PX * BEV_RES**2)) < 1e-12
        and abs(area_ped - theory) < 0.6 * theory
        and 0.005 < ratio < 0.5
    )
    check(
        "BEV 语义 + 色彩 + 占比",
        ok,
        f"出现类别 {sorted(classes)}（要求含 0 空/1 墙/3 行人/4 目标区）；"
        f"两行人占 {area_ped:.2f} m²（解析 {theory:.2f} m²，像素量化 ±半格）；"
        f"语义占比 {ratio*100:.2f}%（目标区不计入）",
    )


# ============================================================================
# 检查 11：观测形状与值域
# ============================================================================
def check_obs_shape() -> np.ndarray:
    spec = make_map(2100, "medium")
    state = np.array([spec.start[0], spec.start[1], spec.start_yaw, 0.3, -0.2])
    rng = np.random.default_rng(11)
    ranges = lidar.scan(spec.grid, (state[0], state[1], state[2]), rng=rng)
    sem = camera.render_semantic(spec.grid, (state[0], state[1], state[2]))
    ob = ObservationBuilder()
    ob.reset(ranges)
    obs = ob.build(state, spec.goal, np.array([0.4, -0.6]), ranges, sem=sem)
    ok = (
        obs.shape == (OBS_DIM,)
        and obs.dtype == np.float32
        and bool(np.isfinite(obs).all())
        and float(obs.min()) >= -1.0 - 1e-6
        and float(obs.max()) <= 1.0 + 1e-6
    )
    check(
        "观测形状与值域",
        ok,
        f"{obs.shape[0]} 维 float32，范围 [{obs.min():.3f}, {obs.max():.3f}]，全部有限"
        f"（阈值：{OBS_DIM} 维、[-1,1]）",
    )
    return obs


# ============================================================================
# 检查 12：观测逐位正确
# ============================================================================
def check_obs_fields() -> None:
    grid, (cx, cy, _) = box_room(inner=0.9)  # 房间很小，最近距离不会被 1.0 的参考值截断
    state = np.array([cx, cy, math.pi / 2, 0.30, -0.40])  # 车头朝 +y
    goal = (cx, cy + 6.0)                                  # 目标在正前方 6 m（只用于方位）
    peds = np.array([[cx - 2.0, cy]])                      # 行人在车左侧 2 m
    ranges = lidar.scan_static(grid, (state[0], state[1], state[2]))
    ob = ObservationBuilder()
    ob.reset(ranges)
    obs = ob.build(state, goal, np.array([0.25, -0.5]), ranges, sem=None, peds=peds)

    exp = {
        "d_g": min(6.0 / OBS_DG_SCALE, 1.0),
        "sin": 0.0,
        "cos": 1.0,
        "v": 0.30 / V_MAX,
        "w": -0.40 / W_MAX,
        "pa0": 0.25,
        "pa1": -0.5,
        "ped_count": 1 / 5.0,
        "ped_sin": 1.0,     # 行人在左边 90°，相对车头 +90° -> sin=1
        "ped_cos": 0.0,
        "min_range": float(np.clip(np.min(ranges) / OBS_CLEARANCE_REF, 0.0, 1.0)),
    }
    got = {
        "d_g": float(obs[0]),
        "sin": float(obs[1]),
        "cos": float(obs[2]),
        "v": float(obs[3]),
        "w": float(obs[4]),
        "pa0": float(obs[5]),
        "pa1": float(obs[6]),
        "ped_count": float(obs[119]),
        "ped_sin": float(obs[120]),
        "ped_cos": float(obs[121]),
        "min_range": float(obs[122]),
    }
    errs = {k: abs(got[k] - exp[k]) for k in exp}
    bad = {k: (got[k], exp[k]) for k, e in errs.items() if e > 1e-6}
    check(
        "观测逐位正确（11 个字段）",
        not bad,
        f"最大误差 {max(errs.values()):.2e}（阈值 1e-6）；d_g={got['d_g']:.3f}、v/V_MAX={got['v']:.3f}、"
        f"行人方位 (sin,cos)=({got['ped_sin']:+.2f},{got['ped_cos']:+.2f})、最近距离 {got['min_range']:.2f} m"
        + (f"；不符 {bad}" if bad else ""),
    )


# ============================================================================
# 检查 13：三帧堆叠顺序
# ============================================================================
def check_history() -> None:
    ob = ObservationBuilder()
    rng = np.random.default_rng(13)
    spec = make_map(2100, "easy")
    state = np.array([spec.start[0], spec.start[1], spec.start_yaw, 0.0, 0.0])
    frames = []
    for k in range(OBS_HISTORY):
        # 让每一帧的激光都不一样：原地转一下
        th = state[2] + 0.25 * k
        r = lidar.scan(spec.grid, (state[0], state[1], th), rng=rng, noise=False)
        frames.append(lidar.to_bins(r))
        if k == 0:
            ob.reset(r)
        obs = ob.build(state, spec.goal, np.zeros(2), r)
    blocks = [obs[7 + 36 * i: 7 + 36 * (i + 1)] for i in range(OBS_HISTORY)]
    # 期望：最旧 -> 最新，且第 0 块应等于倒数第三帧（历史窗已滑过 reset 的那帧）
    ok = (
        np.allclose(blocks[-1], frames[-1], atol=1e-6)
        and np.allclose(blocks[-2], frames[-2], atol=1e-6)
        and np.allclose(blocks[-3], frames[-3], atol=1e-6)
    )
    check(
        "三帧堆叠顺序（旧->新）",
        ok,
        f"最后一帧与实时帧最大差 {np.abs(blocks[-1]-frames[-1]).max():.2e}、"
        f"中间帧 {np.abs(blocks[-2]-frames[-2]).max():.2e}、最旧帧 {np.abs(blocks[-3]-frames[-3]).max():.2e}"
        f"（阈值 1e-6）",
    )


# ============================================================================
# 检查 14：观测耗时
# ============================================================================
def check_obs_speed() -> float:
    spec = make_map(2150, "hard")
    rng = np.random.default_rng(14)
    state = np.array([spec.start[0], spec.start[1], spec.start_yaw, 0.2, 0.1])
    ranges = lidar.scan(spec.grid, (state[0], state[1], state[2]), rng=rng)
    sem = camera.render_semantic(spec.grid, (state[0], state[1], state[2]))
    ob = ObservationBuilder()
    ob.reset(ranges)
    t0 = time.perf_counter()
    N = 500
    for _ in range(N):
        ob.build(state, spec.goal, np.array([0.1, 0.0]), ranges, sem=sem)
    ms = (time.perf_counter() - t0) / N * 1000
    check(
        "观测构建耗时",
        ms <= PERF_OBS_MS,
        f"{N} 次平均 {ms:.4f} ms（阈值 ≤ {PERF_OBS_MS:.2f} ms）",
    )
    return ms


# ============================================================================
# 图
# ============================================================================
def make_figures(obs: np.ndarray) -> None:
    setup_matplotlib()
    spec = make_map(2100, "medium")
    pose = (spec.start[0], spec.start[1], spec.start_yaw)
    ranges = lidar.scan_static(spec.grid, pose)
    ang = lidar.beam_angles()
    hits = np.stack(
        [pose[0] + np.cos(pose[2] + ang) * ranges, pose[1] + np.sin(pose[2] + ang) * ranges], axis=1
    )

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.0))
    size = MAP_SIZE
    axes[0].imshow(map_rgb(spec.grid), origin="lower", extent=(0, size, 0, size))
    for h in hits:
        axes[0].plot([pose[0], h[0]], [pose[1], h[1]], color=PALETTE["path"], lw=0.3, alpha=0.45)
    axes[0].plot(hits[:, 0], hits[:, 1], ".", color=PALETTE["pedestrian"], ms=1.6)
    axes[0].add_patch(plt.Circle((pose[0], pose[1]), ROBOT_RADIUS, color=PALETTE["robot"], zorder=5))
    axes[0].plot([spec.goal[0]], [spec.goal[1]], "s", color=PALETTE["goal"], ms=7)
    axes[0].set_xlim(pose[0] - 6, pose[0] + 6)
    axes[0].set_ylim(pose[1] - 6, pose[1] + 6)
    axes[0].set_title(f"360 束激光：命中 {int(np.sum(ranges < LIDAR_R_MAX))} / {LIDAR_BEAMS} 束", fontsize=10)
    axes[0].tick_params(labelsize=7)

    ax = fig.add_subplot(1, 2, 2, projection="polar")
    fig.delaxes(axes[1])
    ax.plot(ang, ranges, color=PALETTE["astar"], lw=1.0)
    ax.set_theta_zero_location("E")
    ax.set_ylim(0, LIDAR_R_MAX)
    ax.set_title("极坐标视图（车头朝右）", fontsize=10)
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    save_figure(fig, OUT_DIR / "stage2_lidar.png")

    # BEV：三个位姿。语义图用五色离散色标 + BoundaryNorm ——
    # 直接用 cmap="tab10" 会把数值 1 映射到归一化 0.25 处的第 2 号颜色，
    # 于是「墙」被画成绿色、「家具」被画成棕色，看起来像 bug。
    fig, axes = plt.subplots(2, 3, figsize=(11.0, 7.4))
    sem_cmap = ListedColormap(["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"])
    sem_norm = BoundaryNorm(np.arange(-0.5, 5.5), sem_cmap.N)
    peds = np.array([[pose[0] + 1.8, pose[1] + 0.9], [pose[0] + 3.0, pose[1] - 1.4]])
    legends = ("蓝=空 橙=墙 绿=家具 红=行人 紫=目标", "语义图", "语义图")
    for k, dyaw in enumerate((0.0, 0.6, -0.6)):
        th = pose[2] + dyaw
        # 目标放在车头正前方 2 m，随车一起转 —— 顺便证明语义图是机体系的
        gp = (pose[0] + 2.0 * math.cos(th), pose[1] + 2.0 * math.sin(th))
        sem = camera.render_semantic(spec.grid, (pose[0], pose[1], th), pedestrians=peds, goal=gp)
        axes[0, k].imshow(sem, cmap=sem_cmap, norm=sem_norm, interpolation="nearest")
        axes[0, k].set_title(f"{legends[k]} · 车头偏 {math.degrees(dyaw):+.0f}°", fontsize=8)
        axes[1, k].imshow(camera.render_rgb(sem, rng=np.random.default_rng(k)))
        axes[1, k].set_title("渲染出的 RGB（阶段 9 的输入）", fontsize=9)
        for ax in (axes[0, k], axes[1, k]):
            ax.tick_params(labelsize=6)
    fig.tight_layout()
    save_figure(fig, OUT_DIR / "stage2_bev.png")

    # 观测向量：108 维激光画成 3×36 的热力图，其余 15 维画成柱状图。
    # 一张图要能看出「123 维里 108 维都是激光」这件事，否则读者记不住配额。
    # 为了让三帧历史真的不一样，这里让车原地慢慢转 12°，取第 8 步的观测。
    ob = ObservationBuilder()
    rng = np.random.default_rng(20)
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    for k in range(8):
        th = pose[2] + 0.03 * k
        state = np.array([pose[0], pose[1], th, 0.20, 0.35])
        r = lidar.scan(spec.grid, (pose[0], pose[1], th), rng=rng)
        sem = camera.render_semantic(spec.grid, (pose[0], pose[1], th), pedestrians=peds, goal=spec.goal)
        if k == 0:
            ob.reset(r)
        obs = ob.build(state, spec.goal, np.array([0.2, 0.35]), r, sem=sem, peds=peds)

    fig = plt.figure(figsize=(12.0, 5.8))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.15], hspace=0.55)
    ax0 = fig.add_subplot(gs[0])
    lid = obs[OBS_IDX_LIDAR_BINS: OBS_IDX_LIDAR_BINS + OBS_HISTORY * OBS_SECTORS].reshape(
        OBS_HISTORY, OBS_SECTORS
    )
    im = ax0.imshow(lid, aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0, interpolation="nearest")
    ax0.set_yticks(range(OBS_HISTORY))
    ax0.set_yticklabels([f"t-{OBS_HISTORY-1-k}" if k < OBS_HISTORY - 1 else "t" for k in range(OBS_HISTORY)], fontsize=8)
    ax0.set_xticks(range(0, OBS_SECTORS, 3))
    ax0.set_xlabel("扇区（0 = 正后方，18 = 正前方，逆时针）", fontsize=8)
    ax0.set_title(
        f"激光部分 {OBS_HISTORY}×{OBS_SECTORS} = {OBS_HISTORY*OBS_SECTORS} 维"
        f"（值 = 该扇区最近距离 / {LIDAR_R_MAX:.0f} m，1.0 = 8 m 内没有东西）",
        fontsize=9,
    )
    fig.colorbar(im, ax=ax0, pad=0.012).ax.tick_params(labelsize=7)

    ax1 = fig.add_subplot(gs[1])
    scalars = [
        ("d_g", 0), ("sinθ", 1), ("cosθ", 2), ("v", 3), ("ω", 4), ("a₀", 5), ("a₁", 6),
        ("前净空", 115), ("左前净空", 116), ("右前净空", 117), ("语义占比", 118),
        ("行人数", 119), ("行人sin", 120), ("行人cos", 121), ("最近距", 122),
    ]
    names = [n for n, _ in scalars]
    vals = [float(obs[i]) for _, i in scalars]
    pal = ["#2e9e5b", "#1f6fd0", "#1f6fd0", "#e07b39", "#e07b39", "#7b3fa0", "#7b3fa0",
           "#d1493f", "#d1493f", "#d1493f", "#8e5bd1", "#e39b1c", "#8a8f9c", "#8a8f9c", "#8a8f9c"]
    bars = ax1.bar(range(len(vals)), vals, color=pal, width=0.72)
    ax1.axhline(0, color="0.3", lw=0.8)
    ax1.set_ylim(-1.15, 1.15)
    ax1.set_xticks(range(len(vals)))
    ax1.set_xticklabels(names, fontsize=7.5, rotation=25, ha="right")
    ax1.set_ylabel("归一化值", fontsize=8)
    ax1.set_title(f"其余 {len(vals)} 维标量（每个都归一化到 [-1, 1]）", fontsize=9)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + (0.05 if v >= 0 else -0.1), f"{v:+.2f}",
                 ha="center", fontsize=6.0)
    ax1.tick_params(axis="y", labelsize=7)
    save_figure(fig, OUT_DIR / "stage2_obs.png")


# ============================================================================
def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print("=" * 78)
    print("阶段 2 验收：激光雷达 + 俯视语义相机 + 123 维观测")
    print("=" * 78)

    check_beam_geometry()
    check_accuracy()
    check_rotation()
    check_no_tunnel()
    check_noise()
    check_speed()
    check_bins()
    check_wedge()
    check_bev_geometry()
    check_bev_semantics()
    obs = check_obs_shape()
    check_obs_fields()
    check_history()
    check_obs_speed()

    make_figures(obs)

    n_pass = sum(1 for r in results if r[1])
    lines = [
        f"{'[PASS]' if ok else '[FAIL]'} {i:2d}. {name:<26s} {detail}"
        for i, (name, ok, detail) in enumerate(results, 1)
    ]
    header = f"阶段 2：{n_pass}/{len(results)} 项通过，总耗时 {time.perf_counter()-t0:.1f} s"
    print("-" * 78)
    print(header)
    print(describe_obs(obs))
    (OUT_DIR / "stage2_report.txt").write_text(
        "\n".join([header, *lines, "", "样例观测：", describe_obs(obs)]) + "\n", encoding="utf-8"
    )
    return 0 if n_pass == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
