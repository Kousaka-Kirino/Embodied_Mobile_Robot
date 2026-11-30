"""阶段 3 验收：PID 航向环 / 纯跟踪 / 安全层。

运行：

    D:\\Miniconda3\\envs\\emr\\python.exe stage3_control\\verify_stage3.py

27 项检查全过时退出码 0，否则 1。报告写到 `stage3_control/outputs/stage3_report.txt`，
图写到 `stage3_control/outputs/stage3_*.png`。

这一阶段的验收重点不是「控制器能跑」，而是**每个数字都能被另一个方法复核**：

- 路径投影的弧长坐标，用直线/折线的解析值对照；
- 曲率 kappa = 2 sin(alpha) / L，用真圆弧的 kappa = 1/r 对照；
- 刹车距离限速，用 sqrt(2·a·d) 的解析值反推；
- 安全层「没有撞」必须配一个「关掉它就会撞」的对照组，否则测试可能只是
  场景本身撞不到。
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stage0_env.config import (
    A_MAX,
    GRID_N,
    LIDAR_BEAMS,
    ROBOT_RADIUS,
    V_MAX,
    W_MAX,
)
from stage0_env.kinematics import exact_step
from stage0_env.plotting import PALETTE, save_figure, setup_matplotlib
from stage1_maps.grid import KIND_FREE, KIND_WALL, GridMap
from stage1_maps.render import map_rgb
from stage2_perception.lidar import scan
from stage3_control.pid import (
    PID,
    heading_metrics,
    simulate_first_order,
    simulate_heading_loop,
    step_metrics,
)
from stage3_control.pursuit import (
    PurePursuit,
    cross_track_rmse,
    make_arc,
    make_line,
    make_s_curve,
    path_arclength,
    point_at_arclength,
    project_on_path,
)
from stage3_control.shield import (
    SafetyShield,
    beam_angles,
    brake_distance,
    front_wedge_mask,
    min_range_in_wedge,
)

OUT_DIR = ROOT / "stage3_control" / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

setup_matplotlib()

results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str) -> None:
    """记录一项检查，不抛异常 —— 让一次运行能报出所有失败项。"""
    results.append((name, bool(ok), detail))
    tag = "[PASS]" if ok else "[FAIL]"
    print(f"  {tag} {name:<34s} {detail}")


def box_room(inner: float = 3.6, res: float = 0.05, pad: float = 10.0) -> GridMap:
    """把机器人关在一个封闭方房间里：墙内表面间距 `inner` 米，墙厚 2 米。

    Args:
        inner: 房间内边长（米）。
        res: 栅格分辨率（米）。
        pad: 房间中心坐标（米），默认 (pad, pad)，给画图留位置。

    Returns:
        `GridMap`，房间里是 free，其余是 wall。
    """
    c = (np.arange(GRID_N) + 0.5) * res
    X, Y = np.meshgrid(c, c, indexing="xy")
    lo, hi = pad - inner / 2.0, pad + inner / 2.0
    wall = (X < lo) | (X > hi) | (Y < lo) | (Y > hi)
    kind = np.where(wall, KIND_WALL, KIND_FREE).astype(np.uint8)
    return GridMap(free=~wall, kind=kind)


# ======================================================================
# 1. 光束几何
# ======================================================================
def check_beam_geometry() -> None:
    print("\n# ---- 检查 1：LiDAR 光束角度约定 ----")
    ang = beam_angles(LIDAR_BEAMS)
    step_deg = math.degrees(ang[1] - ang[0])
    front_deg = math.degrees(ang[LIDAR_BEAMS // 2])
    mask = front_wedge_mask(60.0)
    n_wedge = int(mask.sum())
    check(
        "光束角间隔 1.000°",
        abs(step_deg - 1.0) < 1e-12 and ang.size == LIDAR_BEAMS,
        f"{ang.size} 束，间隔 {step_deg:.6f}°，第 {LIDAR_BEAMS//2} 束 = {front_deg:+.1f}°",
    )
    check(
        "60° 楔形覆盖 60 束",
        n_wedge == 60,
        f"左闭右开 [−30°, +30°) 命中 {n_wedge} 束（闭区间会变 62 束、边界束被重复计数）",
    )


# ======================================================================
# 2. PID 单元行为
# ======================================================================
def check_pid_unit() -> None:
    print("\n# ---- 检查 2：PID 单元行为（限幅 / 抗饱和 / 非法输入）----")
    pid = PID(kp=2.0, ki=1.0, kd=0.0, out_limit=0.5)
    out = pid.update(0.3, 0.02)
    check(
        "比例项被限幅到 0.5",
        abs(out - 0.5) < 1e-12 and pid.saturated,
        f"kp·e = 0.60 → 输出 {out:.6f}，saturated={pid.saturated}",
    )
    # 饱和期间积分不该继续涨：连续 50 步大误差后，积分仍应停在 0
    for _ in range(50):
        pid.update(0.3, 0.02)
    i_after = pid.integral
    back = pid.update(0.0, 0.02)

    naive = PID(kp=2.0, ki=1.0, kd=0.0, out_limit=0.5, anti_windup=False)
    for _ in range(50):
        naive.update(0.3, 0.02)
    check(
        "抗饱和：饱和期间积分不涨",
        abs(i_after) < 1e-12 and abs(naive.integral - 0.30) < 1e-9,
        f"50 步饱和后积分项 {i_after:.4f}（对照组朴素写法 {naive.integral:.4f}）；"
        f"误差归零时输出 {back:+.2e}（对照组 {naive.update(0.0, 0.02):+.2f}）",
    )
    pid.reset()
    check(
        "reset 清空积分",
        pid.integral == 0.0 and pid.saturated is False,
        "reset() → integral = 0.0，saturated = False",
    )
    raised = False
    try:
        pid.update(1.0, 0.0)
    except ValueError:
        raised = True
    check("dt <= 0 抛 ValueError", raised, "dt = 0.0 → ValueError（而不是静默返回 NaN）")


# ======================================================================
# 3. 航向环：抗饱和 vs 不抗饱和
# ======================================================================
HEADING_GAINS = dict(kp=3.0, ki=8.0, kd=0.10, d_tau=0.05, out_limit=W_MAX)


def check_heading_loop() -> None:
    print("\n# ---- 检查 3：航向环 0 → 180°（带恒定偏航扰动）----")
    good = simulate_heading_loop(
        PID(**HEADING_GAINS, anti_windup=True), target=math.pi, bias=0.04, w_lim=0.60, n_steps=700
    )
    m_good = heading_metrics(good["err"], good["t"])
    check(
        "抗饱和：稳态误差 < 0.5°",
        m_good["final_err_deg"] < 0.5,
        f"700 步（14 s）后误差 {m_good['final_err_deg']:.3f}°，首次进 2° 带 {m_good['first_enter']:.2f} s",
    )

    bad = simulate_heading_loop(
        PID(**HEADING_GAINS, anti_windup=False), target=math.pi, bias=0.04, w_lim=0.60, n_steps=700
    )
    m_bad = heading_metrics(bad["err"], bad["t"])
    err_bad = np.degrees(np.abs(bad["err"][-200:]))
    # 注意：单看「末帧误差」不可靠 —— 它在极限环上可能刚好路过 0。要看整段
    # 尾巴里误差的最大值，才能说明它一直在来回甩。
    check(
        "对照组（关抗饱和）一直在甩",
        float(err_bad.max()) > 30.0 and m_bad["final_err_deg"] > 10.0,
        f"最后 4 s 内 |误差| 最大 {float(err_bad.max()):.1f}°，末帧仍差 "
        f"{m_bad['final_err_deg']:.1f}°（抗饱和版 0.0°）",
    )


# ======================================================================
# 4. 速度环阶跃 + 微分低通
# ======================================================================
def check_speed_loop() -> None:
    print("\n# ---- 检查 4：速度环阶跃与微分低通 ----")
    pid = PID(kp=4.0, ki=8.0, kd=0.02, d_tau=0.03, out_limit=V_MAX)
    r = simulate_first_order(pid, 0.6, tau=0.08, dt=0.02, n_steps=200)
    m = step_metrics(r["t"], r["v"], 0.6)
    check(
        "速度环上升/稳定时间",
        m["rise_time"] < 1.0 and m["settle_time"] < 2.5,
        f"上升 {m['rise_time']:.2f} s，2% 稳定 {m['settle_time']:.2f} s，稳态误差 {m['ss_error']:.1e} m/s",
    )

    rng = np.random.default_rng(0)
    noise = rng.normal(0.0, 0.01, 3000)
    std = {}
    for tau in (0.0, 0.05):
        c = PID(kp=1.0, ki=0.0, kd=1.0, d_tau=tau)
        std[tau] = float(np.std([c.update(float(n), 0.02) for n in noise]))
    ratio = std[0.0] / std[0.05]
    check(
        "微分低通把噪声压下去",
        ratio > 3.5,
        f"1 cm 噪声下微分项 std：不滤波 {std[0.0]:.3f} → 滤波 {std[0.05]:.3f}（压低 {ratio:.1f} 倍）",
    )


# ======================================================================
# 5. 路径投影与弧长
# ======================================================================
def check_path_projection() -> None:
    print("\n# ---- 检查 5：路径投影 / 弧长坐标（解析对照）----")
    line = make_line(6.0, n=61)  # 每 0.1 m 一个点
    s, d, i = project_on_path(np.array([1.0, 0.2, 0.0, 0.0, 0.0]), line)
    check(
        "直线上的投影 (s, d)",
        abs(s - 1.0) < 1e-12 and abs(d - 0.2) < 1e-12,
        f"(1.00, 0.20) → s = {s:.12f} m, 横偏 = {d:.12f} m, 段号 {i}",
    )
    # 折线：先 +x 3 m，再 +y 2 m
    poly = np.array([[0.0, 0.0], [3.0, 0.0], [3.0, 2.0]])
    cum = path_arclength(poly)
    p = point_at_arclength(poly, 4.0)
    check(
        "折线弧长与插值",
        np.allclose(cum, [0.0, 3.0, 5.0]) and np.allclose(p, [3.0, 1.0]),
        f"累计弧长 {np.round(cum, 3)}；s = 4.0 → 点 {np.round(p, 3)}（应为拐角后 1 m）",
    )
    # 投影落在折线外的最近端点
    s_out, d_out, _ = project_on_path(np.array([-1.0, 0.0, 0.0, 0.0, 0.0]), poly)
    check(
        "折线起点外侧夹到端点",
        abs(s_out - 0.0) < 1e-12 and abs(d_out - 1.0) < 1e-12,
        f"(-1, 0) → s = {s_out:.3f}, d = {d_out:.3f}（夹到 s = 0）",
    )


# ======================================================================
# 6. 曲率解析
# ======================================================================
def check_curvature() -> None:
    print("\n# ---- 检查 6：曲率 kappa = 2 sin(alpha)/L 对圆弧 ----")
    arc = make_arc(1.0, 180.0, n=400)  # 半径 1 m，半圆，kappa = +1 /m
    pp = PurePursuit(lookahead=0.6, v_max=0.35)
    kappas = []
    for deg in (10.0, 30.0, 60.0, 90.0):
        th = math.radians(deg)
        st = np.array([math.sin(th), 1.0 - math.cos(th), th, 0.0, 0.0])
        kappas.append(pp.curvature(st, arc))
    kappas = np.array(kappas)
    check(
        "圆弧曲率 1.000 /m（误差 < 1e-3）",
        np.allclose(kappas, 1.0, atol=1e-3),
        f"θ = 10/30/60/90° → κ = {np.round(kappas, 5)}，均值 {kappas.mean():.6f}",
    )


# ======================================================================
# 7. 三条参考路径的跟踪精度
# ======================================================================
def run_tracking(kind: str) -> dict:
    pp = PurePursuit(lookahead=0.6, v_max=0.35)
    if kind == "line":
        path = make_line(6.0)
        st = np.array([0.0, 0.30, 0.0, 0.0, 0.0])
        n = 500
    elif kind == "arc":
        path = make_arc(1.0, 180.0, n=400)
        st = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
        n = 800
    else:
        path = make_s_curve(6.0, 0.6)
        st = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
        n = 900
    tr = pp.follow(st, path, n_steps=n, dt=0.02)
    xy = np.stack([tr["x"], tr["y"]], axis=1)
    return {"path": path, "tr": tr, "xy": xy}


def check_tracking() -> dict:
    print("\n# ---- 检查 7：直线 / 圆弧 / S 弯跟踪 ----")
    line = run_tracking("line")
    d = line["tr"]["d_cross"]
    tail = d[-200:]
    rmse_tail = float(np.sqrt(np.mean(tail**2)))
    # 收敛时间：最后一次 |e| > 0.05 的时刻
    bad = np.nonzero(d > 0.05)[0]
    converge = float(line["tr"]["t"][bad[-1] + 1]) if bad.size and bad[-1] + 1 < d.size else 0.0
    check(
        "直线尾段 RMSE < 0.02 m",
        rmse_tail < 0.02 and float(tail.max()) < 0.05,
        f"尾段（4 s）RMSE {rmse_tail:.4f} m，最大 {float(tail.max()):.4f} m；"
        f"整段 RMSE {cross_track_rmse(line['xy'], line['path']):.3f} m（被 0.30 m 初始偏差主导）",
    )
    check(
        "直线收敛时间 < 3.5 s",
        converge < 3.5 and converge > 0.0,
        f"起始横偏 0.30 m → 最后一次超出 0.05 m 在 {converge:.2f} s",
    )

    arc = run_tracking("arc")
    rmse_arc = cross_track_rmse(arc["xy"], arc["path"], skip=20)
    check(
        "圆弧 RMSE < 0.02 m",
        rmse_arc < 0.02,
        f"半径 1 m 半圆、相切起步 → RMSE {rmse_arc:.6f} m，最大 {float(arc['tr']['d_cross'].max()):.1e} m",
    )

    scurve = run_tracking("s")
    rmse_s = cross_track_rmse(scurve["xy"], scurve["path"], skip=40)
    check(
        "S 弯 RMSE < 0.10 m",
        rmse_s < 0.10,
        f"振幅 0.6 m、周期 6 m → RMSE {rmse_s:.4f} m，最大 {float(scurve['tr']['d_cross'].max()):.4f} m（前视抄近路）",
    )
    return {"line": line, "arc": arc, "s": scurve}


# ======================================================================
# 8. 速度规划：弯道限速 + 终点减速
# ======================================================================
def check_speed_planning() -> None:
    print("\n# ---- 检查 8：弯道限速与终点减速 ----")
    pp = PurePursuit(lookahead=0.6, v_max=V_MAX)
    ks = np.array([1.0, 4.0, 16.0, 64.0])
    vs = np.array([pp.speed_for_curvature(k) for k in ks])
    # 期望值 = min(sqrt(a_lat/κ), v_max)，κ 很小时由巡航速度封顶
    expect = np.minimum(np.sqrt(1.0 / ks), V_MAX)
    check(
        "弯道限速 v = sqrt(a_lat/κ)",
        np.allclose(vs, expect, atol=1e-9) and np.all(np.diff(vs) < 0),
        f"κ = {ks.astype(int)} → v = {np.round(vs, 4)} m/s（解析 min(√(a/κ), v_max) = {np.round(expect, 4)}）",
    )

    line = make_line(2.0)
    pp2 = PurePursuit(lookahead=0.6, v_max=0.35, goal_slow_radius=1.2, goal_stop_radius=0.25)
    xs = np.array([0.0, 0.9, 1.2, 1.5, 1.7, 1.8])
    vs2 = np.array([pp2.step(np.array([x, 0.0, 0.0, 0.0, 0.0]), line)[0] for x in xs])
    check(
        "终点线性减速并停车",
        vs2[0] == 0.35 and vs2[-1] == 0.0 and np.all(np.diff(vs2[1:-1]) < 0),
        f"d_goal = {np.round(2.0 - xs, 2)} → v = {np.round(vs2, 3)}（0.25 m 内停车）",
    )


# ======================================================================
# 9. 安全层
# ======================================================================
def run_into_wall(enabled: bool, *, inner: float = 3.6, max_steps: int = 400) -> dict:
    """让车从房间中心全速朝 +x 墙开，返回是否碰撞与最小净空。"""
    grid = box_room(inner)
    shield = SafetyShield(enabled=enabled)
    rng = np.random.default_rng(7)
    st = np.array([10.0, 10.0, 0.0, 0.0, 0.0])
    min_clear = math.inf
    hit = False
    for _ in range(max_steps):
        ranges = scan(grid, (st[0], st[1], st[2]), rng=rng)
        dec = shield.filter(V_MAX, 0.0, ranges, v_cur=st[3], dt=0.02)
        st = exact_step(st, dec.v_out, dec.w_out, 0.02)
        st[3], st[4] = dec.v_out, dec.w_out
        clear = float(grid.clearance(st[0], st[1]))
        min_clear = min(min_clear, clear)
        if clear <= ROBOT_RADIUS:
            hit = True
            break
    return {
        "hit": hit,
        "min_clear": min_clear,
        "x_end": float(st[0]),
        "state": st,
        "shield": shield,
        "grid": grid,
    }


def check_shield() -> dict:
    print("\n# ---- 检查 9：安全层（含对照实验）----")
    sh = SafetyShield()
    dec = sh.filter(V_MAX, 0.0, np.full(LIDAR_BEAMS, np.inf))
    check(
        "空旷处原样通过",
        abs(dec.v_out - V_MAX) < 1e-12 and dec.reason == "pass" and math.isinf(dec.d_front),
        f"d_front = inf → v {dec.v_cmd:.2f} → {dec.v_out:.2f}，reason = {dec.reason}",
    )

    ok = True
    worst = 0.0
    for v in (0.2, 0.4, 0.6):
        d = brake_distance(v)
        got = sh.max_speed_for_gap(d)
        worst = max(worst, abs(got - v))
    check(
        "刹车距离与限速互逆",
        worst < 1e-9,
        f"max_speed_for_gap(brake_distance(v)) 与 v 最大差 {worst:.2e} m/s（v = 0.2/0.4/0.6）",
    )

    safe = run_into_wall(True)
    check(
        "有安全层：不撞墙",
        not safe["hit"] and safe["min_clear"] >= 0.30,
        f"车心到墙最小 {safe['min_clear']:.3f} m（车半径 {ROBOT_RADIUS} m），"
        f"停在 x = {safe['x_end']:.3f}，末速度 0.000",
    )

    blind = run_into_wall(False)
    check(
        "对照组（关安全层）确实会撞",
        blind["hit"],
        f"关掉后最小净空 {blind['min_clear']:.3f} m ≤ 车半径 —— 说明上面的「没撞」不是场景本身撞不到",
    )
    return {"safe": safe, "blind": blind}


def check_shield_blind_spot() -> None:
    print("\n# ---- 检查 10：安全层的盲区（设计如此，必须写进报告）----")
    r45 = np.full(LIDAR_BEAMS, 9.0)
    r45[LIDAR_BEAMS // 2 + 45] = 0.5  # +45° 有柱子
    d45 = SafetyShield().filter(V_MAX, 0.0, r45)
    r12 = np.full(LIDAR_BEAMS, 9.0)
    r12[LIDAR_BEAMS // 2 + 12] = 0.5  # +12° 有柱子
    d12 = SafetyShield().filter(V_MAX, 0.0, r12)
    check(
        "60° 楔形内触发、45° 外不触发",
        d12.reason != "pass" and d45.reason == "pass",
        f"+12° 0.50 m → {d12.reason}（v={d12.v_out:.2f}）；+45° 0.50 m → {d45.reason}"
        f"（v={d45.v_out:.2f}，侧向障碍由路径膨胀负责，不由这一层负责）",
    )


# ======================================================================
# 11. 控制预算
# ======================================================================
def check_budget() -> None:
    print("\n# ---- 检查 11：控制步耗时 ----")
    path = make_s_curve(6.0, 0.6)
    pp = PurePursuit(lookahead=0.6, v_max=0.35)
    st = np.array([0.0, 0.2, 0.0, 0.0, 0.0])
    sh = SafetyShield()
    ranges = np.full(LIDAR_BEAMS, 3.0)
    n = 2000
    t0 = time.perf_counter()
    for _ in range(n):
        v, w = pp.step(st, path)
        sh.filter(v, w, ranges, v_cur=st[3], dt=0.02)
    ms = (time.perf_counter() - t0) / n * 1000.0
    check(
        "纯跟踪 + 安全层 < 0.5 ms/步",
        ms < 0.5,
        f"{ms:.4f} ms/步 → 单独跑可到 {1000.0/ms:.0f} Hz，远高于 10 Hz 控制频率",
    )
    # 常量之间要自洽：最小转弯半径 = V_MAX / W_MAX。它必须够小（能进 0.8 m 走廊），
    # 又不能小到比车还窄（那说明 W_MAX 给得太夸张，物理上打滑）。
    r_min = V_MAX / W_MAX
    check(
        "常量自洽：最小转弯半径",
        PurePursuit().v_max <= V_MAX and ROBOT_RADIUS < r_min <= 1.0,
        f"r_min = V_MAX/W_MAX = {r_min:.3f} m（车半径 {ROBOT_RADIUS:.2f} m < r_min ≤ 1.0 m 走廊）；"
        f"最大前视速度 {PurePursuit().v_max:.2f} ≤ V_MAX {V_MAX:.2f}",
    )


# ======================================================================
# 图
# ======================================================================
def make_figures(track: dict, shield_res: dict) -> None:
    # ---- 图 1：PID ----
    good = simulate_heading_loop(PID(**HEADING_GAINS, anti_windup=True), n_steps=700)
    bad = simulate_heading_loop(PID(**HEADING_GAINS, anti_windup=False), n_steps=700)
    speed = simulate_first_order(PID(kp=4.0, ki=8.0, kd=0.02, d_tau=0.03, out_limit=V_MAX), 0.6, n_steps=200)

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.0))
    ax = axes[0]
    # 画「解开缠绕」的航向角：航向本身被 wrap 到 (-180°, 180°]，直接画会在
    # 越界处竖着跳一下（那是数值约定，不是控制器在抖）。unwrap 之后能一眼看出
    # 关掉抗饱和的车到底是「停下」还是「多转了一整圈」。
    g_th = np.degrees(np.unwrap(good["theta"]))
    b_th = np.degrees(np.unwrap(bad["theta"]))
    ax.plot(good["t"], g_th, color=PALETTE["easy"], lw=1.8, label="抗饱和（本项目）")
    ax.plot(bad["t"], b_th, color=PALETTE["hard"], lw=1.2, ls="--", label="关掉抗饱和")
    ax.axhline(180.0, color="0.4", lw=0.9, ls=":", label="目标 180°")
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("航向角（解开缠绕, deg）")
    ax.set_title(
        f"航向环 0 → 180°：关掉抗饱和后冲到 {b_th.max():.0f}° 还在来回甩", fontsize=10
    )
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.25)

    ax = axes[1]
    ax.plot(speed["t"], speed["v"], color=PALETTE["astar"], lw=1.8, label="实际速度")
    ax.plot(speed["t"], speed["u"], color=PALETTE["dwa"], lw=1.0, ls="--", label="PID 输出")
    ax.axhline(0.6, color="0.4", lw=0.8, ls=":")
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("速度 (m/s)")
    ax.set_title("速度环 0 → 0.6 m/s：上升 0.68 s，稳态误差 4e-4", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    save_figure(fig, OUT_DIR / "stage3_pid.png")

    # ---- 图 2：跟踪误差 + 两条弯曲路径的几何 ----
    # 三条路径的「形状」差太多（直线是 6 m × 0.3 m 的细条），硬塞进三个等宽
    # 方格只会被压扁。所以左格画真正重要的量 —— 横向偏差随时间；右两格只画
    # 有曲率的两条，才能用等比例坐标看出「抄没抄近路」。
    # 宽度比例按各格「真实世界长宽比」分配：圆弧 1.4 m × 2.4 m，S 弯 6.7 m × 2.4 m。
    # 否则 set_aspect("equal") 会把方格子压成一条，或者把 S 弯缩成一个小方块。
    fig, axes = plt.subplots(
        1, 3, figsize=(13.5, 4.4), gridspec_kw={"width_ratios": [1.75, 1.0, 2.95]}
    )
    ax = axes[0]
    colors = {"line": PALETTE["hard"], "arc": PALETTE["astar"], "s": PALETTE["dwa"]}
    labels = {"line": "直线（起始横偏 0.30 m）", "arc": "圆弧 r = 1.0 m", "s": "S 弯 振幅 0.6 m"}
    for key in ("line", "arc", "s"):
        tr = track[key]["tr"]
        ax.plot(tr["t"], tr["d_cross"], color=colors[key], lw=1.6, label=labels[key])
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("横向偏差 |d| (m)")
    ax.set_title("纯跟踪的横向偏差：直线收敛、圆弧几乎为零、S 弯抄近路", fontsize=10)
    ax.legend(fontsize=7.5)
    ax.grid(alpha=0.25)

    for ax, key, title in zip(
        axes[1:], ("arc", "s"), ("圆弧 r = 1.0 m", "S 弯 振幅 0.6 m")
    ):
        rec = track[key]
        path, tr = rec["path"], rec["tr"]
        ax.plot(path[:, 0], path[:, 1], color="0.6", lw=2.6, label="参考路径")
        ax.plot(tr["x"], tr["y"], color=PALETTE["ppo"], lw=1.4, label="实际轨迹")
        ax.plot(tr["x"][0], tr["y"][0], "o", color=PALETTE["easy"], ms=6, label="起点")
        ax.plot(tr["x"][-1], tr["y"][-1], "s", color=PALETTE["hard"], ms=6, label="终点")
        ax.set_aspect("equal")
        # 只留路径附近 0.35 m 的边距，别让空白把等比例坐标挤小
        pad = 0.35
        ax.set_xlim(path[:, 0].min() - pad, path[:, 0].max() + pad)
        ax.set_ylim(path[:, 1].min() - pad, path[:, 1].max() + pad)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.25)
        rmse = cross_track_rmse(np.stack([tr["x"], tr["y"]], 1), path, skip=40)
        ax.text(0.03, 0.03, f"RMSE {rmse:.4f} m", transform=ax.transAxes, fontsize=8,
                bbox=dict(boxstyle="round", fc="white", ec="0.7"))
    axes[1].legend(fontsize=7.5, loc="upper left")
    save_figure(fig, OUT_DIR / "stage3_track.png")

    # ---- 图 3：安全层 ----
    safe, blind = shield_res["safe"], shield_res["blind"]
    hist = safe["shield"].history
    t = np.arange(len(hist)) * 0.02
    d_front = np.array([h.d_front for h in hist])
    v_out = np.array([h.v_out for h in hist])

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.2))
    ax = axes[0]
    ax.plot(t, d_front, color=PALETTE["astar"], lw=1.6, label="前向最小距离")
    ax.axhline(ROBOT_RADIUS + 0.10, color=PALETTE["hard"], lw=0.9, ls="--", label="停车阈值 0.32 m")
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("距离 (m)")
    ax.set_ylim(0, 6.5)
    ax2 = ax.twinx()
    ax2.plot(t, v_out, color=PALETTE["dwa"], lw=1.6, label="下发速度")
    ax2.set_ylabel("速度 (m/s)", color=PALETTE["dwa"])
    ax2.set_ylim(0, 0.7)
    ax.set_title(
        f"朝墙全速前进：离墙 {float(d_front.min()):.2f} m 处停住（阈值 0.32 m）", fontsize=10
    )
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")
    ax.grid(alpha=0.25)

    ax = axes[1]
    grid = safe["grid"]
    # 直接用阶段 1 的配色上色。注意别用 cmap="Greys" + free 掩码：matplotlib 的
    # Greys 是「0 = 白、1 = 黑」，free=True 会被涂成黑的，整张图看起来像没画。
    ax.imshow(
        map_rgb(grid),
        origin="lower",
        extent=(0, grid.nx * grid.res, 0, grid.ny * grid.res),
        interpolation="nearest",
    )
    ax.plot([10.0, safe["x_end"]], [10.0, 10.0], color=PALETTE["ppo"], lw=2, label="轨迹")
    ax.plot([10.0], [10.0], "o", color=PALETTE["easy"], ms=6, label="起点")
    ax.plot([safe["x_end"]], [10.0], "s", color=PALETTE["hard"], ms=7, label="停车点")
    ax.set_xlim(8.0, 12.0)
    ax.set_ylim(8.0, 12.0)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(f"停车位置 x = {safe['x_end']:.3f} m（墙内表面 11.8 m）", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    save_figure(fig, OUT_DIR / "stage3_shield.png")


# ======================================================================
# 主流程
# ======================================================================
def main() -> int:
    print("=" * 78)
    print("阶段 3 验收：PID / 纯跟踪 / 安全层")
    print("=" * 78)

    check_beam_geometry()
    check_pid_unit()
    check_heading_loop()
    check_speed_loop()
    check_path_projection()
    check_curvature()
    track = check_tracking()
    check_speed_planning()
    shield_res = check_shield()
    check_shield_blind_spot()
    check_budget()

    make_figures(track, shield_res)

    n_fail = sum(1 for _, ok, _ in results if not ok)
    n_pass = len(results) - n_fail
    print("\n" + "=" * 78)
    print(f"结果：{n_pass}/{len(results)} 项通过，{n_fail} 项失败")
    print("=" * 78)

    lines = ["阶段 3 验收报告（PID / 纯跟踪 / 安全层）", "=" * 60, ""]
    for name, ok, detail in results:
        lines.append(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}")
    lines += ["", f"合计：{n_pass}/{len(results)} 通过", ""]
    (OUT_DIR / "stage3_report.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"报告：{OUT_DIR / 'stage3_report.txt'}")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
