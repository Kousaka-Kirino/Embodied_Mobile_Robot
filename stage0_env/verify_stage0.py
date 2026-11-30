"""
阶段 0 验收：十二项检查，跑完才准进阶段 1。

运行
----
    python stage0_env/verify_stage0.py

判据
----
- 频率契约自洽（`ACTION_REPEAT * SIM_DT == CONTROL_DT`）
- 角度 wrap 在边界与大批随机值上都正确
- 解析积分与 RK4 互相比对（恒定输入下误差 < 1e-9 / < 1e-6）
- 差速正逆解、动作映射可逆
- 执行器限幅不越界、不倒车
- 坐标变换往返误差 < 1e-12
- 圆轨迹的半径、弧长与解析值一致

产出
----
- `stage0_env/outputs/stage0_report.txt`
- `stage0_env/outputs/stage0_trajectories.png`
"""
from __future__ import annotations

import math
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from stage0_env.config import (
    ACTION_REPEAT,
    A_MAX,
    CONTROL_DT,
    EPISODE_T_MAX,
    PROJECT_NAME,
    SIM_DT,
    V_MAX,
    W_MAX,
    WHEEL_BASE,
)
from stage0_env.kinematics import (
    STATE_DIM,
    STH,
    SV,
    SW,
    SX,
    SY,
    action_to_twist,
    exact_step,
    limit_twist,
    rk4_step,
    robot_to_world,
    simulate,
    twist_to_action,
    twist_to_wheels,
    wheels_to_twist,
    world_to_robot,
    wrap_angle,
)
from stage0_env.plotting import PALETTE, save_figure, setup_matplotlib

OUT_DIR = pathlib.Path(__file__).resolve().parent / "outputs"

#: 全局结果表：每条 (检查名, PASS/FAIL, 是否通过, 人话说明)。
results: list[tuple[str, str, bool, str]] = []


def check(name: str, ok: bool, detail: str) -> None:
    """记录一项检查。不抛异常 —— 验收脚本要把所有问题一次报完。"""
    results.append((name, "PASS" if ok else "FAIL", bool(ok), detail))


# ============================================================================
# 检查 1：频率契约
# ============================================================================
def check_frequency_contract() -> None:
    # ---- 检查 1：频率契约 ----
    err = abs(ACTION_REPEAT * SIM_DT - CONTROL_DT)
    steps = EPISODE_T_MAX / CONTROL_DT
    ok = err < 1e-12 and abs(steps - 600.0) < 1e-9
    check(
        "频率契约",
        ok,
        f"{ACTION_REPEAT} 物理步 × {SIM_DT}s = {CONTROL_DT}s（误差 {err:.1e}），"
        f"单回合 {EPISODE_T_MAX:.0f}s = {steps:.0f} 个控制步",
    )


# ============================================================================
# 检查 2：wrap_angle 的边界值
# ============================================================================
def check_wrap_boundary() -> None:
    # ---- 检查 2：wrap_angle 边界 ----
    cases = [
        (0.0, 0.0),
        (math.pi, math.pi),
        (-math.pi, math.pi),
        (3 * math.pi, math.pi),
        (-3 * math.pi, math.pi),
        (2 * math.pi, 0.0),
        (0.5, 0.5),
    ]
    errs = [abs(wrap_angle(a) - b) for a, b in cases]
    ok = max(errs) < 1e-12
    check(
        "wrap_angle 边界",
        ok,
        f"7 个边界值（含 ±pi、±3pi）最大误差 {max(errs):.1e}（阈值 1e-12）",
    )


# ============================================================================
# 检查 3：wrap_angle 的随机值与周期性
# ============================================================================
def check_wrap_random() -> None:
    # ---- 检查 3：wrap_angle 随机 10 万次 ----
    rng = np.random.default_rng(0)
    a = rng.uniform(-100.0, 100.0, size=100_000)
    w = np.asarray(wrap_angle(a))
    in_range = bool(np.all((w > -math.pi - 1e-12) & (w <= math.pi + 1e-12)))
    periodic_err = float(np.max(np.abs(np.asarray(wrap_angle(a + 2 * math.pi * 7)) - w)))
    # 与「减去最近的 2pi 整数倍」对照：|w - a| 必须 <= pi
    mod_err = float(np.max(np.abs(w - a + 2 * math.pi * np.round((a - w) / (2 * math.pi)))))
    ok = in_range and periodic_err < 1e-9 and mod_err < 1e-9
    check(
        "wrap_angle 随机/周期",
        ok,
        f"10 万个 [-100,100] 弧度：值域 {'OK' if in_range else '越界'}，"
        f"周期误差 {periodic_err:.1e}，与 2pi 整数倍对照误差 {mod_err:.1e}",
    )


# ============================================================================
# 检查 4：直线轨迹的解析解
# ============================================================================
def check_straight_exact() -> None:
    # ---- 检查 4：直线 100 步 vs 解析 ----
    v, dt, n = 0.6, SIM_DT, 100
    s0 = np.array([1.0, 2.0, 0.0, v, 0.0])
    traj = simulate(s0, (v, 0.0), n, dt)
    expected = s0.copy()
    expected[SX] += v * dt * n
    err = float(np.max(np.abs(traj[-1] - expected)))
    ok = err < 1e-12
    check(
        "直线解析积分",
        ok,
        f"{n} 步 × {dt}s 后位置误差 {err:.1e} m（阈值 1e-12），"
        f"终点 x = {traj[-1, SX]:.6f}",
    )


# ============================================================================
# 检查 5：整圈闭合
# ============================================================================
def check_circle_closure() -> None:
    # ---- 检查 5：v=0.3, omega=0.6 走一整圈 ----
    v, w = 0.3, 0.6
    radius = v / w
    period = 2 * math.pi / w
    n_full = int(period / SIM_DT)
    rest = period - n_full * SIM_DT
    s0 = np.array([5.0, 5.0, 0.0, v, w])
    traj = simulate(s0, (v, w), n_full, SIM_DT)
    # 周期未必是 SIM_DT 的整数倍：最后补一小步，否则「没走满一圈」会被误判成 bug。
    last = exact_step(traj[-1], v, w, rest)
    pos_err = float(np.linalg.norm(last[:2] - s0[:2]))
    head_err = abs(float(wrap_angle(last[STH] - s0[STH])))
    ok = pos_err < 1e-9 and head_err < 1e-9
    check(
        "整圈闭合",
        ok,
        f"半径 {radius:.3f} m、周期 {period:.4f}s = {n_full} 步 + {rest * 1000:.1f}ms："
        f"回到起点误差 {pos_err:.1e} m、朝向误差 {head_err:.1e} rad（阈值 1e-9）",
    )


# ============================================================================
# 检查 6：RK4 与解析解一致
# ============================================================================
def check_rk4_vs_exact() -> None:
    # ---- 检查 6：RK4 vs 解析解（直线 + 圆弧）----
    errs = {}
    for tag, (v, w) in {"直线": (0.6, 0.0), "圆弧": (0.35, 0.9), "小半径": (0.1, 1.2)}.items():
        s = np.array([3.0, 3.0, 0.3, v, w])
        a = simulate(s, (v, w), 500, SIM_DT, method="exact")[-1]
        b = simulate(s, (v, w), 500, SIM_DT, method="rk4")[-1]
        errs[tag] = float(np.max(np.abs(a - b)))
    worst = max(errs.values())
    ok = worst < 1e-6
    detail = "、".join(f"{k} {v:.1e}" for k, v in errs.items())
    check("RK4 vs 解析解", ok, f"500 步（10s）最大差 {worst:.1e}（阈值 1e-6）；{detail} m")


# ============================================================================
# 检查 7：差速正逆解
# ============================================================================
def check_differential_drive() -> None:
    # ---- 检查 7：差速运动学正逆解 ----
    rng = np.random.default_rng(1)
    v = rng.uniform(0.0, V_MAX, size=2000)
    w = rng.uniform(-W_MAX, W_MAX, size=2000)
    v_back = np.empty_like(v)
    w_back = np.empty_like(w)
    diff_err = 0.0
    for i in range(v.size):
        vl, vr = twist_to_wheels(float(v[i]), float(w[i]))
        vi, wi = wheels_to_twist(vl, vr)
        v_back[i], w_back[i] = vi, wi
        diff_err = max(diff_err, abs((vr - vl) - w[i] * WHEEL_BASE))
    rt = float(max(np.max(np.abs(v_back - v)), np.max(np.abs(w_back - w))))
    ok = rt < 1e-12 and diff_err < 1e-12
    check(
        "差速正逆解",
        ok,
        f"2000 组随机 (v,ω) 往返误差 {rt:.1e}，轮速差与 ω·b 一致到 {diff_err:.1e}",
    )


# ============================================================================
# 检查 8：动作映射
# ============================================================================
def check_action_mapping() -> None:
    # ---- 检查 8：动作 -> 速度 -> 动作 ----
    extremes = {
        "a=(-1,-1)": (np.array([-1.0, -1.0]), (0.0, -W_MAX)),
        "a=(+1,+1)": (np.array([1.0, 1.0]), (V_MAX, W_MAX)),
        "a=(0,0)": (np.array([0.0, 0.0]), (V_MAX / 2, 0.0)),
    }
    ext_err = 0.0
    for _, (a, want) in extremes.items():
        got = action_to_twist(a)
        ext_err = max(ext_err, abs(got[0] - want[0]), abs(got[1] - want[1]))
    rng = np.random.default_rng(2)
    a_rand = rng.uniform(-1.0, 1.0, size=(2000, 2))
    back = np.stack([twist_to_action(*action_to_twist(a)) for a in a_rand])
    rt = float(np.max(np.abs(back - a_rand)))
    ok = ext_err < 1e-12 and rt < 1e-9
    check(
        "动作映射",
        ok,
        f"三个端点误差 {ext_err:.1e}；2000 次随机往返误差 {rt:.1e}（阈值 1e-9）",
    )


# ============================================================================
# 检查 9：执行器限幅
# ============================================================================
def check_actuator_limits() -> None:
    # ---- 检查 9：一阶惯性 + 加速度限幅 ----
    dt = CONTROL_DT
    # (a) 从静止猛踩油门：一步内速度增量不得超过 A_MAX*dt
    v1, _ = limit_twist(0.0, 0.0, V_MAX, 0.0, dt)
    over_accel = v1 - A_MAX * dt
    # (b) 从满速急刹：一步内减速同样受限，且不许为负
    v2, _ = limit_twist(V_MAX, 0.0, 0.0, 0.0, dt)
    under_brake = v2 - (V_MAX - A_MAX * dt)
    # (c) 持续请求满速 5 秒后应稳定在 V_MAX 附近
    v = 0.0
    for _ in range(int(5.0 / dt)):
        v, _ = limit_twist(v, 0.0, V_MAX, 0.0, dt)
    steady = abs(v - V_MAX)
    # (d) 请求 0 速度但当前为负（人为构造）：必须被夹到 >= 0
    v_neg, _ = limit_twist(-0.05, 0.0, 0.0, 0.0, dt)
    ok = over_accel <= 1e-12 and under_brake >= -1e-12 and steady < 1e-3 and v_neg >= 0.0
    check(
        "执行器限幅",
        ok,
        f"加速超限 {max(0.0, over_accel):.1e}、刹车超限 {max(0.0, -under_brake):.1e}、"
        f"5s 稳态误差 {steady:.1e} m/s、负速度被夹到 {v_neg:.3f}",
    )


# ============================================================================
# 检查 10：坐标变换
# ============================================================================
def check_frames() -> None:
    # ---- 检查 10：世界系 <-> 车体系 ----
    rng = np.random.default_rng(3)
    n = 2000
    states = np.zeros((n, STATE_DIM))
    states[:, SX] = rng.uniform(-5, 25, n)
    states[:, SY] = rng.uniform(-5, 25, n)
    states[:, STH] = rng.uniform(-4, 4, n)
    pts = rng.uniform(-10, 30, size=(n, 2))
    rt_err = 0.0
    for i in range(n):
        body = world_to_robot(states[i], pts[i])
        back = robot_to_world(states[i], body)
        rt_err = max(rt_err, float(np.max(np.abs(back[0] - pts[i]))))
    # 车头方向 (1,0) 在车体系里，转回世界系应等于 (cos θ, sin θ)
    head_err = 0.0
    for i in range(0, n, 10):
        w = world_to_robot(states[i], robot_to_world(states[i], np.array([[1.0, 0.0]])))[0]
        head_err = max(head_err, float(np.max(np.abs(w - np.array([1.0, 0.0])))))
    ok = rt_err < 1e-12 and head_err < 1e-12
    check(
        "坐标变换往返",
        ok,
        f"2000 个位姿 × 点：往返误差 {rt_err:.1e}，车头方向自洽误差 {head_err:.1e}（阈值 1e-12）",
    )


# ============================================================================
# 检查 11：圆的几何量
# ============================================================================
def check_circle_geometry() -> None:
    # ---- 检查 11：弧长与半径 ----
    v, w = 0.4, 0.8
    dt = SIM_DT
    n = 200
    s0 = np.array([0.0, 0.0, 0.0, v, w])
    traj = simulate(s0, (v, w), n, dt)
    seg = np.diff(traj[:, :2], axis=0)
    chord_sum = float(np.sum(np.linalg.norm(seg, axis=1)))
    # 注意：把轨迹按点连成折线，长度是「弦长和」，不是弧长。
    # 每段的弦长 = 2*r*sin(dtheta/2)，所以解析对照必须用弦长公式，不能用 v*t。
    radius_expected = v / w
    dtheta = w * dt
    chord_expected = 2.0 * n * radius_expected * math.sin(dtheta / 2.0)
    arc_true = v * dt * n
    # 拟合圆心：圆弧上任取三点定圆
    p1, p2, p3 = traj[0, :2], traj[n // 2, :2], traj[-1, :2]
    _center, radius = _circle_through(p1, p2, p3)
    chord_err = abs(chord_sum - chord_expected)
    rad_err = abs(radius - radius_expected)
    ok = chord_err < 1e-12 and rad_err < 1e-6
    check(
        "圆轨迹几何",
        ok,
        f"折线弦长 {chord_sum:.6f} m（解析 {chord_expected:.6f}，差 {chord_err:.1e}）；"
        f"拟合半径 {radius:.6f} m（差 {rad_err:.1e}）；弦长比真弧长 {arc_true:.6f} 短 "
        f"{arc_true - chord_sum:.1e} m —— 这是折线离散的 O(dθ²) 截断，不是 bug",
    )


def _circle_through(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> tuple[np.ndarray, float]:
    """三点定圆。退化（共线）时返回 (nan, inf)。"""
    ax, ay = float(p1[0]), float(p1[1])
    bx, by = float(p2[0]), float(p2[1])
    cx, cy = float(p3[0]), float(p3[1])
    d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-12:
        return np.array([np.nan, np.nan]), float("inf")
    ux = (
        (ax * ax + ay * ay) * (by - cy)
        + (bx * bx + by * by) * (cy - ay)
        + (cx * cx + cy * cy) * (ay - by)
    ) / d
    uy = (
        (ax * ax + ay * ay) * (cx - bx)
        + (bx * bx + by * by) * (ax - cx)
        + (cx * cx + cy * cy) * (bx - ax)
    ) / d
    center = np.array([ux, uy])
    return center, float(np.linalg.norm(p1 - center))


# ============================================================================
# 检查 12：最小转弯半径
# ============================================================================
def check_turning_radius() -> None:
    # ---- 检查 12：最小转弯半径 = V_MAX / W_MAX ----
    r_min = V_MAX / W_MAX
    ok = abs(r_min - 0.5) < 1e-9
    check(
        "最小转弯半径",
        ok,
        f"V_MAX/W_MAX = {r_min:.3f} m；直径 {2 * r_min:.2f} m > 0.80 m 走廊宽，"
        "结论：窄走廊里不能掉头，规划器必须避免 180° 回头",
    )


# ============================================================================
# 画图
# ============================================================================
def make_figure() -> pathlib.Path:
    """画三张小图：直线、圆弧、整圈，用来看积分器有没有跑偏。"""
    setup_matplotlib()
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.2))

    # (a) 直线
    n = 100
    traj = simulate(np.array([0.0, 0.0, 0.0, V_MAX, 0.0]), (V_MAX, 0.0), n, SIM_DT)
    axes[0].plot(traj[:, SX], traj[:, SY], color=PALETTE["path"], lw=2, label="解析积分")
    axes[0].set_ylim(-0.30, 0.30)  # 直线只用一条线：给 y 轴一点高度，画面才不会压扁
    axes[0].set_title(f"直线：{n} 步前进 {V_MAX * SIM_DT * n:.2f} m")
    axes[0].set_aspect("equal")
    axes[0].legend(loc="upper left")

    # (b) 圆弧
    v, w = 0.3, 0.6
    traj = simulate(np.array([0.0, 0.0, 0.0, v, w]), (v, w), 250, SIM_DT)
    axes[1].plot(traj[:, SX], traj[:, SY], color=PALETTE["dwa"], lw=2, label="圆弧")
    axes[1].scatter([0.0], [0.0], color=PALETTE["robot"], s=30, zorder=3, label="起点")
    axes[1].set_title(f"圆弧：半径 {v / w:.2f} m")
    axes[1].set_aspect("equal")
    axes[1].legend(loc="upper left")

    # (c) 整圈 + 朝向箭头（最后一小步补齐周期，别让「少走 12 毫秒」看起来像 bug）
    period = 2 * math.pi / w
    n = int(period / SIM_DT)
    rest = period - n * SIM_DT
    traj = simulate(np.array([0.0, 0.0, 0.0, v, w]), (v, w), n, SIM_DT)
    end = exact_step(traj[-1], v, w, rest)
    traj = np.vstack([traj, end])
    closure = float(np.linalg.norm(end[:2] - np.array([0.0, 0.0])))
    axes[2].plot(traj[:, SX], traj[:, SY], color=PALETTE["ppo"], lw=2, label="一整圈")
    for k in (0, n // 4, n // 2, 3 * n // 4):
        x, y, th = traj[k, SX], traj[k, SY], traj[k, STH]
        axes[2].arrow(x, y, 0.12 * math.cos(th), 0.12 * math.sin(th),
                      head_width=0.04, color=PALETTE["robot"], length_includes_head=True)
    axes[2].scatter([end[SX]], [end[SY]], color="black", s=18, zorder=4)
    axes[2].set_title(f"整圈：周期 {period:.2f} s，闭合误差 {closure:.1e} m")
    axes[2].set_aspect("equal")
    axes[2].legend(loc="upper left")

    for ax in axes:
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
    fig.suptitle(f"{PROJECT_NAME} · 阶段 0：位姿积分", y=1.02)
    fig.tight_layout()
    return save_figure(fig, OUT_DIR / "stage0_trajectories.png")


# ============================================================================
# 主流程
# ============================================================================
def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print("=" * 78)
    print(f" {PROJECT_NAME} · 阶段 0 验收：运动学与物理契约")
    print("=" * 78)

    check_frequency_contract()
    check_wrap_boundary()
    check_wrap_random()
    check_straight_exact()
    check_circle_closure()
    check_rk4_vs_exact()
    check_differential_drive()
    check_action_mapping()
    check_actuator_limits()
    check_frames()
    check_circle_geometry()
    check_turning_radius()

    png = make_figure()

    n_pass = sum(1 for r in results if r[2])
    n_fail = len(results) - n_pass
    width = max(len(r[0]) for r in results) + 2
    for name, tag, _ok, detail in results:
        print(f"  [{tag}] {name:<{width}} {detail}")
    print("-" * 78)
    print(f"  合计: {n_pass} PASS / {n_fail} FAIL   图: {png.name}   "
          f"耗时 {time.perf_counter() - t0:.2f}s")

    lines = [f"阶段 0 验收报告（{PROJECT_NAME}）", "=" * 78]
    for name, tag, _ok, detail in results:
        lines.append(f"[{tag}] {name}: {detail}")
    lines.append("=" * 78)
    lines.append(f"合计: {n_pass} PASS / {n_fail} FAIL")
    (OUT_DIR / "stage0_report.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"  报告已写入 {OUT_DIR / 'stage0_report.txt'}")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
