"""
阶段 11 验收：Webots 契约（不需要装 Webots）

本机没有 Webots，所以这里验证的是**契约**而不是「跑起来像不像」：

- PROTO 与世界文件能被我们自己解析回来，每个数字都等于 ``config.py``；
- 栅格 → 矩形的合并**面积守恒、逐格覆盖、无重叠**（这是唯一可能悄悄错的地方）；
- 坐标/角度/单位/时间步四组换算是双射或单调的，误差有界；
- 桥在「50 Hz 传感器、10 Hz 决策」下确实每 5 帧决策一次，其余帧保持轮速；
- 端到端 dry-run：用真地图的激光与运动学，喂一个「朝目标直走」的假策略，
  看车是否朝目标靠近、且没有穿墙。

用法::

    python -m stage11_webots.verify_stage11
    python -m stage11_webots.verify_stage11 --dry-run   # 同上（本机永远走这条路）
"""
from __future__ import annotations

import argparse
import math
import sys
import time

import numpy as np

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stage0_env.config import (
    LIDAR_BEAMS,
    ROBOT_RADIUS,
    SIM_DT,
    V_MAX,
    W_MAX,
    WHEEL_BASE,
    WHEEL_RADIUS,
)
from stage0_env.plotting import save_figure, setup_matplotlib
from stage0_env.kinematics import rk4_step
from stage1_maps.mapgen import make_map
from stage1_maps.render import draw_map
from stage2_perception.lidar import scan_static
from stage3_control.shield import SafetyShield
from stage11_webots import bridge as B
from stage11_webots.proto import EXPECTED_FIELDS, describe_proto, parse_proto, robot_proto_text
from stage11_webots.scene import (
    describe_scene,
    merge_rectangles,
    parse_world,
    rect_area,
    world_text,
)

OUT_DIR = ROOT / "stage11_webots" / "outputs"
TOL = 1e-9
results: list[tuple[str, str, bool, str]] = []


def check(name: str, ok: bool, detail: str) -> None:
    results.append(("PASS" if ok else "FAIL", name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}：{detail}")


# ==== 1. PROTO =============================================================


def check_proto() -> dict[str, float]:
    text = robot_proto_text()
    values = parse_proto(text)
    worst = 0.0
    for key, expected in EXPECTED_FIELDS.items():
        worst = max(worst, abs(values[key] - expected) / max(1.0, abs(expected)))
    check(
        "PROTO：8 个字段与 config 一致",
        worst <= TOL,
        f"{describe_proto(values)}；最大相对差 {worst:.1e}",
    )
    check(
        "PROTO：结构完整（2 轮 2 电机、360 束、96 px）",
        values["n_wheels"] == 2 and values["n_motors"] == 2
        and values["lidar_resolution"] == LIDAR_BEAMS and values["camera_pixels"] == 96,
        f"轮 {int(values['n_wheels'])}、电机 {int(values['n_motors'])}、"
        f"激光 {int(values['lidar_resolution'])}、相机 {int(values['camera_pixels'])}",
    )
    check(
        "PROTO：轮距 = 2×铰链锚点偏移、轮半径 = 圆柱半径",
        abs(values["wheel_base"] - WHEEL_BASE) <= TOL
        and abs(values["wheel_radius"] - WHEEL_RADIUS) <= TOL,
        f"轮距 {values['wheel_base']:.3f} m（config {WHEEL_BASE:.3f}）、"
        f"半径 {values['wheel_radius']:.3f} m（config {WHEEL_RADIUS:.3f}）",
    )
    return values


# ==== 2. 世界文件与矩形合并 =================================================


def check_scene(spec) -> dict[str, float]:
    grid = spec.grid
    text = world_text(
        grid,
        robot_pose=(spec.start[0], spec.start[1], spec.start_yaw),
        goal_xy=spec.goal,
        title=f"{spec.difficulty}-{spec.seed}",
    )
    values = parse_world(text)
    check(
        "世界：basicTimeStep = 20 ms、1 台机器人、地板 = 地图 + 2×2 m",
        abs(values["basic_time_step"] - SIM_DT * 1000.0) <= TOL
        and values["n_robot_nodes"] == 1
        and abs(values["floor_size"] - (grid.nx * 0.05 + 4.0)) <= 1e-6,
        f"{describe_scene(grid, text)}",
    )

    wall_mask = grid.kind == 1
    rects = merge_rectangles(wall_mask)
    covered = np.zeros_like(wall_mask, dtype=np.int32)
    for x0, y0, x1, y1 in rects:
        covered[y0:y1, x0:x1] += 1
    check(
        "矩形合并：面积守恒（逐格覆盖率 = 1）",
        rect_area(rects) == int(wall_mask.sum()) and int(covered.max()) == 1
        and bool(np.array_equal(covered > 0, wall_mask)),
        f"{int(wall_mask.sum())} 个墙格 → {len(rects)} 个矩形、面积 {rect_area(rects)}、"
        f"最大覆盖 {int(covered.max())}、漏格 {int((wall_mask & (covered == 0)).sum())}",
    )
    furn = merge_rectangles(grid.kind == 2)
    check(
        "矩形合并：压缩比（节点数 ≪ 格数）",
        values["n_wall_nodes"] <= 60 and values["n_furniture_nodes"] <= 60,
        f"墙 {len(rects)} 块、家具 {len(furn)} 块；若一格一块需要 "
        f"{int(wall_mask.sum() + (grid.kind == 2).sum())} 个 Solid",
    )
    return {"world_text": text, "n_wall": len(rects), "n_furn": len(furn), "values": values}


# ==== 3. 换算 ==============================================================


def check_math() -> None:
    rng = np.random.default_rng(0)
    poses = np.column_stack(
        [
            rng.uniform(0.0, 20.0, 200),
            rng.uniform(0.0, 20.0, 200),
            rng.uniform(-math.pi, math.pi, 200),
        ]
    )
    worst = 0.0
    for x, y, yaw in poses:
        flat = B.state_to_webots((x, y, yaw))
        back = B.webots_to_state(flat[:3], flat[3:])
        err = max(abs(back[0] - x), abs(back[1] - y), abs(B.wrap_angle(back[2] - yaw)))
        worst = max(worst, err)
    check(
        "坐标：200 组位姿往返（含 yaw wrap）",
        worst <= 1e-9,
        f"最大误差 {worst:.1e}（yaw 折到 (-π, π] 后比较）",
    )

    plus = B.yaw_from_rotation((0.0, 0.0, 1.0, 0.7))
    minus = B.yaw_from_rotation((0.0, 0.0, -1.0, 0.7))
    check(
        "角度：轴 (0,0,+1) 与 (0,0,−1) 的 yaw 符号相反",
        abs(plus - 0.7) <= 1e-12 and abs(minus + 0.7) <= 1e-12,
        f"+z → {plus:+.6f} rad、−z → {minus:+.6f} rad",
    )

    table = B.nearest_index_table(LIDAR_BEAMS)
    ours = B.ours_angles(LIDAR_BEAMS)
    theirs = B.webots_angles(LIDAR_BEAMS)
    err_angle = np.abs(B.wrap_angle(ours - theirs[table]))
    # 最近邻的误差上界是「较粗那套刻度的半格」：我们 1.000°、Webots 360/359=1.003°
    half_step = max(2.0 * math.pi / LIDAR_BEAMS, 2.0 * math.pi / (LIDAR_BEAMS - 1)) / 2.0
    naive = np.abs(B.wrap_angle(ours - theirs))
    check(
        "激光：重采样角度误差 ≤ 半个束宽（直接取下标会漂）",
        float(err_angle.max()) <= half_step + 1e-9,
        f"最大 {math.degrees(float(err_angle.max())):.3f}°（半束宽 "
        f"{math.degrees(half_step):.3f}°）；与下标直接的差最大 "
        f"{math.degrees(float(naive.max())):.2f}°，重排 {int((table != np.arange(LIDAR_BEAMS)).sum())} 束",
    )

    fov270 = 1.5 * math.pi
    table270 = B.nearest_index_table(LIDAR_BEAMS, fov=fov270)
    theirs270 = B.webots_angles(LIDAR_BEAMS, fov=fov270)
    seen = table270 >= 0
    err270 = np.abs(B.wrap_angle(ours[seen] - theirs270[table270[seen]]))
    half270 = fov270 / (LIDAR_BEAMS - 1) / 2.0 * 1.01
    naive_err = np.abs(B.wrap_angle(ours - theirs270))
    # 视野是 [-135°, +135°]，两端都含，所以 360 束里有 271 束落在视野内（不是 270）
    in_fov = int(np.sum(np.abs(B.wrap_angle(ours)) <= fov270 / 2.0 + 1e-12))
    check(
        "激光：fov=270° 时视野外标成盲区、视野内误差 ≤ 半束宽",
        int(seen.sum()) == in_fov and float(err270.max()) <= half270,
        f"视野内 {int(seen.sum())} 束（含 ±135° 两条边界）、盲区 {int((~seen).sum())} 束、视野内最大误差 "
        f"{math.degrees(float(err270.max())):.3f}°；若直读下标，误差会到 "
        f"{math.degrees(float(naive_err.max())):.1f}°",
    )

    left, right = B.twist_to_wheels(V_MAX, 0.0)
    wl, wr = B.wheel_angular_velocity(left, right)
    check(
        "单位：直行时两轮角速度 = v/r",
        abs(wl - V_MAX / WHEEL_RADIUS) <= 1e-9 and abs(wr - V_MAX / WHEEL_RADIUS) <= 1e-9,
        f"v={V_MAX} m/s → {wl:.3f} rad/s（= {wl * 60 / (2 * math.pi):.1f} RPM）",
    )
    left, right = B.twist_to_wheels(0.0, W_MAX)
    check(
        "单位：正 ω（逆时针左转）时右轮快、左轮慢，且 |v| = ω·b/2",
        abs(left - (-W_MAX * WHEEL_BASE / 2)) <= 1e-9 and abs(right - (-left)) <= 1e-9,
        f"ω={W_MAX:+.3f}（左转）→ 左 {left:+.3f}、右 {right:+.3f} m/s",
    )


# ==== 4. 桥 ================================================================


def check_bridge(spec) -> dict[str, float]:
    calls = {"n": 0}

    def policy(obs: np.ndarray) -> np.ndarray:
        calls["n"] += 1
        return np.array([1.0, 0.0], dtype=np.float32)  # 全速直行

    bridge = B.WebotsBridge(
        policy=policy,
        goal_xy=(spec.start[0] + 5.0, spec.start[1]),
        shield=SafetyShield(),
    )
    ranges = np.full(LIDAR_BEAMS, 8.0)
    frames = [
        B.SensorFrame(stamp=i * SIM_DT, pose=(1.0, 1.0, 0.0), ranges=ranges) for i in range(21)
    ]
    cmds = [bridge.step(f) for f in frames]
    controlled = [c for c in cmds if c.reason != "hold"]
    # 第 1 帧必须立刻给命令（不能等 5 帧后才动），之后每 5 帧一次：
    # 21 帧 → 第 1/5/10/15/20 帧决策，共 5 次。
    check(
        "桥：50 Hz 传感器、10 Hz 决策，首帧立刻决策、之后每 5 帧一次",
        calls["n"] == 5 and len(controlled) == 5,
        f"21 帧里策略被调 {calls['n']} 次、下发新命令 {len(controlled)} 次、其余 16 帧保持",
    )
    check(
        "桥：动作 (1, 0) → v=V_MAX、两轮同速",
        abs(controlled[0].v - V_MAX) <= 1e-9
        and abs(controlled[0].left_rad_s - controlled[0].right_rad_s) <= 1e-9
        and abs(controlled[0].left_rad_s - V_MAX / WHEEL_RADIUS) <= 1e-9,
        f"v={controlled[0].v:.3f} m/s、轮速 {controlled[0].left_rad_s:.2f} rad/s",
    )

    near = np.full(LIDAR_BEAMS, 8.0)
    near[180] = ROBOT_RADIUS + 0.05  # 正前方 0.27 m
    bridge2 = B.WebotsBridge(policy=policy, goal_xy=(10.0, 10.0), shield=SafetyShield())
    cmd = bridge2.step(B.SensorFrame(stamp=0.0, pose=(1.0, 1.0, 0.0), ranges=near))
    check(
        "桥：安全层接线正确（前方 0.27 m → 停车）",
        abs(cmd.v) <= 1e-9 and cmd.reason == "stop",
        f"v={cmd.v:.3f}、reason={cmd.reason}（阈值 {ROBOT_RADIUS + 0.10:.2f} m）",
    )
    return {"n_calls": float(calls["n"])}


# ==== 5. 端到端 dry-run =====================================================


def check_dry_run(spec) -> dict[str, float]:
    """用「A* 路径 + 纯跟踪」当参考策略，跑一遍完整的接口链：

    位姿 → 观测（真地图激光）→ 动作 → 桥的可用性检查 → 轮速 → 差速运动学积分。
    """
    from stage0_env.kinematics import twist_to_action
    from stage3_control.pursuit import PurePursuit
    from stage4_astar.astar import plan, smooth_path

    grid = spec.grid
    goal = np.array(spec.goal, dtype=float)
    path = smooth_path(plan(grid, spec.start, spec.goal).path, grid)
    pursuit = PurePursuit(v_max=0.45, use_motor=False)
    state = np.array([spec.start[0], spec.start[1], spec.start_yaw, 0.0, 0.0], dtype=float)

    def policy(obs: np.ndarray) -> np.ndarray:
        v, omega = pursuit.step(state, path)
        return twist_to_action(v, omega).astype(np.float32)

    bridge = B.WebotsBridge(policy=policy, goal_xy=(goal[0], goal[1]), shield=SafetyShield())
    d0 = float(np.linalg.norm(goal - state[:2]))
    dmin, hit = d0, False
    n_steps = 600
    t0 = time.perf_counter()
    for control in range(n_steps):
        ranges = scan_static(grid, state, r_max=8.0)
        cmd = bridge.step(
            B.SensorFrame(stamp=control * 0.1, pose=(state[0], state[1], state[2]), ranges=ranges)
        )
        for _ in range(B.SUBSTEPS):
            state = rk4_step(state, cmd.v, cmd.omega, SIM_DT)
            state[2] = float(B.wrap_angle(state[2]))
        clear = float(grid.clearance(float(state[0]), float(state[1])))
        dmin = min(dmin, clear)
        if clear < ROBOT_RADIUS:
            hit = True
            break
        if float(np.linalg.norm(goal - state[:2])) < 0.35:
            break
    wall_s = time.perf_counter() - t0
    d1 = float(np.linalg.norm(goal - state[:2]))
    t_sim = (control + 1) * 0.1
    check(
        "端到端 dry-run：A*+纯跟踪经桥驱动，600 步内到达且不穿墙",
        (not hit) and d1 < 0.35 and dmin >= ROBOT_RADIUS,
        f"{control + 1} 个控制步（{t_sim:.1f} s 仿真）后距目标 {d1:.2f} m、"
        f"最近净空 {dmin:.3f} m、穿墙 {hit}、墙钟 {wall_s:.2f} s",
    )
    return {"d0": d0, "d1": d1, "wall_s": wall_s, "t_sim": t_sim, "final": state}


# ==== 6. 出图 ==============================================================


def make_figures(spec, scene: dict[str, float], run: dict[str, float]) -> dict[str, float]:
    setup_matplotlib()
    fig = plt.figure(figsize=(13.2, 4.4))
    ax0 = fig.add_subplot(1, 3, 1)
    ax1 = fig.add_subplot(1, 3, 2)
    ax2 = fig.add_subplot(1, 3, 3)
    draw_map(ax0, spec, title=f"真地图（墙 {int((spec.grid.kind == 1).sum())} 格）", show_robot=True)

    draw_map(ax1, spec, title="", show_robot=False)
    wall_rects = merge_rectangles(spec.grid.kind == 1)
    furn_rects = merge_rectangles(spec.grid.kind == 2)
    for i, (x0, y0, x1, y1) in enumerate(wall_rects):
        ax1.add_patch(plt.Rectangle((x0 * 0.05, y0 * 0.05), (x1 - x0) * 0.05, (y1 - y0) * 0.05,
                                    facecolor=plt.cm.tab10(i % 10), alpha=0.45, edgecolor="k", lw=0.5))
    for i, (x0, y0, x1, y1) in enumerate(furn_rects):
        ax1.add_patch(plt.Rectangle((x0 * 0.05, y0 * 0.05), (x1 - x0) * 0.05, (y1 - y0) * 0.05,
                                    facecolor="#8a8f9c", alpha=0.55, edgecolor="k", lw=0.4))
    ax1.set_title(f"合并成 {len(wall_rects)} + {len(furn_rects)} 个矩形\n"
                  f"若一格一块要 {int((spec.grid.kind == 1).sum() + (spec.grid.kind == 2).sum())} 个 Solid")
    ax1.set_xlim(0, 20)
    ax1.set_ylim(0, 20)
    ax1.set_aspect("equal")

    fov270 = 1.5 * math.pi
    ours = B.ours_angles(LIDAR_BEAMS)
    theirs270 = B.webots_angles(LIDAR_BEAMS, fov=fov270)
    table270 = B.nearest_index_table(LIDAR_BEAMS, fov=fov270)
    seen = table270 >= 0
    deg = np.degrees(ours)
    ax2.axvspan(-180, -135, color="#d9d9d9", alpha=0.7, lw=0)
    ax2.axvspan(135, 180, color="#d9d9d9", alpha=0.7, lw=0)
    err_seen = np.degrees(np.abs(B.wrap_angle(ours[seen] - theirs270[table270[seen]])))
    naive = np.degrees(np.abs(B.wrap_angle(ours - theirs270)))
    ax2.plot(deg[seen], err_seen, "-", color="#1f6fd0", lw=2.0, label="查表（视野内）")
    ax2.plot(deg, naive, "--", color="#d1493f", lw=1.2, label="直接按下标读")
    ax2.axvline(-135, color="k", lw=0.6, ls=":")
    ax2.axvline(135, color="k", lw=0.6, ls=":")
    ax2.text(-120, 42, "盲区 89 束\n（雷达根本看不到）", fontsize=8, color="#555")
    ax2.set_xlabel("束角（度）")
    ax2.set_ylabel("角度误差（度）")
    ax2.set_title("fov=270° 的雷达：直读会错 45°\n查表后视野内 ≤ 0.38°")
    ax2.set_xlim(-180, 180)
    ax2.set_ylim(0, 50)
    ax2.legend(fontsize=8, loc="center")
    ax2.grid(alpha=0.3)
    fig.subplots_adjust(wspace=0.28, left=0.05, right=0.99)
    save_figure(fig, OUT_DIR / "stage11_contract.png")
    return {"fig_kb": (OUT_DIR / "stage11_contract.png").stat().st_size / 1024.0}


# ==== 7. 入口 ==============================================================


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="阶段 11 验收（Webots 契约，dry-run）")
    parser.add_argument("--dry-run", action="store_true", help="本机没装 Webots 时必须用它")
    parser.add_argument("--seed", type=int, default=2001, help="默认挑一张 rooms 风格图，墙多、矩形少，图上看得清")
    args = parser.parse_args(argv)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("阶段 11 验收：Webots 契约（不需要装 Webots）")
    print("=" * 78)
    t0 = time.perf_counter()

    spec = make_map(args.seed, "easy")
    proto = check_proto()
    scene = check_scene(spec)
    check_math()
    check_bridge(spec)
    run = check_dry_run(spec)

    proto_path = OUT_DIR / "stage11_robot.proto"
    world_path = OUT_DIR / "stage11_world.wbt"
    proto_path.write_text(robot_proto_text(), encoding="utf-8")
    world_path.write_text(scene["world_text"], encoding="utf-8")
    check(
        "产物：PROTO 与世界文件已写出",
        proto_path.stat().st_size > 1000 and world_path.stat().st_size > 1000,
        f"{proto_path.name} {proto_path.stat().st_size / 1024:.1f} KB、"
        f"{world_path.name} {world_path.stat().st_size / 1024:.1f} KB",
    )
    figs = make_figures(spec, scene, run)
    check(
        "产物：契约图（矩形合并 + 束角误差）",
        figs["fig_kb"] > 20.0,
        f"{figs['fig_kb']:.0f} KB",
    )

    elapsed = time.perf_counter() - t0
    n_fail = sum(1 for status, *_ in results if status == "FAIL")
    lines = [
        "=" * 78,
        "阶段 11 报告：Webots 契约",
        "=" * 78,
        f"地图：easy seed={args.seed}，{len(results)} 项检查，耗时 {elapsed:.1f} s",
        f"PROTO：{describe_proto(proto)}",
        f"场景：{describe_scene(spec.grid, scene['world_text'])}",
        f"dry-run：起点距目标 {run['d0']:.2f} m → {run['t_sim']:.1f} s 仿真后 {run['d1']:.2f} m",
        "-" * 78,
    ]
    for status, name, _ok, detail in results:
        lines.append(f"[{status}] {name}：{detail}")
    lines.append("-" * 78)
    lines.append(f"总计 {len(results)} 项，失败 {n_fail} 项，耗时 {elapsed:.1f} s")
    report = OUT_DIR / "stage11_report.txt"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("-" * 78)
    print(f"报告写入 {report}")
    print(f"总计 {len(results)} 项，失败 {n_fail} 项，耗时 {elapsed:.1f} s")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
