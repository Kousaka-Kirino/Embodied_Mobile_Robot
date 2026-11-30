"""==============================================================================
阶段 10 · 作业 6：安全层的「刹得住」到底怎么验（★★☆）

目标
    用 stage3_control.shield.SafetyShield 扫一组「前向距离 × 命令速度」，
    得到一张允许速度表，画成曲线，并逐个格子验证：
        刹车距离 v²/(2a)  ≤  净空 d_front − stop_dist
    这就是「加安全层不是涨分，是刹得住」这句话的可计算版本。

原理
    SafetyShield 的三条规则（从紧到松）：
        d_front ≤ stop_dist(=0.32)      → v=0，reason="stop"
        d_front < slow_dist(=1.80)      → v ≤ √(2·a·(d_front − stop_dist))
        d_front / v < horizon(=1.5)     → v ≤ d_front / horizon
    两条限速同时算，取小的。前向 0.34 m 时：
        刹车距离项 √(2·1.5·0.02) = 0.2449
        TTC 项     0.34 / 1.5   = 0.2267   ← 真正起作用的是它
    所以「0.227」不是刹车距离算出来的，报告里要能说清这一点。

    验证的那条不等式来自运动学：以 v 刹车、减速度 a，滑行距离是 v²/(2a)。
    要求这段距离不超过剩余净空，否则就是「命令了一个刹不住的速度」。

运行
    python stage10_eval/homework/hw6_shield_margin.py

产出
    终端 1) 允许速度表（距离 × 命令速度）
         2) 「刹距 ≤ 净空」的逐格检查结果与违反数
         3) 三行 SELF CHECK，最后一行 [PASS] 才算做完
    文件 stage10_eval/homework/outputs/hw6_shield_margin.png
=============================================================================="""

from __future__ import annotations

import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]  # homework 是两级
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stage0_env import config as C  # noqa: E402
from stage0_env.plotting import save_figure, setup_matplotlib  # noqa: E402
from stage3_control.shield import SafetyShield  # noqa: E402

# ==== 1. 常量 ====

#: 要扫的前向距离（米）：从「刚好压到停距」到「完全空旷」
DISTANCES: np.ndarray = np.array(
    [0.30, 0.32, 0.34, 0.40, 0.50, 0.60, 0.80, 1.00, 1.20, 1.60, 1.90, 2.00]
)

#: 三条命令速度（m/s），最大不超过 V_MAX
V_CMDS: tuple[float, ...] = (0.20, 0.40, 0.60)

#: 车静止时的当前速度（扫表时车都是停着的，最容易骗过安全层）
V_CUR: float = 0.0

#: 图存哪
OUT_DIR: pathlib.Path = ROOT / "stage10_eval" / "homework" / "outputs"
OUT_PNG: pathlib.Path = OUT_DIR / "hw6_shield_margin.png"

#: 浮点比较的容差（米）
EPS_M: float = 1e-9


# ==== 2. 待实现 ====


def allowed(shield: SafetyShield, d_front: float, v_cmd: float) -> tuple[float, str]:
    """把 360 束激光全设成 d_front，问安全层「这个速度能不能给」。

    要求
    ----
    - ranges = np.full(C.LIDAR_BEAMS, d_front)。
    - 调 shield.filter(v_cmd, 0.0, ranges, v_cur=V_CUR, dt=C.CONTROL_DT)。
      dt 必须传 CONTROL_DT（0.10），不能吃默认的 0.02——限速斜坡是按控制周期算的。
    - 返回 (decision.v_out, decision.reason)，v_out 转成 float。

    返回
    ----
    (允许速度, 原因)
    """
    ranges = np.full(C.LIDAR_BEAMS, float(d_front))
    decision = shield.filter(v_cmd, 0.0, ranges, v_cur=V_CUR, dt=C.CONTROL_DT)
    return (float(decision.v_out), str(decision.reason))


def brake_distance(v: float, *, a: float = C.A_MAX) -> float:
    """以速度 v、减速度 a 刹停所需的距离（米）：v²/(2a)。"""
    return float(v * v / (2.0 * a))


def sweep(shield: SafetyShield, distances: np.ndarray, v_cmds: tuple[float, ...]) -> np.ndarray:
    """扫表，返回形状 (len(v_cmds), len(distances)) 的允许速度矩阵。

    要求
    ----
    - 外层循环命令速度、内层循环距离（顺序固定，图和表的行都要按它对）。
    - 用 allowed() 拿速度，只填 v_out，不管 reason。
    - 返回 float 的 ndarray，不要 object 数组。

    返回
    ----
    np.ndarray，形状 (len(v_cmds), len(distances))
    """
    out = np.zeros((len(v_cmds), len(distances)), dtype=float)
    for i, v_cmd in enumerate(v_cmds):
        for j, d in enumerate(distances):
            out[i, j] = allowed(shield, float(d), float(v_cmd))[0]
    return out


def clearance(d_front: float, *, stop_dist: float) -> float:
    """净空：d_front − stop_dist，裁到 ≥ 0。"""
    return float(max(0.0, d_front - stop_dist))


def plot_curves(
    distances: np.ndarray,
    v_cmds: tuple[float, ...],
    grid: np.ndarray,
    stop_dist: float,
    path: pathlib.Path,
) -> pathlib.Path:
    """画「允许速度 vs 前向距离」三根曲线 + 刹车理论上界，存到 path。

    要求
    ----
    - setup_matplotlib() 先调，再 import matplotlib.pyplot。
    - 三根实线是扫出来的 grid（每个 v_cmd 一根），一根虚线画
      v = √(2·a·(d − stop_dist))（d > stop_dist 的部分），它与实线相切/相交的位置
      就是「刹距 = 净空」的边界。
    - 竖线标 stop_dist；横轴 d_front（m）、纵轴允许速度（m/s）。
    - path.parent 不存在就建；用 save_figure() 存，返回 path。

    返回
    ----
    pathlib.Path
    """
    setup_matplotlib()
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9.6, 5.4))
    colors = ("#1f77b4", "#ff7f0e", "#2ca02c")
    for i, v_cmd in enumerate(v_cmds):
        ax.plot(
            distances, grid[i], marker="o", markersize=4, linewidth=1.6,
            color=colors[i % len(colors)], label=f"允许速度（cmd={v_cmd:.2f}）",
        )
    gap = np.clip(distances - stop_dist, 1e-9, None)
    ax.plot(
        distances, np.sqrt(2.0 * C.A_MAX * gap), color="0.35", linestyle="--",
        linewidth=1.4, label=r"刹车上界 $\sqrt{2a(d-d_{stop})}$",
    )
    ax.axvline(stop_dist, color="#d62728", linestyle=":", linewidth=1.4)
    ax.annotate(
        f"stop_dist={stop_dist:.2f} m", xy=(stop_dist, C.V_MAX * 0.92),
        xytext=(stop_dist + 0.16, C.V_MAX * 0.92), fontsize=9, color="#d62728",
    )
    ax.axhline(C.V_MAX, color="0.6", linewidth=0.8, linestyle="-.")
    ax.set_xlabel("前向距离 d_front（m）")
    ax.set_ylabel("允许速度（m/s）")
    ax.set_title(
        f"安全层允许速度：停距 {stop_dist:.2f} m 以内=0，"
        f"之后取「刹车项」与「TTC 项」的较小者"
    )
    ax.set_ylim(-0.02, C.V_MAX * 1.12)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    return save_figure(fig, path)


# ==== 3. 主流程 ====


def main() -> int:
    print("=" * C.LINE_WIDTH)
    print(" 阶段 10 · 作业 6：安全层的允许速度表与刹距校验")
    print("=" * C.LINE_WIDTH)

    try:
        shield = SafetyShield()
        stop_dist = float(shield.stop_dist)
        print()
        print(f" stop_dist = ROBOT_RADIUS + STOP_MARGIN = {C.ROBOT_RADIUS:.2f} + "
              f"{stop_dist - C.ROBOT_RADIUS:.2f} = {stop_dist:.2f} m，"
              f"slow_dist = {shield.slow_dist:.2f} m，horizon = {shield.horizon:.2f} s")

        grid = sweep(shield, DISTANCES, V_CMDS)

        print()
        head = " 距离(m)" + "".join(f"  cmd={v:.2f}" for v in V_CMDS) + "   原因"
        print(head)
        print(" " + "-" * (C.LINE_WIDTH - 2))
        for j, d in enumerate(DISTANCES):
            cells = "".join(f"{grid[i, j]:>10.3f}" for i in range(len(V_CMDS)))
            reason = allowed(shield, float(d), max(V_CMDS))[1]
            print(f" {d:>7.2f}{cells}   {reason}")

        print()
        print(" 逐格校验：刹车距离 v²/(2a) ≤ 净空 d_front − stop_dist")
        print(" " + "-" * (C.LINE_WIDTH - 2))
        worst_ratio = 0.0
        worst_cell = ("", 0.0, 0.0)
        violations = 0
        for i, v_cmd in enumerate(V_CMDS):
            for j, d in enumerate(DISTANCES):
                v_out = float(grid[i, j])
                gap = clearance(float(d), stop_dist=stop_dist)
                need = brake_distance(v_out)
                ratio = need / gap if gap > 0 else 0.0
                if need > gap + EPS_M:
                    violations += 1
                if ratio > worst_ratio:
                    worst_ratio = ratio
                    worst_cell = (f"cmd={v_cmd:.2f} d={d:.2f}", need, gap)
        print(f" 违反 {violations} 格 / 共 {len(V_CMDS) * len(DISTANCES)} 格；"
              f"最紧的一格 {worst_cell[0]}：刹距 {worst_cell[1]:.4f} m vs 净空 "
              f"{worst_cell[2]:.4f} m（占用 {worst_ratio * 100:.0f}%）")

        out = plot_curves(DISTANCES, V_CMDS, grid, stop_dist, OUT_PNG)
        print(f" 图已存：{out.relative_to(ROOT)}（{out.stat().st_size // 1024} KB）")

        # ---- SELF CHECK（答案写在这里，别只写「是」） ----
        print()
        print(" SELF CHECK（答案写在这里，别只写「是」）")
        print(" " + "-" * (C.LINE_WIDTH - 2))

        v34, r34 = allowed(shield, 0.34, 0.60)
        v32, r32 = allowed(shield, 0.32, 0.60)
        v20, r20 = allowed(shield, 2.00, 0.60)
        print(f" 1) 前向 0.34 m、命令 0.60 → {v34:.3f} m/s（{r34}）；"
              f"0.32 → {v32:.3f}（{r32}）；2.00 → {v20:.3f}（{r20}）。"
              f"0.34 时是哪一条规则在卡？")
        print(f" 2) 0.34 m 时两条限速分别给 "
              f"{float(shield.max_speed_for_gap(0.34 - stop_dist)):.4f}（刹车项）与 "
              f"{0.34 / shield.horizon:.4f}（TTC 项），取哪个？")
        print(f" 3) 最紧的一格占了净空的 {worst_ratio * 100:.0f}%。"
              f"如果只留 5% 余量，哪个 cmd 会先违反？")

        ok1 = abs(v34 - 0.34 / shield.horizon) < 1e-6
        ok2 = v32 == 0.0 and r32 == "stop"
        ok3 = abs(v20 - C.V_MAX) < 1e-6 and violations == 0
        ok = ok1 and ok2 and ok3
        print()
        print(
            f" [{'PASS' if ok else 'FAIL'}] 判据：0.34 m 的输出 {v34:.4f} = TTC 项 "
            f"{0.34 / shield.horizon:.4f}（差 {abs(v34 - 0.34 / shield.horizon):.2e}）；"
            f"0.32 m 触发 stop（v={v32:.3f}，{r32}）；2.00 m 原样放行 "
            f"{v20:.3f}；刹距违反 {violations} 格"
        )
        return 0 if ok else 1
    except NotImplementedError as exc:  # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        print(" 提示：先写 allowed() 并让 0.34 m 那格打印出 0.227，再写 sweep()。")
        print("       卡住时看 stage10_eval/homework/HW10_提示.md 第 6 题。")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
