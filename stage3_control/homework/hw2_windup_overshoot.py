"""==== 阶段 3 · 作业 2：ki 扫一遍 —— 抗饱和是极限环的分水岭 ====

目标
    固定 kp、kd，只把积分增益 ki 从 0 扫到 16，各跑一次 180° 航向环，
    记录「首次进 2° 带 / 超调 / 最后 4 s 稳不稳 / 末段还在不在转」。
    同一张表跑两遍：一遍开着条件积分，一遍关掉。

原理
    ki = 0 时只剩比例项，恒定偏置 bias 会把稳态误差顶在 bias/kp 上，永远抹不平；
    ki 太小，抹得慢；ki 太大，积分在饱和期间攒得太多，冲过头再往回甩，
    关掉抗饱和时甚至会一直转下去 —— 这就是极限环。本作业用数据把这条边界画出来。

运行
    & D:\\Miniconda3\\envs\\emr\\python.exe stage3_control/homework/hw2_windup_overshoot.py

产出
    两张 5 行表（ki × 5 个指标），一张开抗饱和、一张关抗饱和，
    末尾给出一行 [PASS]/[FAIL]，退出码 0 表示通过。
"""
from __future__ import annotations

import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]  # homework 是两级
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from stage0_env.config import W_MAX
from stage3_control.pid import PID, heading_metrics, simulate_heading_loop

#: 要扫的积分增益
KI_GRID = (0.0, 2.0, 4.0, 8.0, 16.0)
#: 比例、微分增益固定
KP = 3.0
KD = 0.10
#: 微分低通时间常数
D_TAU = 0.05
#: 仿真步长，0.02 s
DT = 0.02
#: 航向环拍数，700 拍 = 14 s
N_STEPS = 700
#: 目标航向，180°
TARGET = math.pi
#: 左右轮半径不等造成的恒定偏置，rad/s
BIAS = 0.04
#: 角速度限幅
W_LIM = 0.60
#: 进 2° 带的容差
TOL_DEG = 2.0
#: 尾段取最后多少拍，200 拍 = 4 s
TAIL = 200
#: 算尾段转速取最后多少拍
RATE_WIN = 100


def scan_ki(
    ki_values: tuple[float, ...],
    *,
    anti_windup: bool = True,
    n_steps: int = N_STEPS,
) -> list[dict[str, float]]:
    """对每个 ki 跑一次航向环，返回一列表，每行一个字典。

    返回的字典至少有这些键
        ki            这一行的积分增益
        first_enter   首次进入 ±2° 带的时间，秒（没进过就是 nan）
        overshoot_deg 超调，度（超过 180° 的最大值，没超就是负数或 0）
        tail_max_deg  最后 4 s 里 |误差| 的最大值，度
        final_err_deg 末帧误差，度
        settle_time   稳定时间，秒（heading_metrics 给的口径）
        tail_rate_dps 尾段的平均角速度，度/秒（≈0 表示停住了，≠0 表示还在转）

    提示
        1. `simulate_heading_loop(PID(...), target=TARGET, bias=BIAS,
           w_lim=W_LIM, n_steps=n_steps)` 返回的字典里有 t / theta / err。
        2. 航向在 (-180°, 180°] 上，先 `np.unwrap` 再换角度，否则 180° 附近
           会假跳（直接画会看到一根竖线）。
        3. 超调 = unwrap 后角度的最大值 − 180°。
        4. 尾段转速 = 最后 RATE_WIN 拍的角度差均值 / dt，注意换成度。
    """
    raise NotImplementedError("请先实现 scan_ki()")


def print_table(rows: list[dict[str, float]], title: str) -> None:
    """打印一张表。脚手架，不用你写。"""
    print(title)
    print(f"  {'ki':>5} {'首次进2°(s)':>11} {'超调(°)':>9} {'尾段最大(°)':>12} "
          f"{'末帧(°)':>9} {'稳定(s)':>8} {'尾段转速(°/s)':>14}")
    for r in rows:
        first = f"{r['first_enter']:11.2f}" if np.isfinite(r["first_enter"]) else f"{'—':>11}"
        print(f"  {r['ki']:5.1f} {first} {r['overshoot_deg']:9.2f} "
              f"{r['tail_max_deg']:12.3f} {r['final_err_deg']:9.3f} "
              f"{r['settle_time']:8.2f} {r['tail_rate_dps']:14.2f}")


def main() -> int:
    print("=" * 78)
    print("阶段 3 · 作业 2：ki 扫一遍 —— 抗饱和是极限环的分水岭")
    print("=" * 78)
    try:
        rows_on = scan_ki(KI_GRID, anti_windup=True)
        rows_off = scan_ki(KI_GRID, anti_windup=False)
        print_table(rows_on, "1) 开条件积分（anti_windup=True）")
        print()
        print_table(rows_off, "2) 关条件积分（anti_windup=False）")

        # 抗饱和那一组里，尾段真稳且稳定最快的 ki
        stable = [r for r in rows_on if r["tail_max_deg"] < 0.05]
        best = min(stable, key=lambda r: r["settle_time"]) if stable else rows_on[0]

        row_p = rows_on[0]
        row_8_on = rows_on[3]
        row_8_off = rows_off[3]
        print()
        print(f"3) ki=0：末帧还差 {row_p['final_err_deg']:.3f}°，"
              f"理论值 bias/kp = {math.degrees(BIAS / KP):.3f}°")
        print(f"   ki=8 开抗饱和：超调 {row_8_on['overshoot_deg']:.2f}°、"
              f"尾段最大 {row_8_on['tail_max_deg']:.3f}°、"
              f"尾段转速 {row_8_on['tail_rate_dps']:.2f}°/s")
        print(f"   ki=8 关抗饱和：超调 {row_8_off['overshoot_deg']:.2f}°、"
              f"尾段最大 {row_8_off['tail_max_deg']:.2f}°、"
              f"尾段转速 {row_8_off['tail_rate_dps']:.2f}°/s")
        print(f"   综合最好：ki={best['ki']:.0f}，稳定 {best['settle_time']:.2f} s，"
              f"超调 {best['overshoot_deg']:.2f}°")

        ok = (
            abs(row_p["final_err_deg"] - 0.764) < 0.02
            and row_8_on["tail_max_deg"] < 0.05
            and row_8_on["overshoot_deg"] > 5.0
            and row_8_off["tail_max_deg"] > 100.0
            and abs(row_8_off["tail_rate_dps"]) > 10.0
            and all(r["tail_max_deg"] > 5.0 for r in rows_off[1:])
            and best["ki"] == 8.0
        )
        print("-" * 78)
        print(f" [{'PASS' if ok else 'FAIL'}] 判据：ki=0 稳态误差≈0.76°；ki=8 开抗饱和尾段<0.05°；"
              "ki=8 关抗饱和尾段>100° 且仍在转；关抗饱和时 ki≥2 全部炸")
        print(f" 结论：{'抗饱和在，ki 扫到 16 也稳稳停住；一关，ki≥2 就开始绕圈' if ok else '数据不齐，回看 scan_ki 的口径'}")

        print("-" * 78)
        print("SELF CHECK（答案写在这里，别只写「是」）")
        print(f" 1) ki=0 的末帧误差 {row_p['final_err_deg']:.3f}°，"
              f"它和 bias/kp = {math.degrees(BIAS / KP):.3f}° 是什么关系？")
        print(f" 2) 为什么开着抗饱和 ki=16 反而比 ki=8 稳，一关掉就变成绕圈？")
        print(f" 3) 关抗饱和那一组尾段转速 {row_8_off['tail_rate_dps']:.1f}°/s，"
              "说明车在做什么运动？为什么这比「末帧差 21.6°」更能定性？")
        return 0 if ok else 1
    except NotImplementedError as exc:  # 唯一允许的 try/except
        print(f"还没做完：{exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
