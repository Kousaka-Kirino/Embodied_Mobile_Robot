"""==== 阶段 3 · 作业 6：安全层的盲区 —— 60° 楔形能看见什么 ====

目标
    1) 用合成激光造一根柱子，沿横向偏移 y = 0 / 0.3 / 0.6 / 0.9 m 扫过去，
       看安全层在哪个偏移上仍然触发、哪个偏移上直接放行。
    2) 在 3.6 m 见方的房间里全速朝墙开，分别在开 / 关安全层两种情况下
       跑闭环，确认「开的时候停得住、关的时候一定撞」。

原理
    安全层只看车头 ±30° 的楔形（wedge_deg = 60），楔形内最近距离小于
    stop_dist = 车半径 + 0.10 = 0.32 m 就急停，小于 slow_dist 就按刹车
    距离限速。可是柱子一旦偏出 ±30°，它在雷达上根本不存在 —— 车会以
    全速从旁边擦过去。这不是 bug，是设计取舍：侧向安全交给路径膨胀和
    上层规划，安全层只保「这一拍正前方撞不上」。

运行
    & D:\\Miniconda3\\envs\\emr\\python.exe stage3_control/homework/hw6_shield_scan_offsets.py

产出
    1) 横向偏移扫描表（偏移、方位角、距离、d_front、判据、限速）
    2) +45° 盲区复现
    3) 房间撞墙的停车点与最小净空
    末尾 [PASS]/[FAIL]，退出码 0 表示通过。
"""
from __future__ import annotations

import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]  # homework 是两级
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from stage0_env.config import (
    GRID_N,
    GRID_RES,
    LIDAR_BEAMS,
    ROBOT_RADIUS,
    SIM_DT,
    V_MAX,
)
from stage0_env.kinematics import exact_step
from stage1_maps.grid import KIND_FREE, KIND_WALL, GridMap
from stage2_perception.lidar import scan
from stage3_control.shield import SafetyShield, beam_angles

#: 合成柱子的前方距离
FORWARD = 0.60
#: 横向偏移扫描
OFFSETS = (0.0, 0.3, 0.6, 0.9)
#: 房间内边长
ROOM_INNER = 3.6
#: 雷达扫描的随机种子，固定住才能复现
SEED = 7
#: 闭环最多跑多少拍
MAX_STEPS = 400
#: 仿真步长
DT = SIM_DT


def make_box_room(inner: float = ROOM_INNER) -> tuple[GridMap, float]:
    """造一个 3.6 m 见方、中心在 (10, 10) 的封闭房间。

    返回 (栅格地图, 右侧墙内表面的 x 坐标)。脚手架，不用你写。
    """
    centers = (np.arange(GRID_N) + 0.5) * GRID_RES
    xx, yy = np.meshgrid(centers, centers, indexing="xy")
    lo, hi = 10.0 - inner / 2.0, 10.0 + inner / 2.0
    wall = (xx < lo) | (xx > hi) | (yy < lo) | (yy > hi)
    kind = np.where(wall, KIND_WALL, KIND_FREE).astype(np.uint8)
    return GridMap(free=~wall, kind=kind), hi


def scan_offsets(
    offsets: tuple[float, ...],
    *,
    forward: float = FORWARD,
) -> list[dict[str, float | str]]:
    """在车头前方 forward 米、横向偏移 y 处放一根理想柱子，逐一看安全层反应。

    返回的字典至少有这些键
        offset      横向偏移 y，米
        bearing_deg 柱子相对车头的方位角，度（正 = 左）
        range_m     雷达到柱子的真实距离，米
        d_front     安全层量到的楔形内最近距离（没看见就是 inf）
        reason      安全层的判据：pass / slow / stop
        v_out       安全层输出的线速度，m/s

    提示
        1. `beam_angles(LIDAR_BEAMS)` 给出 360 束的方位角，第 180 束是 0°。
        2. 柱子方位角 = atan2(y, forward)，距离 = hypot(forward, y)。
        3. 造一个全是 inf 的 ranges，把方位角最接近的那一束改成真实距离，
           其余保持 np.inf（代表「这一束什么都没看见」）。
        4. `SafetyShield().filter(V_MAX, 0.0, ranges)` 返回 ShieldDecision，
           读它的 d_front / reason / v_out。
    """
    raise NotImplementedError("请先实现 scan_offsets()")


def drive_into_wall(
    *,
    enabled: bool = True,
    max_steps: int = MAX_STEPS,
) -> dict[str, float | bool]:
    """从 (10, 10) 朝 +x 全速开，撞墙前安全层管不管用。

    返回的字典至少有这些键
        hit        是否撞上（车心到墙距离 ≤ 车半径）
        min_clear  整段里车心到墙的最小净空，米
        x_end      结束时车心的 x，米
        v_end      结束时线速度，m/s
        n_steps    实际跑了多少拍
        wall_x     右侧墙内表面的 x，米

    提示
        1. `make_box_room()` 给 (grid, wall_x)。
        2. 状态用 5 维 [x, y, θ, v, ω]，起点 [10, 10, 0, 0, 0]。
        3. 每拍：`scan(grid, (x, y, θ), rng=rng)` 拿 ranges，
           `SafetyShield(enabled=enabled).filter(V_MAX, 0.0, ranges,
           v_cur=st[3], dt=DT)` 拿决策，再 `exact_step(st, v, w, DT)` 推一步，
           最后把 st[3], st[4] 改成决策输出的 v、w。
        4. 每拍用 `grid.clearance(x, y)` 更新 min_clear；一旦净空 ≤ 车半径
           就记 hit 并 break。
        5. rng 用 `np.random.default_rng(SEED)`，否则每次数字都不一样。
    """
    raise NotImplementedError("请先实现 drive_into_wall()")


def main() -> int:
    print("=" * 78)
    print("阶段 3 · 作业 6：安全层的盲区 —— 60° 楔形能看见什么")
    print("=" * 78)
    try:
        rows = scan_offsets(OFFSETS)
        print(f"1) 柱子放在车头前方 {FORWARD:.2f} m，横向偏移 y 扫描")
        print(f"   {'y(m)':>5} {'方位角(°)':>10} {'距离(m)':>8} {'d_front':>9} "
              f"{'判据':>6} {'v_out':>7}")
        for r in rows:
            d_front = "inf" if not np.isfinite(r["d_front"]) else f"{r['d_front']:.3f}"
            print(f"   {r['offset']:5.1f} {r['bearing_deg']:10.2f} {r['range_m']:8.3f} "
                  f"{d_front:>9} {r['reason']:>6} {r['v_out']:7.3f}")

        # 2) 正 45° 方向 0.50 m 一根柱子：教科书式的盲区
        angles = beam_angles(LIDAR_BEAMS)
        ranges = np.full(LIDAR_BEAMS, np.inf)
        ranges[int(np.argmin(np.abs(angles - math.radians(45.0))))] = 0.50
        dec45 = SafetyShield().filter(V_MAX, 0.0, ranges)
        print(f"2) +45° 方向 0.50 m 一根柱子：d_front="
              f"{'inf' if not np.isfinite(dec45.d_front) else f'{dec45.d_front:.3f}'}，"
              f"判据 {dec45.reason}，限速 {dec45.v_out:.3f} m/s")

        # 3) 真地图：3.6 m 房间全速撞墙
        on = drive_into_wall(enabled=True)
        off = drive_into_wall(enabled=False)
        theory = float(on["wall_x"]) - (ROBOT_RADIUS + 0.10)
        print(f"3) {ROOM_INNER:.1f} m 见方房间，从 (10, 10) 朝 +x 全速 {V_MAX:.2f} m/s")
        print(f"   开安全层：撞={'是' if on['hit'] else '否'}  最小净空 {on['min_clear']:.3f} m  "
              f"停 x={on['x_end']:.3f}（理论 {theory:.3f}）  末速 {on['v_end']:.3f}")
        print(f"   关安全层：撞={'是' if off['hit'] else '否'}  "
              f"最小净空 {off['min_clear']:.3f} m  x={off['x_end']:.3f}")

        ok = (
            rows[0]["reason"] != "pass"
            and rows[1]["reason"] != "pass"
            and rows[2]["reason"] == "pass"
            and rows[3]["reason"] == "pass"
            and rows[0]["v_out"] < 0.5
            and rows[3]["v_out"] == V_MAX
            and dec45.reason == "pass"
            and (not on["hit"])
            and on["min_clear"] >= 0.30
            and on["v_end"] == 0.0
            and abs(on["x_end"] - theory) < 0.02
            and bool(off["hit"])
            and not bool(off["hit"] and on["hit"])
        )
        print("-" * 78)
        print(f" [{'PASS' if ok else 'FAIL'}] 判据：y=0/0.3 触发、y=0.6/0.9 放行；"
              "+45° 放行；开安全层不撞且停在理论点 ±2 cm；关安全层必撞")
        print(f" 结论：{'楔形边界就是盲区边界，正前方保得住、侧后方交给上层' if ok else '有一项不对，先查方位角和 rng'}")

        print("-" * 78)
        print("SELF CHECK（答案写在这里，别只写「是」）")
        print(f" 1) y=0.3 的柱子方位角 {rows[1]['bearing_deg']:.2f}°，"
              f"为什么它还能被看见，而 y=0.6（{rows[2]['bearing_deg']:.2f}°）就消失了？")
        print(f" 2) 开安全层停在 x={on['x_end']:.3f}，理论 {theory:.3f}，"
              f"差 {abs(on['x_end'] - theory) * 1000:.0f} mm 是从哪来的？")
        print(f" 3) 关安全层最小净空 {off['min_clear']:.3f} m、"
              f"车半径 {ROBOT_RADIUS:.2f} m，说明什么？")
        return 0 if ok else 1
    except NotImplementedError as exc:  # 唯一允许的 try/except
        print(f"还没做完：{exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

