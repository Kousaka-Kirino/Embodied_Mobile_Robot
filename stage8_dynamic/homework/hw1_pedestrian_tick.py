"""==============================================================================
阶段 8 · 作业 1：一秒钟十次，行人怎么走一步
==============================================================================

目标
----
写一个 30 行的 ``step_one()``，让一个行人按「当前朝向 + 速度」往前迈一拍，
并守住两条不许破的规矩：

1. **撞墙就原地不动**——不是「退一点」也不是「滑一下」，是位置逐位不变；
2. **朝向必须落在 (-π, π]**——不是「大概是这个方向」，是每次出去都规整过。

原理
----
一步的几何只有一行：

    new_xy = xy + v · Δt · [cos ψ, sin ψ]

「能不能走」的判据是「走完之后还站得稳」：

    blocked ⇔ (new_xy 出界) 或 (clearance(new_xy) < radius + 0.02)

判的是**终点**，不是途中。因为一步只有 5 cm（0.5 m/s × 0.1 s），
中途出事的概率远小于终点查一次的成本；真正需要细查的是**更小的一步**
（见 README §7.4 的死锁）。

朝向为什么要 wrap：角度是周期量，``-1330.2°`` 和它的等价角是同一个方向，
但「最短转向」要拿它做减法，累加到几百度之后浮点误差会把方向判反
（README §7.3 就是这次事故）。所以**每一次写出 heading 都归一到 (-π, π]**。

运行
----
    python stage8_dynamic/homework/hw1_pedestrian_tick.py

产出
----
终端：
    1) 8 个方向各走 100 拍的「迈出去 / 被挡住 / 最小净空」表
    2) 三次边界检查：wrap 后的角度、贴墙点原地不动、步长逐位等于 v·Δt
    3) 一条 [PASS] 判据行与三问 SELF CHECK
"""
from __future__ import annotations

import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]      # homework 是两级
sys.path.insert(0, str(ROOT))

import numpy as np

from stage0_env.config import CONTROL_DT, GRID_RES, PED_RADIUS
from stage1_maps.mapgen import make_map

# ==== 1. 常量 ====
#: 行人的速度（米/秒）。取 0.5：比 PED_RADIUS 的量级大一点，一步 5 cm，看得出方向。
SPEED = 0.50
#: 每个方向走多少拍。100 拍 = 10 s = 5 m，足够撞上墙。
STEPS = 100
#: 8 个方向：0°/45°/…/315°。
DIRECTIONS = 8
#: 判据：走完之后的最小净空不得小于 PED_RADIUS（米）。留 1e-9 给浮点。
CLEAR_TOL = 1e-9


# ==== 2. 待实现 ====
def step_one(
    pos: np.ndarray,
    heading: float,
    speed: float,
    grid,
    *,
    dt: float = CONTROL_DT,
    radius: float = PED_RADIUS,
) -> tuple[np.ndarray, float, bool]:
    """走一步。

    要求
    ----
    - 候选点 = ``pos + speed·dt·[cos ψ, sin ψ]``；
    - 「走不了」= 候选点出界，**或** ``grid.clearance(x, y) < radius + 0.02``；
    - 走不了：位置逐位不变（返回的是输入 ``pos`` 的副本，不是近似值）、朝向上报、``False``；
    - 走得动：返回候选点、朝向上报、``True``；
    - 朝向上报一律 wrap 到 ``(-π, π]``（输入的 heading 也可能是 7.0 这种数）。

    提示：``grid.in_bounds_xy(x, y)`` 与 ``grid.clearance(x, y)`` 都在阶段 1 的
    ``GridMap`` 上；不要自己去查 ``grid.free`` 的索引，世界坐标和栅格索引换算过两次
    就一定会错（``grid.cell_of`` 是给需要整数下标的地方用的）。
    """
    raise NotImplementedError("请先实现 step_one()")


# ==== 3. 主流程 ====
def wrap(h: float) -> float:
    """把角度压到 (-π, π]。（这个几何小工具不用你写，直接用。）"""
    return (float(h) + math.pi) % (2.0 * math.pi) - math.pi


def scan_tight(grid) -> tuple[float, float] | None:
    """找一格「站得稳但再走一步就撞」的位置。

    做法：在 ``grid.free`` 里找一格，它到墙的净空落在 ``[PED_RADIUS, PED_RADIUS + 0.05)``，
    返回它的世界坐标。找到返回坐标，找不到返回 ``None``——找不到不是错误，
    只是这张图没有这么贴墙的自由格（验收里会如实打印）。
    """
    free = grid.free
    ny, nx = free.shape
    for iy in range(ny):
        for ix in range(nx):
            if not free[iy, ix]:
                continue
            x, y = grid.world_of(ix, iy)
            c = float(grid.clearance(x, y))
            if PED_RADIUS + CLEAR_TOL <= c < PED_RADIUS + GRID_RES:
                return float(x), float(y)
    return None


def main() -> int:
    print("=" * 78)
    print(" 作业 1：一秒钟十次，行人怎么走一步")
    print("=" * 78)
    print()

    try:
        spec = make_map(2323, "dynamic")
        grid = spec.grid
        start = np.asarray(spec.start, dtype=float)

        print(f" 地图 seed={spec.seed}（{spec.difficulty}），起点 "
              f"({start[0]:.3f}, {start[1]:.3f})，{DIRECTIONS} 个方向各走 {STEPS} 拍"
              f"（{SPEED:.2f} m/s，一拍 {SPEED * CONTROL_DT:.3f} m）")
        print()

        # ---- 3.1 八方向各走 100 拍 ----
        header = (f"   {'方向':>6}{'迈出去':>8}{'被挡住':>8}"
                  f"{'最小净空':>12}{'最大步长误差':>14}")
        print(header)
        print("   " + "-" * 74)

        moved_all = 0
        blocked_all = 0
        worst_clear = float("inf")
        worst_step_err = 0.0
        bad_clear = 0

        for k in range(DIRECTIONS):
            h0 = -math.pi + 2.0 * math.pi * k / DIRECTIONS
            pos = start.copy()
            heading = h0
            moved = 0
            blocked = 0
            local_clear = float("inf")
            local_err = 0.0

            for _ in range(STEPS):
                new_pos, heading, ok = step_one(pos, heading, SPEED, grid)
                if ok:
                    d = float(np.linalg.norm(new_pos - pos))
                    local_err = max(local_err, abs(d - SPEED * CONTROL_DT))
                    moved += 1
                else:
                    # 走不动时：位置必须逐位不变
                    if not np.array_equal(new_pos, pos):
                        local_err = float("inf")
                    blocked += 1
                pos = new_pos
                c = float(grid.clearance(float(pos[0]), float(pos[1])))
                local_clear = min(local_clear, c)
                if c < PED_RADIUS - CLEAR_TOL:
                    bad_clear += 1
                if not (-math.pi - 1e-12 < heading <= math.pi + 1e-12):
                    bad_clear += 1

            moved_all += moved
            blocked_all += blocked
            worst_clear = min(worst_clear, local_clear)
            worst_step_err = max(worst_step_err, local_err)
            print(f"   {math.degrees(h0):>6.1f}{moved:>8d}{blocked:>8d}"
                  f"{local_clear:>10.3f} m{local_err:>12.1e} m")

        print()
        print(f"   合计：迈出 {moved_all} 拍 / 被挡 {blocked_all} 拍；"
              f"全程最小净空 {worst_clear:.3f} m（阈值 {PED_RADIUS:.3f} m）；"
              f"越线或朝向越界 {bad_clear} 次")
        print()

        # ---- 3.2 wrap：输入一个已经越界的角度 ----
        raw = 7.0
        _, h_wrapped, _ = step_one(start, raw, 0.0, grid)
        wrap_ok = -math.pi < h_wrapped <= math.pi and abs(h_wrapped - wrap(raw)) < 1e-12
        print(f"   wrap 检查：heading={raw:.3f} rad → {h_wrapped:.3f} rad"
              f"（-π={-math.pi:.3f}, π={math.pi:.3f}），落在 (-π, π]：{wrap_ok}")

        # ---- 3.3 贴墙：一步都不许挪 ----
        tight = scan_tight(grid)
        blocked_ok = False
        block_detail = "这张图上没有找到贴墙的自由格，跳过"
        if tight is not None:
            spot = np.asarray(tight, dtype=float)
            for k in range(16):
                h = -math.pi + 2.0 * math.pi * k / 16
                nxt, _, ok = step_one(spot, h, SPEED, grid)
                if not ok:
                    disp = float(np.linalg.norm(nxt - spot))
                    blocked_ok = disp == 0.0 and np.array_equal(nxt, spot)
                    block_detail = (f"贴墙点 ({spot[0]:.3f}, {spot[1]:.3f})、"
                                    f"朝向 {math.degrees(h):.1f}°：位移 {disp:.1e} m")
                    break
        print(f"   贴墙检查：{block_detail}")

        print()
        ok = (bad_clear == 0
              and worst_step_err < 1e-12
              and worst_clear >= PED_RADIUS - CLEAR_TOL
              and wrap_ok
              and blocked_ok)

        print(" SELF CHECK（答案写在这里，别只写「是」）")
        print(f"  1. 为什么判「终点净空」而不是「沿途净空」？一步 {SPEED * CONTROL_DT:.3f} m，"
              f"正好一格（GRID_RES = {GRID_RES:.2f} m），终点够了沿途就差不到哪去；"
              f"真出事的是一步 5 cm 却去探 0.60 m 的那种（README §7.4）。")
        print(f"  2. 走不动时为什么要求「逐位不变」而不是「误差小于 1e-9」？"
              f"因为下一拍的位置由这一拍决定：一次 1e-9 的漂移会在 100 拍里被放大，"
              f"而「原地不动」是一个可以逐位断言的强条件（实测 {block_detail.split('：')[-1]}）。")
        print(f"  3. 为什么 wrap 要放在 step_one 里，不放在调用方？"
              f"因为 heading 是行人的状态，任何写回状态的地方都得规整；"
              f"放在调用方，第一个忘记调的循环就会把角度累到 {762.0:.0f}° 以上。")
        print()
        print(f" [{'PASS' if ok else 'FAIL'}] 判据：8 个方向各 100 拍，越线 0 次；"
              f"最小净空 {worst_clear:.3f} m ≥ {PED_RADIUS:.3f} m；"
              f"步长误差 {worst_step_err:.1e} m < 1e-12 m；"
              f"wrap 与贴墙原地不动都成立：{wrap_ok and blocked_ok}")
        return 0 if ok else 1

    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        print(" 提示：先看 step_one() 的 docstring「要求」四条，再对着 README §2.4 的"
              "个人空间环看「为什么终点判据就够」。")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
