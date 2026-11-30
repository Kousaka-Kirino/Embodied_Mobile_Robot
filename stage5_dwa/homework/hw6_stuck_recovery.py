"""
============================================================================
阶段 5 · 作业 6：死胡同里的恢复次数 —— 恢复到底救了什么（★★★）
============================================================================
目标
----
`DwaController` 的卡死检测只有 6 行：位置 2 s 内没挪够 0.10 m，就原地转
0.8 s（v=0、|ω|=0.8×1.2=0.96），并把 `n_recover` 加一。它很像「保险」，
但保险保的是什么？这道题在一条**没有出口**的死胡同里量三档 `stuck_time`：

    2.0 s  config 默认
    0.3 s  过度灵敏
    inf    关掉恢复

记录：恢复次数、阻塞拍数、20 s 后停在哪儿、离墙多远、一共走了多少路、
平均速度，以及 2.0 s 与 inf 两次的轨迹最大偏差。

预期会看到三件事：

    1. 默认 2 s：恢复 7 次，但终点与「关掉恢复」逐点相同 —— 因为它是在
       车已经停稳之后才触发的，转完一圈又回到同一个朝向；
    2. inf：恢复 0 次，终点一模一样 —— 说明在这张图里恢复没改变行为；
    3. 0.3 s：恢复 23 次，只走了 0.13 m —— 车被自己的恢复锁死：
       每 0.3 s 就被判定卡死、转 0.8 s，永远攒不够 0.10 m 的位移。

结论：`stuck_time` 是「灵敏度」，不是「能力」。恢复只买到一个东西：
不在同一个朝向上耗死；要真出死胡同，得靠阶段 7 的全局重规划。

原理
----
    卡死判据（dwa.py）：

        if 位移(anchor -> state) >= STUCK_DISP(0.10): anchor = state
        if now - anchor_time >= stuck_time and now >= recover_until:
            recover_until = now + recover_time(0.8); n_recover += 1; 方向取反

    恢复期的指令固定是 (0, ±0.96) —— **只转不走**，所以恢复本身不可能
    把车挪出死胡同；它能改的只有朝向，朝向变了，下一拍 135 条候选的
    打分才会变。

运行
----
    python stage5_dwa/homework/hw6_stuck_recovery.py

产出
----
    终端：3 行对比表、2.0 vs inf 的轨迹最大偏差、恢复「救不了」的判据、
          一行 [PASS]/[FAIL]
============================================================================
"""
from __future__ import annotations

import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]   # homework 是两级
sys.path.insert(0, str(ROOT))

import numpy as np

from stage0_env.config import CONTROL_DT, DWA_RECOVER_TIME, GRID_RES, SIM_DT
from stage0_env.kinematics import limit_twist, rk4_step
from stage1_maps.grid import GridMap
from stage5_dwa.dwa import DwaController

#: 房间内边长（米）。四周自动加 0.2 m 厚的墙。
ROOM_INNER = 5.0
#: 死胡同的墙：x ∈ [cx-1.25, cx-1.15]、y ∈ [cy-1.6, cy+1.6]，整段封死。
WALL_DX = (-1.25, -1.15)
WALL_DY = (-1.6, 1.6)
#: 闭环预算（秒）。
BUDGET = 20.0
#: 三档 stuck_time。
STUCK_TIMES: tuple[float, ...] = (2.0, 0.3, math.inf)


def box_room(inner: float = ROOM_INNER, res: float = GRID_RES) -> GridMap:
    """造一个四周有墙的空房间（墙厚 0.2 m = 4 格），返回 GridMap。"""
    n = int(round(inner / res))
    wall = 4
    free = np.zeros((n + 2 * wall, n + 2 * wall), dtype=bool)
    free[wall:-wall, wall:-wall] = True
    kind = np.zeros_like(free, dtype=np.uint8)
    kind[~free] = 1
    return GridMap.from_free(free, kind, res)


def build_scene() -> tuple[GridMap, np.ndarray, np.ndarray, np.ndarray]:
    """造死胡同场景，返回 (grid, state0, path, goal)。

    提示
    ----
    - 先 `box_room()`，再复制 `free`/`kind` 并把墙段置 False / 1，
      最后用 `GridMap.from_free(free, kind, res)` 重建（别原地改 grid.dist）；
    - 墙段的格子用 `(ix >= cx-1.25) & (ix <= cx-1.15) & (iy >= cy-1.6) & (iy <= cy+1.6)`
      这类布尔掩码，注意 ix/iy 要取格子中心 `(np.arange(n)+0.5)*res`；
    - 起点 `(cx+1.2, cy)`、朝向 π（朝 −x 开），目标 `(cx-2.0, cy)` 在墙后；
    - `path` 只要两个点：起点与墙前一点 `(cx-1.1, cy)` —— 故意让路径撞墙，
      这样 DWA 会一路开到墙前才发现过不去。

    返回
    ----
    `(grid, state0, path, goal)`，state0 是 `[x, y, yaw, 0, 0]`。
    """
    raise NotImplementedError("请先实现 build_scene()")


def run_dead_end(stuck_time: float, *, budget: float = BUDGET) -> dict[str, object]:
    """在死胡同里跑一次，返回统计。

    提示
    ----
    - 控制器 `DwaController(stuck_time=stuck_time)`；
    - 每拍 `ctrl.step(state, path, grid, goal)`，把 `res.v` 记进列表；
    - 执行 `limit_twist` + 内层 `rk4_step`；
    - `moved` 累加相邻两拍位置差的欧氏距离（不是直线距离）；
    - `min_clr` 用 `grid.clearance(x, y)` 逐拍记，最后取 min；
    - `traj` 记 `state[:3].copy()`，主程序要用它算两次运行的逐点偏差。

    返回
    ----
    dict：n_recover、n_blocked、end、left、moved、mean_v、min_clr、wall_gap、
    recover_s（恢复一共占了多少秒 = n_recover × 0.8）、traj。
    """
    raise NotImplementedError("请先实现 run_dead_end()")


def main() -> int:
    try:
        runs = [run_dead_end(st) for st in STUCK_TIMES]
    except NotImplementedError as exc:  # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        print(" 提示：先造图（掩码置 False 再 from_free），再照抄 verify 的闭环循环；")
        print("       moved 要累加每拍位移，traj 要留下来给最后算偏差。")
        return 1

    print(" 1) 三档 stuck_time（无解死胡同，20 s）")
    print(f"    {'stuck_time':>11}{'恢复':>5}{'阻塞':>5}{'到达':>6}{'终点':>18}"
          f"{'还差':>7}{'走过':>7}{'mean_v':>8}{'最小净空':>9}{'离墙':>7}")
    for st, row in zip(STUCK_TIMES, runs):
        end = row["end"]
        assert isinstance(end, np.ndarray)
        name = "inf" if math.isinf(st) else f"{st:.1f}"
        print(
            f"    {name:>11}{int(row['n_recover']):>5}{int(row['n_blocked']):>5}"
            f"{('是' if row['ok'] else '否'):>6}  ({end[0]:6.2f},{end[1]:6.2f})"
            f"{float(row['left']):>7.2f}{float(row['moved']):>7.2f}"
            f"{float(row['mean_v']):>8.3f}{float(row['min_clr']):>9.3f}"
            f"{float(row['wall_gap']):>7.2f}"
        )

    t_default, t_fast, t_off = runs
    a = t_default["end"]
    b = t_off["end"]
    assert isinstance(a, np.ndarray) and isinstance(b, np.ndarray)
    dev = float(np.max(np.abs(a[:2] - b[:2])))
    moved_dev = abs(float(t_default["moved"]) - float(t_off["moved"]))

    print()
    print(" 2) 恢复改了什么")
    print(f"    默认 2.0 s 与关掉恢复：终点偏差 {dev:.2e} m、路程偏差 {moved_dev:.2e} m")
    print(f"    默认 2.0 s：恢复 {int(t_default['n_recover'])} 次，占用 "
          f"{float(t_default['recover_s']):.1f} s，终点 "
          f"({float(a[0]):.2f}, {float(a[1]):.2f})")
    print(f"    关掉恢复  ：恢复 {int(t_off['n_recover'])} 次，占用 0.0 s，终点 "
          f"({float(b[0]):.2f}, {float(b[1]):.2f})")
    print(f"    灵敏 0.3 s：恢复 {int(t_fast['n_recover'])} 次，占用 "
          f"{float(t_fast['recover_s']):.1f} s，只走了 {float(t_fast['moved']):.2f} m、"
          f"停在 x={float(t_fast['end'][0]):.2f}")
    print("    恢复只发 (0, ±0.96) 的转向指令 —— 它不改终点，只花时间；")
    print("    触发得太早，车从静止起步 0.3 s 内最多走 0.5·a·t² = 0.068 m < 0.10 m，")
    print("    第一轮就判卡死，之后永远在「转 0.8 s + 挪 0.03 m」的循环里。")

    ok = (
        int(t_default["n_recover"]) > 0
        and int(t_off["n_recover"]) == 0
        and int(t_fast["n_recover"]) > int(t_default["n_recover"])
        and float(t_fast["moved"]) < 0.5
        and float(t_default["left"]) > 1.0
        and float(t_off["left"]) > 1.0
        and dev <= 1e-9
        and moved_dev <= 1e-9
    )
    print()
    print(" SELF CHECK（答案写在这里，别只写「是」）")
    print(f"  1. 为什么 2.0 s 与 inf 的终点偏差是 {dev:.1e}？恢复在车贴到墙边、"
          f"v<0.05 时才触发，转完一圈又攒不够位移，但位置没被推动")
    print(f"  2. 0.3 s 时只走 {float(t_fast['moved']):.2f} m，算术上为什么必然？"
          f"从静止起步 0.3 s 最多走 ½·a·t² = {0.5 * 1.5 * 0.3 ** 2:.3f} m < 0.10 m 门槛")
    print(f"  3. 那恢复有什么用？把「同一个朝向死磕」变成「换个朝向再试」，"
          f"出死胡同要靠阶段 7 的重规划")
    print()
    print(f" [{'PASS' if ok else 'FAIL'}] 判据：默认恢复 >0 次、inf =0 次、"
          f"0.3 s 次数更多且路程 <0.5 m、默认与 inf 终点/路程偏差 ≤1e-9、两次都没到达")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
