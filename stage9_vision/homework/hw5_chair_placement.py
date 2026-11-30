"""==============================================================================
阶段 9 · 作业 5：把椅子摆到车的必经之路上——等弧长采样与净空检查
==============================================================================

目标
----
不看 ``place_chairs`` 的实现，自己写一个「沿路径等弧长撒点 + 三道合法性检查」
的摆椅子函数，然后用一个**独立的检查器**把官方摆出来的 30 把椅子逐把验一遍。

原理
----
沿折线等弧长采样，不能按「第几个点」采样——A* 的路径点间距不均匀，
按索引取点会让椅子在拐弯处挤成一堆。正确做法是先算累积弧长：

    s[0] = 0,  s[i] = s[i-1] + |p[i] - p[i-1]|
    s_i ~ U(1.2, total - 1.2)          # 两端各留 1.2 m，别压着起终点
    p(s_i) = 线性插值                  # 落在哪一段就插值哪一段

三道检查（缺一把都不行）：

    1. 离起点、终点都 ≥ 1.2 m        # 否则一出生就撞椅子
    2. grid.clearance(x, y) ≥ 0.85    # 走廊得够宽，车才绕得过去
    3. 两把椅子之间 ≥ 0.8 m           # 别叠在一起

第 2 条是全阶段的命门：椅子半径 0.2 m、车半径 0.22 m，车心必须离椅子
≥ 0.42 m 才不撞。净空 0.85 m 的意思是「椅子到最近墙 0.85 m」，绕行时
车心走在中间，两侧各剩 0.43 m 余量 —— 刚好够 DWA 的采样轨迹挤过去。

运行
----
    python stage9_vision/homework/hw5_chair_placement.py

产出
----
终端：
    1) 10 张图 × 3 把 = 30 行表（离路径 / 净空 / 离端点 / 判定）
    2) 自己摆的 10 × 3 把：最少净空、最少端距、违规数
    3) 两个故意违规的例子（贴起点、埋进墙）被检查器拒绝
    4) 一条 [PASS] 判据行与三问 SELF CHECK
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np

from stage9_vision.chairs import CHAIR_RADIUS, Chair, place_chairs
from stage9_vision.scenario import build_scenario

# ==== 1. 常量 ====
#: 验收用的 10 张测试图（阶段 9 的 test 分区）。
SEEDS = list(range(2000, 2010))
#: 每张图摆几把。
N_CHAIRS = 3
#: 净空门槛：椅子到最近障碍 ≥ 0.85 m。
CLEAR_FOR_PASS = 0.85
#: 离起点/终点至少 1.2 m。
END_CLEAR = 1.2
#: 两把椅子之间至少 0.8 m。
MIN_GAP = 0.8
#: 判据：椅子到路径中线的最大距离（等弧长采样就该压在线上）。
MAX_PATH_DEV = 0.05
#: 判据：合法椅子总数。
N_EXPECT = len(SEEDS) * N_CHAIRS


# ==== 2. 待实现 ====
def arclen(path: np.ndarray) -> np.ndarray:
    """折线的累积弧长，``(N,)``，首元素为 0。

    要求
    ----
    - 用 ``np.hypot`` 算每段长度，不要写 for 循环逐点累加；
    - 返回长度必须等于路径点数，``s[-1]`` 就是总长。
    """
    raise NotImplementedError("请先实现 arclen()")


def point_at(path: np.ndarray, s_query: float) -> tuple[float, float, tuple[float, float]]:
    """路径上弧长 ``s_query`` 处的 ``(x, y, 单位切向)``。

    要求
    ----
    - 用 ``np.searchsorted(s, s_query)`` 找落在第几段，再在段内线性插值；
    - 边界要夹住（``s_query`` 可能正好等于 0 或 total）；
    - 切向是**这一段**的方向，不是整条路径的平均方向。
    """
    raise NotImplementedError("请先实现 point_at()")


def dist_to_path(path: np.ndarray, xy: tuple[float, float]) -> float:
    """点到折线的最短距离（逐段投影，不是逐点取最小）。"""
    raise NotImplementedError("请先实现 dist_to_path()")


def check_chair(
    grid,
    path: np.ndarray,
    chair: Chair,
    *,
    start_xy: tuple[float, float] | None = None,
    goal_xy: tuple[float, float] | None = None,
    min_clear: float = CLEAR_FOR_PASS,
    end_clear: float = END_CLEAR,
    max_path_dev: float = MAX_PATH_DEV,
) -> tuple[bool, str, float, float, float]:
    """独立检查一把椅子是否合法。

    返回 ``(ok, 原因, 净空, 离路径, 离最近端点)``；``ok`` 为假时原因非空。

    要求
    ----
    - 三道检查都要做，先做便宜的（端点距离），再做贵的（``grid.clearance``）；
    - 返回的数字不管合不合法都要算出来，报告里要用；
    - 原因字符串要能直接打印（带数字与阈值）。
    """
    raise NotImplementedError("请先实现 check_chair()")


def place_by_hand(
    grid,
    path: np.ndarray,
    rng: np.random.Generator,
    n: int = N_CHAIRS,
    *,
    start_xy: tuple[float, float] | None = None,
    goal_xy: tuple[float, float] | None = None,
    min_clear: float = CLEAR_FOR_PASS,
    end_clear: float = END_CLEAR,
    min_gap: float = MIN_GAP,
    tries: int = 400,
) -> list[Chair]:
    """自己的摆椅子：等弧长采样 + 拒绝采样。

    要求
    ----
    - 采样区间 ``[end_clear, total - end_clear]``，``total < 2*end_clear`` 直接返回空；
    - 每次采样后用 :func:`check_chair` 的前两条判断（净空、端点），
      再加一条「离已有椅子 ≥ ``min_gap``」；
    - 最多试 ``tries`` 次，凑不满 ``n`` 把就返回手上的，别死循环。
    """
    raise NotImplementedError("请先实现 place_by_hand()")


# ==== 3. 主流程 ====
def main() -> int:
    print("=" * 78)
    print(" 作业 5：把椅子摆到车的必经之路上——等弧长采样与净空检查")
    print("=" * 78)
    print()
    print(f" 净空门槛 {CLEAR_FOR_PASS} m；端点留白 {END_CLEAR} m；椅子间距 {MIN_GAP} m；"
          f"椅子半径 {CHAIR_RADIUS} m")
    print()

    try:
        # ---- 3.1 官方摆的 30 把，逐把过检查器 ----
        print(f" 官方 place_chairs 摆的 {N_EXPECT} 把椅子")
        print(f"   {'seed':<6}{'路径长':>7}{'#':>3}{'椅子 (x, y)':>18}"
              f"{'离路径':>8}{'净空':>7}{'离端点':>8}   判定")
        print("   " + "-" * 72)

        n_ok = 0
        devs: list[float] = []
        clears: list[float] = []
        ends: list[float] = []
        total_len = 0.0
        for seed in SEEDS:
            sc = build_scenario(seed)
            total_len += sc.path_len
            for k, chair in enumerate(sc.chairs, start=1):
                ok, why, clear, dev, dend = check_chair(
                    sc.grid, sc.path, chair,
                    start_xy=(float(sc.start[0]), float(sc.start[1])),
                    goal_xy=(float(sc.goal[0]), float(sc.goal[1])),
                )
                n_ok += int(ok)
                devs.append(dev)
                clears.append(clear)
                ends.append(dend)
                mark = "OK" if ok else f"违规：{why}"
                print(f"   {seed:<6}{sc.path_len:>7.2f}{k:>3}"
                      f"{f'({chair.x:.2f},{chair.y:.2f})':>18}"
                      f"{dev:>8.3f}{clear:>7.3f}{dend:>8.3f}   {mark}")
        print()
        print(f" 合计 {n_ok}/{N_EXPECT} 合法；平均路径长 {total_len / len(SEEDS):.2f} m")
        print(f" 离路径最大 {max(devs):.4f} m；净空最小 {min(clears):.3f} m；"
              f"离端点最小 {min(ends):.3f} m")
        print()

        # ---- 3.2 自己摆一遍 ----
        print(" 自己摆（等弧长采样 + 拒绝采样，种子 = 图的种子）")
        print(f"   {'seed':<6}{'摆出':>5}{'最少净空':>10}{'最少端距':>10}   判定")
        print("   " + "-" * 44)
        mine: list[Chair] = []
        mine_bad = 0
        for seed in SEEDS:
            sc = build_scenario(seed)
            rng = np.random.default_rng(seed)
            chairs = place_by_hand(
                sc.grid, sc.path, rng, N_CHAIRS,
                start_xy=(float(sc.start[0]), float(sc.start[1])),
                goal_xy=(float(sc.goal[0]), float(sc.goal[1])),
            )
            mine.extend(chairs)
            rows = [check_chair(
                sc.grid, sc.path, c,
                start_xy=(float(sc.start[0]), float(sc.start[1])),
                goal_xy=(float(sc.goal[0]), float(sc.goal[1])),
            ) for c in chairs]
            bad = sum(0 if r[0] else 1 for r in rows)
            mine_bad += bad
            cmin = min((r[2] for r in rows), default=float("nan"))
            emin = min((r[4] for r in rows), default=float("nan"))
            print(f"   {seed:<6}{len(chairs):>5}{cmin:>10.3f}{emin:>10.3f}"
                  f"   {'OK' if bad == 0 else f'{bad} 把违规'}")
        print(f"   合计摆出 {len(mine)} 把，违规 {mine_bad} 把")
        print()

        # ---- 3.3 两个故意违规的例子 ----
        sc = build_scenario(SEEDS[0])
        start_xy = (float(sc.start[0]), float(sc.start[1]))
        goal_xy = (float(sc.goal[0]), float(sc.goal[1]))
        bad_cases = [
            ("贴着起点", Chair(*start_xy)),
            ("埋在墙里", Chair(0.125, 0.125)),
        ]
        print(" 故意违规的例子（检查器必须拒绝）")
        n_rej = 0
        for name, chair in bad_cases:
            ok, why, clear, dev, dend = check_chair(
                sc.grid, sc.path, chair, start_xy=start_xy, goal_xy=goal_xy)
            n_rej += int(not ok)
            print(f"   {name:<8}({chair.x:.2f},{chair.y:.2f})  "
                  f"净空 {clear:.3f}  离端点 {dend:.3f}  →  "
                  f"{'漏放了' if ok else '拒绝：' + why}")
        print()

        ok_all = (n_ok == N_EXPECT
                  and max(devs) <= MAX_PATH_DEV
                  and min(clears) >= CLEAR_FOR_PASS - 1e-9
                  and min(ends) >= END_CLEAR - 1e-9
                  and len(mine) == N_EXPECT and mine_bad == 0
                  and n_rej == len(bad_cases))
        print(" SELF CHECK（答案写在这里，别只写「是」）")
        print(f"  1. 哪把椅子的净空最贴门槛？{min(clears):.3f} m，出现在 seed "
              f"{SEEDS[clears.index(min(clears)) // N_CHAIRS]}。"
              f"门槛再抬 0.05 m，那把椅子就会被 place_chairs 丢掉，该图只剩 2 把 —— "
              f"所以「30 把」这个数字是门槛的函数，不是常数。")
        print(f"  2. 30 把椅子离路径全是 {max(devs):.4f} m，说明 build_scenario 用的 "
              f"lateral=(0.0, 0.0)：椅子就压在路径中线上，盲走必撞（车心离椅子 0 < 0.42）。"
              f"place_chairs 的 docstring 讲的是 lateral 0.25–0.40 m，那是「不撞但要绕」的"
              f"设计，实际发货的场景没用它 —— 这一点验收没测，但读代码要能看出来。")
        print(f"  3. 净空检查为什么必须放在采样之后？因为它是拒绝采样：先撒点再看合不合法，"
              f"不合法就重撒。反过来「先找净空大的地方再撒点」等于把椅子往墙角赶，"
              f"正好违背「挡在必经之路上」的目的。")
        print()
        print(f" [{'PASS' if ok_all else 'FAIL'}] 判据：{N_EXPECT} 把全合法（{n_ok}）；"
              f"离路径 ≤ {MAX_PATH_DEV} m（{max(devs):.4f}）；净空 ≥ {CLEAR_FOR_PASS} m"
              f"（{min(clears):.3f}）；离端点 ≥ {END_CLEAR} m（{min(ends):.3f}）；"
              f"自摆 {N_EXPECT} 把 0 违规（{len(mine)}/{mine_bad}）；"
              f"违规样例全部拒绝（{n_rej}/{len(bad_cases)}）")
        return 0 if ok_all else 1

    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        print(" 提示：先把 arclen 和 point_at 跑通（打印 s[-1] 与路径长比一比），"
              "再写检查器，最后才是place_by_hand 的拒绝采样循环。")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
