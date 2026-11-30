"""==============================================================================
阶段 10 · 作业 4：SPL 的参考长度到底该取多长（★★☆）

目标
    在一批真实地图（make_map 生成）上，用两种膨胀半径各跑一次 A*：
        car  —— radius=0.22, margin=0.00   （车真能走的最短路线）
        ref  —— radius=0.22, margin=0.05   （benchmark 里当参考长度的那条）
    然后比较 ref/car：大于 1 的那些图，就是「SPL 算出 1.02」的来源。

原理
    SPL = (1/N)·Σ S_i · l_i / max(p_i, l_i)
        l_i 是参考长度，p_i 是实际走过的长度。
    benchmark._optimal_length 的规则：
        能直视（0.27 m 膨胀下连得通）→ l = 欧氏直线距离
        否则                          → l = A* 拉直后的折线长度
    问题出在第二行：A* 用的膨胀半径是 0.22 + 0.05 = 0.27 m，而车只要 0.22 m。
    于是存在这种图：车能贴墙走一条 8.9 m 的线，参考却必须绕 9.1 m 的弯。
        SPL = 9.1 / 8.9 = 1.02  ← 「比最优还短」，纯属口径错位
    Case.spl 因此裁到 1.0：
        min(1.0, optimal / max(travelled, 1e-6))

运行
    python stage10_eval/homework/hw4_spl_reference.py

产出
    终端 1) 10 张地图的两种长度与比值
         2) 裁之前 / 裁之后 的 SPL 对照
         3) 三行 SELF CHECK，最后一行 [PASS] 才算做完
=============================================================================="""

from __future__ import annotations

import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]  # homework 是两级
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stage0_env import config as C  # noqa: E402
from stage1_maps import make_map  # noqa: E402
from stage4_astar import inflation_mask, line_of_sight, path_length, plan, smooth_path  # noqa: E402

# ==== 1. 常量 ====

#: 要检查的地图种子（easy 难度；test 分区起点，只读不调参）
SEEDS: tuple[int, ...] = (2000, 2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008, 2009)

#: 地图难度
DIFFICULTY: str = "easy"

#: 参考长度那条路线多留的余量（stage4_astar.plan 的默认值，不是 config 常量）
REF_MARGIN: float = 0.05

#: 车真正需要的余量：贴着墙走也要留 0
CAR_MARGIN: float = 0.0


# ==== 2. 待实现 ====


def straight_length(spec: object) -> float:
    """起点到终点的欧氏距离。

    要求
    ----
    - 用 spec.start 与 spec.goal（都是 (x, y) 的 np.ndarray），np.linalg.norm 求差向量。
    - 返回 float，不是 np.float64 的 repr（两者打印出来不一样）。

    返回
    ----
    长度（米）
    """
    delta = np.asarray(spec.goal, dtype=float) - np.asarray(spec.start, dtype=float)
    return float(np.linalg.norm(delta))


def plan_length(spec: object, *, margin: float) -> float:
    """用给定 margin 跑 A*，返回拉直后的路径长度；规划失败返回 0.0。

    要求
    ----
    - 调 plan(spec.grid, spec.start, spec.goal, radius=C.ROBOT_RADIUS, margin=margin)。
    - 规划失败（res.success 为 False）时返回 0.0，别抛异常——有的图在 margin=0 时
      会因为起点离墙太近而失败，那是这条线的诚实结果。
    - 成功时调 smooth_path(res.path, spec.grid, radius=C.ROBOT_RADIUS, margin=margin)
      再 path_length()。拉直这一步不能省，否则折线长度会被 8 邻接的高估。

    返回
    ----
    长度（米）
    """
    res = plan(spec.grid, spec.start, spec.goal, radius=C.ROBOT_RADIUS, margin=margin)
    if not res.success:
        return 0.0
    smoothed = smooth_path(res.path, spec.grid, radius=C.ROBOT_RADIUS, margin=margin)
    return float(path_length(smoothed))


def spl(travelled: float, optimal: float) -> float:
    """SPL 定义：min(1.0, optimal / max(travelled, 1e-6))。

    要求
    ----
    - 与 benchmark.Case.spl 逐字一致（包括 max 里的 1e-6）。
    - 参数顺序是 (实际走的, 参考)，别写反——写反了 1.02 就变成 0.98。

    返回
    ----
    0–1 的浮点
    """
    return float(min(1.0, optimal / max(travelled, 1e-6)))


def can_see(spec: object, *, margin: float) -> bool:
    """在给定 margin 的膨胀掩码下，起点与终点能不能直视。"""
    mask = inflation_mask(spec.grid, radius=C.ROBOT_RADIUS, margin=margin)
    return bool(line_of_sight(mask, spec.start, spec.goal, spec.grid.res))


# ==== 3. 主流程 ====


def main() -> int:
    print("=" * C.LINE_WIDTH)
    print(" 阶段 10 · 作业 4：SPL 的参考长度 —— 直线 / 车能走 / A* 参考")
    print("=" * C.LINE_WIDTH)

    try:
        print()
        print(f" {'seed':>6}{'直视':>6}{'直线':>8}{'车走':>8}{'参考':>8}"
              f"{'比值/裁前SPL':>13}{'裁后':>7}")
        print(" " + "-" * (C.LINE_WIDTH - 2))

        rows: list[tuple[int, bool, float, float, float, float, float]] = []
        for seed in SEEDS:
            spec = make_map(seed, DIFFICULTY)
            d_straight = straight_length(spec)
            d_car = plan_length(spec, margin=CAR_MARGIN)
            d_ref = plan_length(spec, margin=REF_MARGIN)
            los = can_see(spec, margin=REF_MARGIN)
            raw = (d_ref / d_car) if d_car > 0 else float("nan")
            clipped = spl(d_car, d_ref) if d_car > 0 else float("nan")
            rows.append((seed, los, d_straight, d_car, d_ref, raw, clipped))
            print(
                f" {seed:>6}{'是' if los else '否':>6}{d_straight:>8.3f}"
                f"{d_car:>8.3f}{d_ref:>8.3f}{raw:>13.4f}{clipped:>7.3f}"
            )

        over = [r for r in rows if r[5] > 1.0]
        fails = [r[1] for r in rows if r[3] <= 0.0]
        valid = [r for r in rows if r[3] > 0.0]
        max_ratio = max(r[5] for r in valid)
        mean_ratio = float(np.mean([r[5] for r in valid]))

        print()
        print(" 汇总")
        print(" " + "-" * (C.LINE_WIDTH - 2))
        print(f" {len(valid)}/{len(rows)} 张图两种 margin 都规划成功"
              f"（margin=0 失败 {len(fails)} 张）")
        print(f" 参考/车走 > 1 的有 {len(over)} 张，最大 {max_ratio:.4f}、"
              f"平均 {mean_ratio:.4f}")
        for r in over:
            print(f"   seed {r[0]}：车走 {r[3]:.3f} m、参考 {r[4]:.3f} m、"
                  f"比值 {r[5]:.4f} → 裁前 SPL {r[5]:.4f}、裁后 {r[6]:.3f}")
        if not over:
            print("   （这批图里没有出现参考比车走更长的情况——"
                  "换 map 难度或增大 REF_MARGIN 再试）")

        # ---- SELF CHECK（答案写在这里，别只写「是」） ----
        print()
        print(" SELF CHECK（答案写在这里，别只写「是」）")
        print(" " + "-" * (C.LINE_WIDTH - 2))

        print(f" 1) 参考/车走 > 1 的图有 {len(over)} 张，最大比值 {max_ratio:.4f}。"
              f"这个比值如果直接当 SPL 用，会不会超过 1？")
        print(f" 2) 裁前最大 SPL {max(r[5] for r in valid):.4f}，"
              f"裁后是 {max(r[6] for r in valid):.3f}。裁剪抹掉了多少信息？")
        print(f" 3) 平视的那几张图（直视=是）里，参考长度为什么直接取直线，"
              f"而不是 A* 的折线？")

        ok1 = len(valid) >= 8
        ok2 = max(r[6] for r in valid) <= 1.0 + 1e-12
        ok3 = bool(over) or max_ratio >= 1.0
        ok = ok1 and ok2 and ok3
        print()
        print(
            f" [{'PASS' if ok else 'FAIL'}] 判据：≥8 张图规划成功（实际 {len(valid)}）；"
            f"裁后 SPL 全部 ≤ 1（最大 {max(r[6] for r in valid):.6f}）；"
            f"裁前确有 > 1 的值（{len(over)} 张）"
        )
        return 0 if ok else 1
    except NotImplementedError as exc:  # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        print(" 提示：先写 plan_length()（注意 smooth_path + path_length），再写 spl()。")
        print("       卡住时看 stage10_eval/homework/HW10_提示.md 第 4 题。")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
