"""==============================================================================
阶段 9 · 作业 6：同一张图跑三遍——把「视觉到底帮了什么」拆成可对照的数字
==============================================================================

目标
----
同一个场景、同一套 DWA，只换「障碍信息从哪来」，跑出四行结果：

    blind       只有激光/静态栅格            → 撞椅子
    vision      激光 + 自训练分割（5 Hz）    → 绕过
    oracle      激光 + 真值语义（上限）      → 绕过（不可部署）
    no_overlay  视觉，但**忘了把椅子画进相机** → 退化回盲走

前三行告诉你「视觉值多少钱」，第四行告诉你「这个钱是怎么挣到的」。

原理
----
``VisionPolicy.scan`` 的核心只有四步：

    sem = render_semantic(grid, pose)      # 相机看到的世界（栅格里没有椅子）
    sem = overlay_chairs(sem, pose, chairs) # ← 椅子只能在这一步出现
    pred = predict(model, paint(sem, ...))  # 加噪声、曝光漂移，再分割
    cells = sem_to_cells(pred, pose)        # 像素 → 世界 → 栅格

**第三行和第四行之间只差一行代码**。删掉 ``overlay_chairs``，相机里就只剩
墙和柜子 —— 那些东西本来就在静态栅格里，所以视觉提供的新信息是 0，
``sem_to_cells`` 返回的格子全都落在已有障碍上，DWA 的决策和盲走一模一样。

这不是「视觉差一点」，是「信息通道根本没接上」。作业 6 的四行表就是用来
把这两种失败区分开的：差一点 = 成功但更慢；没接上 = 和盲走逐秒重合。

运行
----
    python stage9_vision/homework/hw6_trap_ablation.py

产出
----
终端：
    1) seed 2000 的四行表（结果 / 用时 / 拍数 / 里程 / 最近椅 / 检测格 / 重规划）
    2) 首拍对照：叠椅子 90 格，不叠 30 格
    3) 2000–2005 六张图的 blind vs no_overlay 逐图对照
    4) 一条 [PASS] 判据行与三问 SELF CHECK
"""
from __future__ import annotations

import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np

from stage0_env.config import GRID_RES
from stage2_perception.camera import render_semantic
from stage9_vision.chairs import overlay_chairs
from stage9_vision.dataset import paint, style_for
from stage9_vision.fusion import sem_to_cells
from stage9_vision.model import load_weights, predict
from stage9_vision.scenario import (
    BlindPolicy,
    OraclePolicy,
    VisionPolicy,
    build_scenario,
    run_episode,
)

# ==== 1. 常量 ====
#: 主角图：盲走在这里 2.5 s 撞第一把椅子。
MAIN_SEED = 2000
#: 消融扫描用哪几张。
SWEEP_SEEDS = list(range(2000, 2006))
#: 判据：盲走必须在 5 s 内撞上（第一把椅子就在 8.6 m 处的必经之路上）。
BLIND_T_MAX = 5.0
#: 判据：视觉与上限的用时差不超过 10%。
GAP_TOL = 0.10
#: 判据：叠椅子后首拍的检测格数至少是不叠的 2 倍。
CELLS_RATIO = 2.0
#: 判据：消融扫描里至少几张图和盲走「逐秒重合」（差 ≤ 0.35 s）。
SAME_T_TOL = 0.35


# ==== 2. 待实现 ====
def first_cells(
    sc,
    model,
    *,
    overlay: bool = True,
    seed: int = 0,
) -> tuple[int, np.ndarray]:
    """在起点拍第一帧，返回 ``(格数, 质心 xy)``。

    要求
    ----
    - 和 ``VisionPolicy.scan`` 完全同一条流水线：``render_semantic`` →
      （可选 ``overlay_chairs``）→ ``paint`` → ``predict`` → ``sem_to_cells``；
    - 每帧都要新建随机数发生器 ``np.random.default_rng(seed)``，
      否则叠与不叠两次的噪声/曝光不一样，对照就不干净；
    - 没有格子时质心返回 ``(nan, nan)``，别让 ``mean()`` 抛警告。
    """
    raise NotImplementedError("请先实现 first_cells()")


def run_row(sc, policy) -> dict:
    """跑一回合，把结果整理成一行报告要用的字典。

    要求
    ----
    - 用 ``run_episode``，``max_t=60.0``；
    - 返回的字典至少有：``name``/``outcome``/``t``/``steps``/``travelled``/
      ``gap``/``detected``/``replan``/``wall``（墙钟秒数，用 ``time.perf_counter``）；
    - ``success`` 也算进去（``outcome == "reached"``）。
    """
    raise NotImplementedError("请先实现 run_row()")


def sweep_ablation(seeds, model) -> list[dict]:
    """逐图对照「盲走」与「忘了叠椅子」，每张图一行。

    要求
    ----
    - 每张图 ``build_scenario(seed)`` 一次，然后分别跑 ``BlindPolicy()`` 与
      ``NoOverlayVision(model, seed=seed)``；
    - 视觉策略的随机数种子用图的种子，保证可复跑；
    - 返回 ``[{"seed", "blind_t", "blind_outcome", "noov_t", "noov_outcome"}, ...]``。
    """
    raise NotImplementedError("请先实现 sweep_ablation()")


class NoOverlayVision(VisionPolicy):
    """故意忘掉 ``overlay_chairs`` 的视觉策略——复原第 2 个真 bug。

    除了不叠椅子，它和 :class:`VisionPolicy` 一模一样：同一个模型、同样的
    ``detect_every``、同样的 belief grid 与重规划逻辑。
    """

    name = "no_overlay"

    def scan(self, sc, state):
        pose = (float(state[0]), float(state[1]), float(state[2]))
        sem = render_semantic(sc.grid, pose, goal=sc.goal, goal_zone=True)
        # 这里本该有一行 sem = overlay_chairs(sem, pose, sc.chairs)
        rgb = paint(sem, style_for(self.rng), self.rng)
        pred = predict(self.model, rgb[None])[0]
        return sem_to_cells(pred, pose)


# ==== 3. 主流程 ====
def path_dev(path: np.ndarray, xy: tuple[float, float]) -> float:
    """点到折线的最短距离（逐段投影）。不用你写。"""
    pts = np.asarray(path, dtype=np.float64)
    a = pts[:-1]
    ab = pts[1:] - a
    ap = np.asarray(xy, dtype=np.float64) - a
    t = np.clip((ap * ab).sum(axis=1) / np.maximum((ab * ab).sum(axis=1), 1e-12), 0.0, 1.0)
    diff = a + t[:, None] * ab - np.asarray(xy, dtype=np.float64)
    return float(np.min(np.hypot(diff[:, 0], diff[:, 1])))


def main() -> int:
    print("=" * 78)
    print(" 作业 6：同一张图跑三遍——视觉到底帮了什么，是怎么帮上的")
    print("=" * 78)
    print()

    try:
        t_load = time.perf_counter()
        model = load_weights()
        t_load = time.perf_counter() - t_load
        print(f" 权重加载 {t_load * 1e3:.1f} ms")
        print()

        # ---- 3.1 seed 2000 的四行表 ----
        sc = build_scenario(MAIN_SEED)
        print(f" seed {MAIN_SEED}：起点 ({sc.start[0]:.2f},{sc.start[1]:.2f})，"
              f"终点 ({sc.goal[0]:.2f},{sc.goal[1]:.2f})，路径长 {sc.path_len:.2f} m，"
              f"{len(sc.chairs)} 把椅子")
        for c in sc.chairs:
            print(f"   椅子 ({c.x:.2f},{c.y:.2f}) 离路径 "
                  f"{path_dev(sc.path, (c.x, c.y)):.2f} m")
        print()

        policies = [
            BlindPolicy(),
            VisionPolicy(model, seed=MAIN_SEED),
            OraclePolicy(),
            NoOverlayVision(model, seed=MAIN_SEED),
        ]
        rows = [run_row(sc, p) for p in policies]
        print(f"   {'策略':<11}{'结果':<10}{'用时 s':>8}{'拍数':>6}{'里程 m':>8}"
              f"{'最近椅':>8}{'检测格':>7}{'重规划':>7}")
        print("   " + "-" * 68)
        for r in rows:
            print(f"   {r['name']:<11}{r['outcome']:<10}{r['t']:>8.1f}{r['steps']:>6}"
                  f"{r['travelled']:>8.2f}{r['gap']:>8.2f}{r['detected']:>7}"
                  f"{r['replan']:>7}")
        print()

        blind, vision, oracle, noov = rows

        # ---- 3.2 首拍对照 ----
        n_with, c_with = first_cells(sc, model, overlay=True, seed=MAIN_SEED)
        n_without, c_without = first_cells(sc, model, overlay=False, seed=MAIN_SEED)
        chair_xy = np.array([[c.x, c.y] for c in sc.chairs])
        d_with = np.hypot(*(chair_xy - c_with).T) if np.all(np.isfinite(c_with)) else np.full(len(chair_xy), np.nan)
        d_without = np.hypot(*(chair_xy - c_without).T) if np.all(np.isfinite(c_without)) else np.full(len(chair_xy), np.nan)
        print(" 首拍（起点，同一帧噪声/曝光）")
        print(f"   叠椅子：{n_with:>3} 格，质心 ({c_with[0]:.2f},{c_with[1]:.2f})，"
              f"离三把椅最近 {np.nanmin(d_with):.2f} m")
        print(f"   不叠：  {n_without:>3} 格，质心 ({c_without[0]:.2f},{c_without[1]:.2f})，"
              f"离三把椅最近 {np.nanmin(d_without):.2f} m")
        print(f"   不叠时检测到的三坨离椅子 {d_without[0]:.2f}/{d_without[1]:.2f}/"
              f"{d_without[2]:.2f} m —— 全都不是椅子")
        print()

        # ---- 3.3 六张图的消融扫描 ----
        sweep = sweep_ablation(SWEEP_SEEDS, model)
        print(" 六张图：盲走 vs 忘了叠椅子")
        print(f"   {'seed':<6}{'盲走':<12}{'用时':>7}   {'不叠椅子':<12}{'用时':>7}"
              f"{'差值':>7}")
        print("   " + "-" * 56)
        same = 0
        blind_hits = 0
        noov_hits = 0
        noov_reached = 0
        for r in sweep:
            dt = r["noov_t"] - r["blind_t"]
            same += int(abs(dt) <= SAME_T_TOL)
            blind_hits += int(r["blind_outcome"] == "hit_chair")
            noov_hits += int(r["noov_outcome"] == "hit_chair")
            noov_reached += int(r["noov_outcome"] == "reached")
            print(f"   {r['seed']:<6}{r['blind_outcome']:<12}{r['blind_t']:>7.1f}   "
                  f"{r['noov_outcome']:<12}{r['noov_t']:>7.1f}{dt:>7.1f}")
        print(f"   盲走撞椅 {blind_hits}/{len(sweep)}；不叠椅子撞椅 {noov_hits}/{len(sweep)}、"
              f"到达 {noov_reached}/{len(sweep)}；用时逐秒重合 {same}/{len(sweep)}")
        print()

        gap = abs(vision["t"] - oracle["t"]) / oracle["t"]
        ok = (blind["outcome"] == "hit_chair" and blind["t"] <= BLIND_T_MAX
              and vision["outcome"] == "reached" and oracle["outcome"] == "reached"
              and gap <= GAP_TOL
              and n_with >= CELLS_RATIO * n_without
              and blind_hits == len(sweep)
              and noov_reached == 0 and noov_hits >= len(sweep) - 1
              and same >= len(sweep) - 2)
        print(" SELF CHECK（答案写在这里，别只写「是」）")
        print(f"  1. 不叠椅子为什么不是「稍差一点」，而是「和盲走逐秒重合」？"
              f"因为它检测到的 {n_without} 格全是墙和柜子（离三把椅最近 "
              f"{np.nanmin(d_without):.2f} m），这些格子本来就在静态栅格里 —— "
              f"视觉提供的新信息是 0。{same}/{len(sweep)} 张图的撞椅时刻与盲走"
              f"只差 ≤ {SAME_T_TOL} s，就是这个「信息量为零」的直接证据。")
        dt = vision["t"] - oracle["t"]
        per_ms = vision["wall"] / max(1, vision["steps"]) * 1e3
        print(f"  2. 视觉 {vision['t']:.1f} s vs 上限 {oracle['t']:.1f} s，只差 "
              f"{gap * 100:.1f}%（{dt:+.1f} s）：整回合墙钟 {vision['wall']:.2f} s / "
              f"{vision['steps']} 拍 = 每拍 {per_ms:.1f} ms，其中每 2 拍才推理一次"
              f"（一次 9–20 ms）—— 感知不是瓶颈。两者的里程差 "
              f"{vision['travelled'] - oracle['travelled']:+.2f} m，也几乎为零；"
              f"视觉的代价是「偶尔减速让行」，不是「重跑一遍规划」。")
        print(f"  3. 那 {n_without} 格是什么？地图里本来就有的家具（柜子/墙根）。"
              f"它们是 A* 早就绕开的静态障碍，进不进 belief grid 都不影响决策。"
              f"这提醒你：看「检测到多少格」没用，要看「这些格是不是新信息」。")
        print()
        print(f" [{'PASS' if ok else 'FAIL'}] 判据：盲走 hit_chair 且 ≤ {BLIND_T_MAX} s"
              f"（{blind['outcome']} {blind['t']:.1f}）；视觉与上限都 reached"
              f"（{vision['outcome']}/{oracle['outcome']}）；用时差 ≤ {GAP_TOL:.0%}"
              f"（{gap:.1%}）；首拍格数 ≥ {CELLS_RATIO:.0f}×（{n_with}/{n_without}）；"
              f"六张图 {len(sweep)}/{len(sweep)} 撞椅、不叠 0 到达（{noov_hits}/{noov_reached}）；"
              f"逐秒重合 {same}/{len(sweep)}")
        return 0 if ok else 1

    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        print(" 提示：先只写 first_cells（不跑回合，2 秒就能验证叠与不叠的格数），"
              "再写 run_row 包 run_episode，最后才是六张图的循环。")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
