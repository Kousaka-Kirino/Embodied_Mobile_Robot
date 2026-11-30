"""==============================================================================
阶段 8 · 作业 6：3 × 2 的小扫描，把「人多」与「人快」分开
==============================================================================

目标
----
写一个 ``sweep()``：行人数取 3 档、行人速度取 2 档，共 6 格，每格跑 2 张图，
返回**成功率矩阵**与**最近行人距离矩阵**；再写 ``render()`` 把它打成表。
最后与项目自带的 ``density_sweep()`` **对一格**，数字必须逐位相同。

原理
----
一个格子的账是这样算的：

    reps   = collect(SocialDwaPolicy, seeds, n_peds=n, ped_speed=s, ped_policy="social")
    report = FailureReport(reps)
    success[i, j]     = report.rate("reached")
    mean_min_ped[i, j] = mean([tr.min_ped_dist for tr in reps])

``min_ped_dist`` 是「整集里离人最近的那一次」，所以它衡量的是**险**，不是**撞**：
成功率 100% 也可能只差 0.57 m。两个矩阵要一起看，只有一个就容易被骗：

    「6 人 + 高速」成功率 100%、最近 2.16 m  → 行人还没走过来车就过去了
    「6 人 + 低速」成功率 100%、最近 0.57 m  → 一路贴着人挤过去

为什么 n_peds=0 那一行必须也是 100%：它是**对照组**。空载都跑不到，说明这张图
本身有问题（或者策略坏了），不是行人的锅。行列顺序自己定，但报告里要写清楚。

运行
----
    python stage8_dynamic/homework/hw6_sweep_grid.py

产出
----
终端：
    1) 3 × 2 的成功率 / 最近距离矩阵（与 README 那张热力图同口径）
    2) 与 ``density_sweep()`` 的单格交叉验证
    3) 一条 [PASS] 判据行与三问 SELF CHECK
（跑完约 12 秒：6 格 × 2 张图 + 1 格交叉验证。）
"""
from __future__ import annotations

import pathlib
import sys
from typing import Sequence

ROOT = pathlib.Path(__file__).resolve().parents[2]      # homework 是两级
sys.path.insert(0, str(ROOT))

import numpy as np

from stage8_dynamic.failure import FailureReport, collect
from stage8_dynamic.policies import SocialDwaPolicy
from stage8_dynamic.stress import density_sweep

# ==== 1. 常量 ====
#: 行人数三档：0 是对照组，2 是稀疏，6 是 PED_MAX（最挤）。
N_PEDS: tuple[int, ...] = (0, 2, 6)
#: 行人速度两档（米/秒）：慢与快。
SPEEDS: tuple[tuple[float, float], ...] = ((0.3, 0.6), (1.0, 1.4))
#: 每格几个种子。2 张图是为了让整道题在 15 秒内跑完；要统计就加到 10 张。
SEEDS: tuple[int, ...] = (2303, 2304)
#: 判据：最挤那一格的平均最近距离必须低于这个数（说明真的贴过人）。
TIGHT_MAX = 0.60


# ==== 2. 待实现 ====
def sweep(
    make_policy,
    *,
    n_peds: Sequence[int] = N_PEDS,
    speeds: Sequence[tuple[float, float]] = SPEEDS,
    seeds: Sequence[int] = SEEDS,
) -> tuple[np.ndarray, np.ndarray]:
    """跑完所有格子，返回 ``(success, mean_min_ped)``，形状都是 ``(len(n_peds), len(speeds))``。

    要求
    ----
    - 每格调一次 ``collect(make_policy, seeds, n_peds=n, ped_speed=s, ped_policy="social")``；
    - ``collect`` **直接返回一个 ``FailureReport``**（不是轨迹列表，别再包一层）：
      成功率取 ``report.rate("reached")``，轨迹在 ``report.traces`` 里；
    - 最近距离取「每集 ``trace.min_ped_dist`` 的均值」（不是最小值：最小值是极端事件）；
    - 两个矩阵的形状都必须是 ``(len(n_peds), len(speeds))``；
    - 不许改场景参数：``ped_policy`` 固定 ``"social"``（这道题问的是「会躲的人」）。

    提示：``collect`` 的第一个参数是**类**（不是实例）：它内部每张图都会
    ``make_policy(env)`` 造一个新的。``np.zeros((len(n), len(s)))`` 先把矩阵占好。
    """
    raise NotImplementedError("请先实现 sweep()")


def render(success: np.ndarray, mean_min_ped: np.ndarray) -> list[str]:
    """把两个矩阵打成表：每行一个人数，每格「成功率 / 最近距离」。

    要求
    ----
    - 返回的 list 每项是一行字符串（不含换行符）；
    - 表头列出两档速度区间，行首是行人数；
    - 格子里同时有百分比与米数，例如 ``100% / 0.57 m``；
    - n_peds=0 的行没有最近距离（``min_ped_dist`` 是 ``inf``），
      这一格只打``无行人 / 100%``，不要打 ``inf m``。

    提示：``f"{rate:>5.0%}"``；``inf`` 用 ``np.isinf(x)`` 判，不要用 ``x == inf``
    （``inf == inf`` 看起来成立，但 ``nan != nan`` 会咬你）。
    """
    raise NotImplementedError("请先实现 render()")


def check_tightest(success: np.ndarray, mean_min_ped: np.ndarray) -> tuple[bool, float]:
    """判据之一：最挤那一格真的贴过人（平均最近距离 < TIGHT_MAX）。

    要求
    ----
    - 只在「行人数 > 0」的格里找最小值（跳过对照组）；
    - 返回 ``(是否满足, 那个最小值)``。

    提示：把对照组那几行设成 ``np.inf`` 再找 ``min()``，比写循环干净。
    """
    raise NotImplementedError("请先实现 check_tightest()")


# ==== 3. 主流程 ====
def main() -> int:
    print("=" * 78)
    print(" 作业 6：3 × 2 的小扫描，把「人多」与「人快」分开")
    print("=" * 78)
    print()

    try:
        print(f" 策略 SocialDWA；行人 3 档 {list(N_PEDS)} 人 × 速度 2 档 "
              f"{[f'{a:.1f}-{b:.1f}' for a, b in SPEEDS]}；每格 {len(SEEDS)} 张图"
              f"（种子 {SEEDS[0]}–{SEEDS[-1]}）")
        print()

        success, mean_min_ped = sweep(SocialDwaPolicy)
        shape_ok = success.shape == (len(N_PEDS), len(SPEEDS))

        header = "   " + f"{'人数':>6}" + "".join(f"{f'{a:.1f}–{b:.1f}':>22}"
                                                  for a, b in SPEEDS)
        print(header)
        print("   " + "-" * 74)
        for line in render(success, mean_min_ped):
            print("   " + line)

        tight_ok, tight_val = check_tightest(success, mean_min_ped)
        empty_ok = bool(np.allclose(success[0], 1.0))

        # ---- 3.1 与项目自带的 density_sweep 对一格 ----
        ref = density_sweep(SocialDwaPolicy, seeds=list(SEEDS),
                            n_peds=[N_PEDS[-1]], speeds=[SPEEDS[0]])
        ref_succ = float(ref.success[0, 0])
        ref_ped = float(ref.mean_min_ped[0, 0])
        cross_ok = (abs(ref_succ - float(success[-1, 0])) < 1e-12
                    and abs(ref_ped - float(mean_min_ped[-1, 0])) < 1e-12)

        print()
        print(f"   交叉验证（{N_PEDS[-1]} 人、{SPEEDS[0][0]:.1f}–{SPEEDS[0][1]:.1f} m/s）："
              f"自算 {float(success[-1, 0]):.0%} / {float(mean_min_ped[-1, 0]):.2f} m，"
              f"density_sweep {ref_succ:.0%} / {ref_ped:.2f} m，逐位相同 {cross_ok}")
        print(f"   最挤一格平均最近 {tight_val:.2f} m（判据 < {TIGHT_MAX:.2f} m）：{tight_ok}")

        print()
        ok = shape_ok and empty_ok and tight_ok and cross_ok

        print(" SELF CHECK（答案写在这里，别只写「是」）")
        print(f"  1. 为什么 6 人那一行成功率还是 100%，但最挤一格只剩 {tight_val:.2f} m？"
              f"因为「没撞」和「不险」是两个量：成功率只记事故，最近距离记的是余量；"
              f"行人会侧向让开（social），所以贴着也不撞。")
        print(f"  2. 为什么速度那一档要放 1.0–1.4 m/s（比机器人 0.6 m/s 还快）？"
              f"因为那是「行人横穿」最坏的情况：车等不到人走完，只能自己判断空隙。"
              f"实测同为 {N_PEDS[-1]} 人，慢速平均最近 {float(mean_min_ped[-1, 0]):.2f} m，"
              f"快速只剩 {float(mean_min_ped[-1, 1]):.2f} m —— 人越快，错身的窗口越窄。")
        print(f"  3. 为什么 n_peds=0 那一行必须 100%？它是对照组：空载都到不了，"
              f"说明问题在地图或策略，不在行人；没有这一行，任何失败都可能是"
              f"「这张图本来就难」，你就没法归因了。")
        print()
        print(f" [{'PASS' if ok else 'FAIL'}] 判据：矩阵形状 {success.shape} = "
              f"({len(N_PEDS)}, {len(SPEEDS)})；空载行全 100% {empty_ok}；"
              f"最挤一格 {tight_val:.2f} m < {TIGHT_MAX:.2f} m；"
              f"与 density_sweep 单格逐位相同 {cross_ok}")
        return 0 if ok else 1

    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        print(" 提示：sweep 是两层 for + 一次 collect；render 是两层 for 拼字符串；"
              "check_tightest 先把对照组置 inf 再取 min。三块都能在 20 行内写完。")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
