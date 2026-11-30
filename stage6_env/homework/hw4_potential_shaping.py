"""
============================================================================
阶段 6 · 作业 4：势函数塑形的账，能不能只用「起点 − 终点」算出来？
============================================================================
目标
----
``reward.py`` 说进度项是 ``k·(γφ' − φ)``，还引了 Ng et al. 1999：这样塑形
不改变最优策略。这句话的可检验版本是**一条恒等式**：

    按 γ^t 加权的塑形回报，只由「起点势」和「终点势」决定，与走过的路无关。

这道题先在一回合真实数据上把这条恒等式验到 1e-12，再算一遍「如果塑形写成
φ' − φ 会怎样」——你会发现它多出一个和路径有关的偏差项，这正是「γ 不能省」
的定量理由。最后用两回合说明：塑形只改变回报的写法，不改变控制器怎么走。

原理
----
    记 φ_t = φ(d_t)，F_t = k·(γφ_{t+1} − φ_t)，T = 回合拍数。

    正确写法（本项目的实现）：
        Σ_{t=0}^{T−1} γ^t · F_t  =  k · (γ^T · φ_T − φ_0)

    错误写法（少乘一个 γ，即 F_t = k·(φ_{t+1} − φ_t)）：
        Σ_{t=0}^{T−1} γ^t · F'_t = k · [ −φ_0 + γ^T·φ_T
                                        + (1−γ)·Σ_{k=0}^{T−1} γ^k·φ_{k+1} ]

    两式只差最后那一项 k·(1−γ)·Σγ^kφ_{k+1}。因为 φ ≤ 0，这一项是负的，
    而且随回合变长而变大（本次实测 T=216 时 −1.52，是 shaped 回报的一半）——它不是常数，
    所以「绕远路」会被额外惩罚或奖励，塑形的理论保证就没了。

运行
----
    python stage6_env/homework/hw4_potential_shaping.py

产出
----
    终端：
      1) 两条恒等式的数值残差（判据 < 1e-12）
      2) 塑形回报 vs 朴素回报、端点项、偏差项的具体数值
      3) 两回合（直接走 / 先转 1.5 s）的对照：塑形只差端点，朴素差一个数量级
============================================================================
"""
from __future__ import annotations

import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]   # homework 是两级
sys.path.insert(0, str(ROOT))

import numpy as np

from stage0_env.config import GAMMA, PHI_DISTANCE_CAP, R_GOAL, R_PROGRESS_SCALE
from stage6_env.emr_env import EMREnv, act_twist
from stage6_env.reward import potential

#: 恒等式的数值判据。双精度求和的舍入在 1e-14 量级，留两个量级余量。
TOL = 1e-12
#: 回合 B 先原地转多少拍（1.5 s < 4 s，所以永远不会触发卡死判定）。
ORBIT_TICKS = 15


# ============================================================================
# 1. 恒等式
# ============================================================================
def discounted_sum(values: list[float], gamma: float) -> float:
    """返回 ``Σ_t γ^t · values[t]``。

    要求
    ----
    - 不要用 ``np.power(gamma, np.arange(T))`` 再点乘——那样在 T 很大时
      会先算出一堆极小的 γ^t 再相乘，精度没问题但多一次分配；
      直接循环累乘 ``w *= gamma`` 更清楚，也是「折扣」这个词最直白的写法。
    """
    raise NotImplementedError("请先实现 discounted_sum()")


def shaping_report(phis: list[float], gamma: float = GAMMA,
                   scale: float = R_PROGRESS_SCALE) -> dict[str, float]:
    """在一条 φ 序列上验证两条恒等式，返回各项数值。

    要求
    ----
    返回字典至少包含这些键（单位都是奖励）：

        T            回合拍数（= len(phis) − 1）
        shaped       Σ γ^t · k·(γφ_{t+1} − φ_t)
        endpoint     k·(γ^T·φ_T − φ_0)              ← shaped 应该等于它
        err_shaped   |shaped − endpoint|
        naive        Σ γ^t · k·(φ_{t+1} − φ_t)
        naive_pred   k·[−φ_0 + γ^T·φ_T + (1−γ)·Σ_{k=0}^{T−1} γ^k·φ_{k+1}]
        err_naive    |naive − naive_pred|
        bias         naive − shaped（应等于 k·(1−γ)·Σγ^kφ_{k+1}，为负）

    提示：``phis`` 长度是 ``T+1``（包含 reset 后的第一帧）。
    每一项都要按顺序累加，别先转成 numpy 再 ``sum``——这条判据是 1e-12，
    求和顺序会影响最后两位。
    """
    raise NotImplementedError("请先实现 shaping_report()")


# ============================================================================
# 2. 真实回合
# ============================================================================
def episode_phis(orbit_ticks: int = 0, *, seed: int = 0,
                 map_seed: int = 2000) -> tuple[list[float], dict]:
    """用 A* + DWA 开一回合，返回 ``(φ 序列, 最后一拍的 info)``。

    要求
    ----
    - 前 ``orbit_ticks`` 拍用 ``[-0.2, 1.0]`` 原地小半径转（净位移很小），
      之后交给 :class:`DwaController`；
    - 每一拍结束后按 ``potential(车心到目标的距离)`` 记一个 φ，
      所以长度是 ``拍数 + 1``；
    - 结束条件用 ``term or trunc``，返回最后一拍的 info。

    提示：``plan`` / ``smooth_path`` / ``DwaController`` 分别在
    ``stage4_astar.astar`` 与 ``stage5_dwa.dwa`` 里，函数内 import 即可
    （上面两个模块比本作业重，放模块顶部会让「未实现就跑」变慢）。
    """
    raise NotImplementedError("请先实现 episode_phis()")


# ============================================================================
# 3. 主流程
# ============================================================================
def main() -> int:
    print("=" * 78)
    print(" 作业 4：势函数塑形的账，能不能只用「起点 − 终点」算出来？")
    print("=" * 78)

    try:
        phis_a, info_a = episode_phis(orbit_ticks=0)
        phis_b, info_b = episode_phis(orbit_ticks=ORBIT_TICKS)
        rep_a = shaping_report(phis_a)
        rep_b = shaping_report(phis_b)
    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        return 1

    print(f" 常量：γ={GAMMA}、φ 上限 {PHI_DISTANCE_CAP:g} m、"
          f"进度倍率 k={R_PROGRESS_SCALE:g}、终局 {R_GOAL:+.0f}")
    print()
    print(f"    {'回合':<22}{'拍数':>6}{'结局':>10}{'φ_0':>9}{'φ_T':>9}")
    for name, phis, info in (("A 直接开", phis_a, info_a), ("B 先转 1.5 s", phis_b, info_b)):
        print(f"    {name:<22}{len(phis) - 1:>6d}{info['outcome']:>10}"
              f"{phis[0]:>9.4f}{phis[-1]:>9.4f}")
    print()
    print("    恒等式 A（正确写法 k·(γφ'−φ)）")
    print(f"      Σγ^t·F_t = {rep_a['shaped']:+.12f}，"
          f"k·(γ^T·φ_T − φ_0) = {rep_a['endpoint']:+.12f}，"
          f"残差 {rep_a['err_shaped']:.2e}")
    print(f"      B 回合：{rep_b['shaped']:+.12f} vs {rep_b['endpoint']:+.12f}，"
          f"残差 {rep_b['err_shaped']:.2e}")
    print()
    print("    恒等式 B（错误写法 k·(φ'−φ)，多出的偏差项在这里）")
    print(f"      Σγ^t·F'_t = {rep_a['naive']:+.6f}，"
          f"预测值 = {rep_a['naive_pred']:+.6f}，残差 {rep_a['err_naive']:.2e}")
    print(f"      偏差 bias = naive − shaped = {rep_a['bias']:+.6f}"
          f"（= k·(1−γ)·Σγ^k·φ_{{k+1}}，是负的、随回合变长变大）")
    print()
    print("    两回合对照：塑形只差端点，朴素差一个数量级")
    print(f"      塑形回报  A {rep_a['shaped']:+.6f}  B {rep_b['shaped']:+.6f}  "
          f"差 {rep_b['shaped'] - rep_a['shaped']:+.6f}")
    print(f"      朴素回报  A {rep_a['naive']:+.6f}  B {rep_b['naive']:+.6f}  "
          f"差 {rep_b['naive'] - rep_a['naive']:+.6f}")
    bound = R_PROGRESS_SCALE * abs(phis_a[-1])
    print(f"      端点项的量级上限 k·|φ_T| = {bound:.4f}；塑形差值 "
          f"{abs(rep_b['shaped'] - rep_a['shaped']):.4f} ≤ 它")
    print(f"      两条回合同样的起终点，所以「塑形不改变最优策略」这一半成立；"
          f"「加速」那一半要等阶段 7 的 PPO 曲线")

    both_reached = info_a["outcome"] == "reached" and info_b["outcome"] == "reached"
    err_ok = max(rep_a["err_shaped"], rep_b["err_shaped"],
                 rep_a["err_naive"], rep_b["err_naive"]) < TOL
    shape_gap = abs(rep_b["shaped"] - rep_a["shaped"])
    naive_gap = abs(rep_b["naive"] - rep_a["naive"])
    order_ok = shape_gap <= bound and naive_gap > shape_gap
    ok = both_reached and err_ok and order_ok
    print()
    print(" SELF CHECK（答案写在这里，别只写「是」）")
    print("  1. 为什么塑形回报只由端点决定？把 Σγ^t(γφ_{t+1}−φ_t) 展开，"
          "中间项整块对消，只剩 γ^Tφ_T − φ_0；这就是「望远镜求和」")
    print("  2. 少乘那个 γ 会怎样？多出 (1−γ)Σγ^kφ_{k+1}，它跟路径有关，"
          "所以绕远路会被额外扣分，塑形的「不改变最优策略」保证立刻失效")
    print(f"  3. 为什么 k={R_PROGRESS_SCALE:g} 不破坏这个结论？乘常数等于把势换成 "
          f"{R_PROGRESS_SCALE:g}φ，恒等式两边同时乘 {R_PROGRESS_SCALE:g}；"
          "Ng 等人的结论对任意势函数成立")
    print()
    print(f" [{'PASS' if ok else 'FAIL'}] 判据：两回合都到达、两条恒等式残差 < {TOL:g}、"
          f"塑形差 ≤ k·|φ_T| 且小于朴素差")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
