"""
============================================================================
阶段 7 · 作业 2：把 GAE 手算一遍 —— 5 步，λ=0.95，别调库
============================================================================

目标
----
PPO 的 actor 不是直接用折扣回报 ``G_t`` 更新，而是用 GAE：

    δ_t = r_t + γ·V(s_{t+1}) − V(s_t)
    A_t = δ_t + γλ·δ_{t+1} + (γλ)²·δ_{t+2} + … + (γλ)^{T−t−1}·δ_{T−1}

SB3 一行 ``compute_advantages`` 就把它算完了，所以大部分人从没验证过
自己理解得对不对。这道题给你一个 5 步回合，让你同时算：

- 折扣回报 ``G_t``（MC 目标）；
- TD 残差 ``δ_t``；
- GAE(λ=0.95)；
- GAE(λ=1.0)，验证恒等式 ``A_t = G_t − V(s_t)``。

数据（固定，不要改）
--------------------
    步 t       0      1      2      3      4
    r_t     -0.01  -0.01  -0.01  -0.01  14.99   ← 第 5 步到达，+15 并进 −0.01
    V(s_t)   8.0    8.5    9.0    9.5   10.0
    V(s_5) = 0（终止状态没有价值）

运行
----
    python stage7_ppo/homework/hw2_gae_by_hand.py

产出
----
    终端：
      1) 一张 5 行表：r、V、δ、G、G−V、A(0.95)、A(1.0)
      2) 三条自检：A(1.0) 是否逐位等于 G−V；A_4 是否等于 δ_4；A 是否单调降
      3) [PASS]/[FAIL] 判据

提示
----
- 反向递推：先算 ``δ_4``，再 ``A_4 = δ_4``，然后
  ``A_t = δ_t + γλ·A_{t+1}``。
- ``γ`` 与 ``λ`` 从 ``stage0_env.config`` 拿（``GAMMA``、``PPO_GAE_LAMBDA``）。
- 别把 ``λ`` 和 ``γ`` 乘反：衰减因子是 ``γ·λ = 0.9405``。
- 浮点数比较用绝对误差，不要写 ``==``。
============================================================================
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]   # homework 是两级
sys.path.insert(0, str(ROOT))

from stage0_env.config import GAMMA, PPO_GAE_LAMBDA

#: 5 步回合的奖励。最后一步是「到达 +15」把该步的 −0.01 并进去。
REWARDS: tuple[float, ...] = (-0.01, -0.01, -0.01, -0.01, 14.99)

#: 价值网络在 5 个状态上的估计。故意不是真值：GAE 的作用就是拿它当基线。
VALUES: tuple[float, ...] = (8.0, 8.5, 9.0, 9.5, 10.0)

#: 判据容差。float64 的往返误差在 1e-15 量级，留三个量级余量。
TOL = 1e-9


# ============================================================================
# 1. 三个手算函数
# ============================================================================
def discounted_returns(
    rewards: tuple[float, ...] | list[float],
    *,
    gamma: float = GAMMA,
) -> list[float]:
    """蒙特卡洛折扣回报 ``G_t = r_t + γ·r_{t+1} + γ²·r_{t+2} + …``。

    要求
    ----
    - 从最后一步反向累加：``acc = r_t + gamma * acc``；
    - 返回长度与 ``rewards`` 相同；
    - 终止之后没有奖励，所以 ``G_4 = r_4``。

    提示：不要用 ``sum(r * gamma**k)`` 的正向写法，反向一遍更稳也更快。
    """
    raise NotImplementedError("请先实现 discounted_returns()")


def td_residuals(
    rewards: tuple[float, ...] | list[float],
    values: tuple[float, ...] | list[float],
    *,
    gamma: float = GAMMA,
) -> list[float]:
    """TD 残差 ``δ_t = r_t + γ·V(s_{t+1}) − V(s_t)``，终止后 ``V = 0``。

    要求
    ----
    - ``t < T−1`` 时用 ``values[t+1]``；``t = T−1`` 时用 ``0.0``；
    - 返回长度与输入相同；
    - 不要在这里乘 ``λ``——``λ`` 是 GAE 递推的事，不是 δ 的事。

    提示：``values`` 与 ``rewards`` 必须等长，长度不等直接 ``ValueError``。
    """
    raise NotImplementedError("请先实现 td_residuals()")


def gae(
    rewards: tuple[float, ...] | list[float],
    values: tuple[float, ...] | list[float],
    *,
    gamma: float = GAMMA,
    lam: float = PPO_GAE_LAMBDA,
) -> list[float]:
    """广义优势估计 ``A_t = δ_t + γλ·A_{t+1}``（反向递推）。

    要求
    ----
    - 先算 ``δ``（可以直接调 ``td_residuals``，也可以内联）；
    - 反向：``acc = δ_t + gamma * lam * acc``，``A_t = acc``；
    - 返回长度与输入相同；
    - ``lam = 1.0`` 时必须逐位等于 ``G_t − V(s_t)``（这是判据）。

    提示：``lam`` 可以取 0（只看一步 TD），也可以取 1（退化成 MC 减基线）；
    这两个端点是最容易暴露「衰减因子乘错」的自检。
    """
    raise NotImplementedError("请先实现 gae()")


# ============================================================================
# 2. 主流程
# ============================================================================
def main() -> int:
    print("=" * 78)
    print(" 作业 2：手算 GAE —— 5 步、λ=0.95、γ=0.99")
    print("=" * 78)
    print(f" γ={GAMMA:g}  λ={PPO_GAE_LAMBDA:g}  γλ={GAMMA * PPO_GAE_LAMBDA:g}  "
          f"奖励={list(REWARDS)}")

    try:
        returns = discounted_returns(REWARDS)
        deltas = td_residuals(REWARDS, VALUES)
        adv = gae(REWARDS, VALUES)
        adv_mc = gae(REWARDS, VALUES, lam=1.0)
        adv_td = gae(REWARDS, VALUES, lam=0.0)
    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        return 1

    print()
    print(f" {'t':>2}{'r_t':>8}{'V(s_t)':>9}{'δ_t':>9}{'G_t':>11}"
          f"{'G_t−V_t':>11}{'A(0.95)':>11}{'A(1.0)':>11}{'A(0)':>9}")
    print(" " + "-" * 80)
    for t in range(len(REWARDS)):
        print(f" {t:>2}{REWARDS[t]:>8.2f}{VALUES[t]:>9.2f}{deltas[t]:>+9.4f}"
              f"{returns[t]:>11.5f}{returns[t] - VALUES[t]:>+11.5f}"
              f"{adv[t]:>+11.5f}{adv_mc[t]:>+11.5f}{adv_td[t]:>+9.4f}")

    err_mc = max(abs(a - (g - v)) for a, g, v in zip(adv_mc, returns, VALUES))
    tail_ok = abs(adv[-1] - deltas[-1]) < TOL
    decreasing = all(adv[t] > adv[t + 1] for t in range(len(adv) - 1))

    print()
    print(" 1. 端点自检")
    print(f"    A(λ=1) 与 G−V 的最大差：{err_mc:.2e}（判据 < {TOL:g}）")
    print(f"    A_4 与 δ_4 的差：{abs(adv[-1] - deltas[-1]):.2e}"
          "（终止处没有未来，GAE 必须退化成一步 TD）")
    print(f"    A(λ=0) 就是 δ：最大差 "
          f"{max(abs(a - d) for a, d in zip(adv_td, deltas)):.2e}")

    print()
    print(" 2. λ 在做什么")
    print(f"    A_0(λ=0.95) = {adv[0]:+.5f}，A_0(λ=1.0) = {adv_mc[0]:+.5f}，"
          f"差 {adv_mc[0] - adv[0]:.5f}")
    print(f"    衰减因子 γλ={GAMMA * PPO_GAE_LAMBDA:g}：第 5 步的 +14.99 传到第 0 步时，"
          f"权重是 (γλ)^4 = {(GAMMA * PPO_GAE_LAMBDA) ** 4:.4f}")
    print(f"    G_0−V_0 = {returns[0] - VALUES[0]:.5f} 是 MC 目标减基线；"
          f"λ<1 用 δ 的几何和替代它，方差更小、偏差换进来")

    ok = (
        err_mc < TOL
        and tail_ok
        and decreasing
        and abs(adv[0] - 5.359271) < 1e-5
        and abs(adv_mc[0] - 6.359930) < 1e-5
        and abs(adv_td[0] - 0.405) < 1e-9
    )

    print()
    print(" 3. 结论")
    print("    ① GAE 不是另一种回报，它是「δ 的指数加权和」；λ=1 严格等于 G−V，")
    print("       λ=0 严格等于一步 TD。两个端点都能手算，中间的 0.95 才可信。")
    print("    ② 这道题的 V 是故意估偏的：A 全为正，说明价值网络系统性低估了")
    print("       这条轨迹；PPO 会把这些正优势乘进 ratio，把动作概率推高。")
    print("    ③ 实际训练里 V 每轮都变，所以 GAE 只是「用旧 V 算的一次性目标」，")
    print("       不是真值——这也是 PPO 要 clip 的原因之一。")

    print()
    print(" SELF CHECK（答案写在这里，别只写「是」）")
    print("  1. 为什么 A(λ=1) 等于 G−V，而 A(λ=0) 只等于一步 TD？把几何和写开。")
    print("  2. γ 和 λ 各自控制什么？把其中一个设成 0 会分别发生什么？")
    print("  3. 这里的 V 是「错的」，GAE 还能用吗？它影响的是偏差还是方差？")
    print()
    print(f" [{'PASS' if ok else 'FAIL'}] 判据：A(1)=G−V 误差 < {TOL:g}；"
          f"A_4=δ_4；A 单调降；A_0(0.95)=+5.35927")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
