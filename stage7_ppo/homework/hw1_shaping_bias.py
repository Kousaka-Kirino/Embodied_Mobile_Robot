"""
============================================================================
阶段 7 · 作业 1：塑形折扣偏置 —— 为什么「不动」曾经是理性选择
============================================================================

目标
----
v4 训了 40 万步，成功率停在 15%，失败里 40% 是 stuck、45% 是 timeout；
车不是不会走，是学会了「慢慢耗到 60 秒」。根因不在网络，在奖励：

    进度项 = k · (γ · φ(s') − φ(s)),  k = 10, γ = 0.99, φ(d) = −min(d, 30)/30

这个式子是「打折的势差」。γ < 1 时，即使 s' = s（原地不动），
也会凭空多出 ``k(γ−1)φ(s)`` 的正收益；距离越远，白拿得越多。
这道题让你把这个「白拿」一步步算出来，再和修正后的 γ = 1 对比。

你要算的三个量
--------------
1. 单步：原地不动一步拿多少塑形？全速前进一步拿多少？
2. 边际：前进比不动多拿多少？它和「真实进度」对不对得上？
3. 回合：原地耗满 600 步 vs 334 步到达，两种策略的总回报差多少？

算完你会看到：γ = 0.99 时，单步「前进」其实仍高于「不动」，
真正的问题是**年金**——不动能把 ``k(γ−1)φ`` 领满 600 次，
而到达会把这笔年金提前掐断。所以「耗到超时」与「到达」的回报几乎打平。

运行
----
    python stage7_ppo/homework/hw1_shaping_bias.py

产出
----
    终端：
      1) d = 5/10/20/30 m 的「不动 / 前进 / 边际」两栏（γ=0.99 vs 1.0）
      2) 一个回合级的对照：原地耗满 vs 全速到达
      3) 结论 + [PASS]/[FAIL] 判据

提示
----
- 常量从 ``stage0_env.config`` 拿，别抄数字；``V_MAX`` 是 0.60 m/s，
  ``CONTROL_DT`` 是 0.10 s，所以一步最多前进 0.06 m。
- ``φ`` 是**负**的（越远越负），所以 ``(γ−1)φ`` 是**正**的。
- 回合级不要只乘 600：前进那一路的 φ 在变，要逐拍累加。
============================================================================
"""
from __future__ import annotations

import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]   # homework 是两级
sys.path.insert(0, str(ROOT))

from stage0_env.config import (
    CONTROL_DT,
    GAMMA,
    PHI_DISTANCE_CAP,
    R_PROGRESS_GAMMA,
    R_PROGRESS_SCALE,
    R_STEP,
    V_MAX,
)

#: 到达 / 超时的终端奖励（与 stage6_env/reward.py 一致）。
R_TERMINAL_REACH = 15.0
R_TERMINAL_TIMEOUT = -5.0

#: 回合级对照用的初始距离：20 m 在 30 m 截断之内，便于手算。
D_TEST = 20.0

#: 超时步数：EPISODE_T_MAX / CONTROL_DT = 60 s / 0.1 s。
EPISODE_STEPS = 600


# ============================================================================
# 1. 势函数与单步塑形
# ============================================================================
def potential(distance: float, *, cap: float = PHI_DISTANCE_CAP) -> float:
    """势函数 ``φ(d) = −min(max(d, 0), cap) / cap``，返回 ``[-1, 0]``。

    要求
    ----
    - 距离先夹到 ``[0, cap]``，再取负、除以 ``cap``；
    - ``d = 0`` 时返回 ``0.0``，``d ≥ cap`` 时返回 ``−1.0``；
    - 不要在这里乘 ``R_PROGRESS_SCALE``——缩放是塑形项的事。

    提示：``cap`` 默认取 ``PHI_DISTANCE_CAP``，不要写死 30。
    """
    raise NotImplementedError("请先实现 potential()")


def shaping_gain(
    distance: float,
    *,
    gamma: float,
    speed: float = V_MAX,
    control_dt: float = CONTROL_DT,
) -> tuple[float, float]:
    """返回 ``(原地不动一步的塑形收益, 全速前进一步的塑形收益)``。

    要求
    ----
    - 不动：``s' = s``，所以收益是 ``k · (γ·φ(d) − φ(d))``；
    - 前进：一步走 ``speed · control_dt`` 米，距离变成 ``max(0, d − 步长)``，
      收益是 ``k · (γ·φ(d_next) − φ(d))``；
    - ``k = R_PROGRESS_SCALE``，不要写死 10。

    提示：两个返回值都只含**进度项**，不含 ``R_STEP``、也不含终端奖励。
    """
    raise NotImplementedError("请先实现 shaping_gain()")


# ============================================================================
# 2. 回合级对照
# ============================================================================
def episode_return(
    *,
    gamma: float,
    distance: float = D_TEST,
    max_steps: int = EPISODE_STEPS,
) -> dict[str, float]:
    """同一张图上「原地耗满」与「全速到达」两条策略的总回报。

    要求
    ----
    - 原地：``max_steps`` 拍都停在 ``distance``，塑形每拍都是
      ``k(γ−1)φ(d)``；再加每拍 ``R_STEP`` 与超时终端 ``R_TERMINAL_TIMEOUT``；
    - 到达：每拍前进 ``V_MAX · CONTROL_DT``，用 ``ceil(distance / 步长)``
      算需要几拍；塑形要**逐拍累加** ``k(γ·φ(d_next) − φ(d))``，
      不能拿 ``k(φ(0) − φ(d))`` 一把算完（那只在 γ = 1 时成立）；
    - 返回键：``"linger"``、``"reach"``、``"travel_steps"``、
      ``"shaping_linger"``、``"shaping_reach"``，都是 float。

    提示：到达那一路的最后一拍可能「走过头」，``φ`` 里已经夹到 0，不用特判。
    """
    raise NotImplementedError("请先实现 episode_return()")


# ============================================================================
# 3. 主流程
# ============================================================================
def main() -> int:
    print("=" * 78)
    print(" 作业 1：塑形折扣偏置 —— 不动 vs 前进，γ=0.99 vs γ=1.0")
    print("=" * 78)
    print(f" 参数：k={R_PROGRESS_SCALE:g}  cap={PHI_DISTANCE_CAP:g} m  "
          f"V_MAX={V_MAX:g} m/s  dt={CONTROL_DT:g} s  步长={V_MAX * CONTROL_DT:.2f} m")
    print(f" 训练用的 γ={GAMMA:g}，修正后 R_PROGRESS_GAMMA={R_PROGRESS_GAMMA:g}")

    try:
        table = []
        for d in (5.0, 10.0, 20.0, 30.0):
            for gamma, label in ((GAMMA, "γ=0.99"), (R_PROGRESS_GAMMA, "γ=1.00")):
                still, forward = shaping_gain(d, gamma=gamma)
                table.append((d, label, still, forward, forward - still))

        ep_discount = episode_return(gamma=GAMMA)
        ep_plain = episode_return(gamma=R_PROGRESS_GAMMA)
    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        return 1

    print()
    print(" 1. 单步塑形收益（只含进度项，单位：奖励/步）")
    print(f"    {'d(m)':>5}  {'配置':<7}{'不动':>12}{'全速前进':>12}{'前进−不动':>12}")
    print("    " + "-" * 56)
    for d, label, still, forward, marginal in table:
        print(f"    {d:>5.0f}  {label:<7}{still:>+12.5f}{forward:>+12.5f}{marginal:>+12.5f}")

    print()
    print(f" 2. 回合级：d={D_TEST:.0f} m，超时 {EPISODE_STEPS} 拍，"
          f"到达需要 {ep_discount['travel_steps']:.0f} 拍")
    print(f"    {'配置':<7}{'原地耗满':>14}{'全速到达':>14}{'到达−原地':>14}"
          f"{'到达塑形':>12}")
    print("    " + "-" * 63)
    for label, ep in (("γ=0.99", ep_discount), ("γ=1.00", ep_plain)):
        gap = ep["reach"] - ep["linger"]
        print(f"    {label:<7}{ep['linger']:>+14.3f}{ep['reach']:>+14.3f}"
              f"{gap:>+14.3f}{ep['shaping_reach']:>+12.3f}")

    still20 = shaping_gain(D_TEST, gamma=GAMMA)[0]
    forward20 = shaping_gain(D_TEST, gamma=GAMMA)[1]
    plain_still = shaping_gain(D_TEST, gamma=R_PROGRESS_GAMMA)[0]
    plain_forward = shaping_gain(D_TEST, gamma=R_PROGRESS_GAMMA)[1]
    gap_discount = ep_discount["reach"] - ep_discount["linger"]
    gap_plain = ep_plain["reach"] - ep_plain["linger"]

    print()
    print(" 3. 结论")
    print(f"    ① γ=0.99 时，在 d={D_TEST:.0f} m 处原地不动每步白拿 "
          f"{still20:+.4f}；前进只比它多 {forward20 - still20:+.4f}。")
    print(f"    ② 单步看「前进」仍高于「不动」（{forward20:+.4f} > {still20:+.4f}），"
          "所以不是贪心一步选错，")
    print(f"       是年金：不动能领满 {EPISODE_STEPS} 拍，"
          f"累计塑形 {ep_discount['shaping_linger']:+.2f}；")
    print(f"       到达会把年金掐断，塑形总额只有 {ep_discount['shaping_reach']:+.2f}。")
    print(f"    ③ 回合回报上，γ=0.99 的「耗到超时」与「到达」只差 {gap_discount:+.2f}；"
          f"γ=1.00 差 {gap_plain:+.2f}。")
    print(f"    ④ 修正后不动严格为 {plain_still:+.1f}，前进每步 {plain_forward:+.4f}，"
          f"到达塑形恒为 {ep_plain['shaping_reach']:+.2f}（= k·|φ(d)|）。")

    ok = (
        abs(plain_still) < 1e-12
        and abs(still20 - (1.0 - GAMMA) * D_TEST / PHI_DISTANCE_CAP * R_PROGRESS_SCALE) < 1e-6
        and abs(forward20 - still20
                - R_PROGRESS_SCALE * GAMMA * (V_MAX * CONTROL_DT) / PHI_DISTANCE_CAP) < 1e-6
        and gap_discount < 1.0
        and gap_plain > 25.0
        and abs(ep_discount["shaping_reach"] - 17.74) < 0.1
    )

    print()
    print(" SELF CHECK（答案写在这里，别只写「是」）")
    print("  1. 为什么 γ<1 时「不动」也有正塑形？把 (γ−1)φ 的符号完整写一遍。")
    print("  2. 为什么单步「前进」更高，回合回报却几乎打平？「年金」指什么？")
    print("  3. PBRS 的「最优策略不变」需要什么前提？函数近似下它为什么失效？")
    print()
    print(f" [{'PASS' if ok else 'FAIL'}] 判据：γ=1 不动严格为 0；γ=0.99、d=20 的不动"
          f"收益 = k(γ−1)φ = "
          f"{(1.0 - GAMMA) * D_TEST / PHI_DISTANCE_CAP * R_PROGRESS_SCALE:+.4f}；")
    print(f"        γ=0.99 的回合差 < 1.0，γ=1.00 的回合差 > 25.0")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
