"""
============================================================================
阶段 7 · 作业 5：BC 在自己踩出来的状态上，还认路吗？
============================================================================
目标
----
BC 的验证 MSE 只有 0.004946，动作 MAE 0.02 / 0.03，看起来「学得很准」。
但闭环跑 20 张图，成功率只有 40%，60% 撞墙。为什么？

因为验证集的状态是 **DWA 踩出来的**，测试时的状态是 **BC 自己踩出来的**。
一步偏 2 cm，十步偏 20 cm，三十步就进了 DWA 没走过的走廊。
这就是分布漂移（covariate shift），DAgger 要解决的就是它。

这道题把「偏离」量化出来：

1. 同一张图，先让 DWA 跑一条专家轨迹（记录每一拍的位置）；
2. 重置同一张图，让 BC 跑，记录它每一拍的位置；
3. 对 BC 的每个位置，算它到专家折线的**最近距离**；
4. 按结局分组：成功回合的平均偏离 vs 撞墙回合的平均偏离。

你会看到撞墙回合的平均偏离约为成功回合的 3 倍。注意这是**相关**，
不是因果——撞墙会让轨迹提前截断，但「偏离越大越容易撞」的方向是清楚的。

数据与预算
----------
    10 张 easy 图（seed 2000–2009），每张跑 DWA + BC 各一遍；
    单核约 40–60 秒。不要一次跑 50 张，先把这 10 张跑透。

运行
----
    python stage7_ppo/homework/hw5_distribution_shift.py

产出
----
    终端：
      1) 每张图的专家长度、BC 走了多远、结局、平均/最大偏离
      2) 汇总分位数（mean / median / p90 / p99 / max）
      3) 成功 vs 撞墙分组均值 + [PASS]/[FAIL] 判据

提示
----
- 点到线段距离：把点投影到线段上，参数 ``t`` 夹到 ``[0,1]``，再算欧氏距离。
- BC 用 ``stage7_ppo.imitation.BCPolicy``；DWA 用
  ``stage8_dynamic.policies.DwaPolicy``。两者都吃 ``obs``，用
  ``stage7_ppo.evaluate.act`` 统一调用。
- 评测时 ``noise=False``，否则传感器噪声会把「策略偏离」和「观测噪声」混在一起。
- 每换一张图要 ``reset()`` 策略；DWA 内部的 A* 路径要重规划。
============================================================================
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]   # homework 是两级
sys.path.insert(0, str(ROOT))

import numpy as np

from stage0_env.config import ROBOT_RADIUS
from stage6_env.emr_env import EMREnv
from stage7_ppo.evaluate import act
from stage7_ppo.imitation import BCPolicy
from stage8_dynamic.policies import DwaPolicy

#: 10 张 easy 验证图。用 val 段而不是 test 段：test 只在最终评测碰一次。
SEEDS: tuple[int, ...] = tuple(range(2000, 2010))

#: 单回合最多跑多少拍（1200 拍 = 120 s 仿真，足够超时）。
MAX_STEPS = 1200


# ============================================================================
# 1. 几何：点到折线的距离
# ============================================================================
def segment_distance(point: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """点 ``point`` 到线段 ``ab`` 的最短距离。

    要求
    ----
    - 投影参数 ``t = dot(p−a, b−a) / dot(b−a, b−a)``，夹到 ``[0, 1]``；
    - 返回 ``||p − (a + t(b−a))||``；
    - ``a == b``（退化线段）时直接返回 ``||p−a||``，不要除 0。

    提示：这是全题唯一需要手写的几何；``numpy`` 的 ``clip`` 比 ``if`` 干净。
    """
    raise NotImplementedError("请先实现 segment_distance()")


def distance_to_path(point: np.ndarray, path: np.ndarray) -> float:
    """点到折线 ``path``（形状 ``(T, 2)``）的最短距离。

    要求
    ----
    - 对 ``path`` 的每一条相邻线段调 ``segment_distance``，取最小值；
    - ``path`` 少于 2 个点时返回 ``||point − path[0]||``；
    - 返回 float。

    提示：T 大约 300–600，逐段循环足够快；不要上 KDTree。
    """
    raise NotImplementedError("请先实现 distance_to_path()")


# ============================================================================
# 2. 跑两条轨迹
# ============================================================================
def rollout(
    env: EMREnv,
    policy: object,
    seed: int,
) -> tuple[np.ndarray, str, float]:
    """在 ``seed`` 这张图上跑完一回合，返回 ``(位置序列, 结局, 行驶距离)``。

    要求
    ----
    - ``env.reset(seed=seed, options={"map_seed": seed})``；
    - 策略有 ``reset()`` 就先调（DWA 要清掉上一张图的 A* 路径）；
    - 每一拍用 ``act(policy, obs, deterministic=True)`` 取动作；
    - 记录**执行后**的 ``env.state[:2]``（第一帧是 reset 后的起点）；
    - 终止或截断就停；最多 ``MAX_STEPS`` 拍；
    - 结局从 ``info["outcome"]`` 取（reached / collision / timeout / stuck）。

    提示：``env.state`` 的布局是 ``[x, y, θ, v, ω]``，取前两维。
    位置序列的第一行是起点，所以长度 = 拍数 + 1。
    """
    raise NotImplementedError("请先实现 rollout()")


# ============================================================================
# 3. 偏离统计
# ============================================================================
def deviation_records(
    env: EMREnv,
    bc: BCPolicy,
    seeds: tuple[int, ...] = SEEDS,
) -> list[dict[str, object]]:
    """对每张图跑 DWA 与 BC，返回每张图的偏离记录。

    要求
    ----
    每条记录是个字典，至少含：
    - ``seed``、``outcome``、``expert_length``、``bc_travelled``；
    - ``distances``：``np.ndarray``，BC 每个位置到专家折线的距离；
    - ``mean``、``p90``、``max``：``distances`` 的三个汇总值。

    流程
    ----
    1. 每张图**新建**一个 ``DwaPolicy(env)``，跑 ``rollout`` 得专家轨迹；
    2. 同一张图 ``reset`` 后跑 ``bc``（BC 无状态，不用 reset）；
    3. 对 BC 的每个位置调 ``distance_to_path``；
    4. 专家轨迹长度用相邻点欧氏距离求和。

    提示：``DwaPolicy(env)`` 构造时会绑定当前 ``env``；换图后必须新建，
    或者至少 ``reset()``，否则它会拿旧地图的路径去追新目标。
    """
    raise NotImplementedError("请先实现 deviation_records()")


# ============================================================================
# 4. 主流程
# ============================================================================
def main() -> int:
    print("=" * 78)
    print(" 作业 5：BC 的分布漂移 —— 它离专家轨迹到底有多远")
    print("=" * 78)
    print(f" {len(SEEDS)} 张 easy 图（seed {SEEDS[0]}–{SEEDS[-1]}），"
          f"机器人半径 {ROBOT_RADIUS:g} m，评测 noise=False")

    env = EMREnv(difficulty="easy", map_seed=SEEDS[0], noise=False)
    bc = BCPolicy()
    try:
        records = deviation_records(env, bc)
    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        return 1
    finally:
        env.close()

    print()
    print(f" {'seed':>5}{'结局':>11}{'专家长度':>10}{'BC 行驶':>10}"
          f"{'平均偏离':>10}{'p90':>8}{'最大':>8}")
    print(" " + "-" * 64)
    for r in records:
        print(f" {int(r['seed']):>5}{str(r['outcome']):>11}"
              f"{float(r['expert_length']):>10.2f}{float(r['bc_travelled']):>10.2f}"
              f"{float(r['mean']):>10.3f}{float(r['p90']):>8.3f}"
              f"{float(r['max']):>8.3f}")

    pooled = np.concatenate([np.asarray(r["distances"]) for r in records])
    reached = [np.asarray(r["distances"]) for r in records if r["outcome"] == "reached"]
    crashed = [np.asarray(r["distances"]) for r in records if r["outcome"] == "collision"]
    mean_reached = float(np.concatenate(reached).mean()) if reached else float("nan")
    mean_crashed = float(np.concatenate(crashed).mean()) if crashed else float("nan")

    print()
    print(f" 汇总：{len(pooled)} 个 BC 位置")
    print(f"   mean {pooled.mean():.4f}  median {np.median(pooled):.4f}  "
          f"p90 {np.percentile(pooled, 90):.4f}  "
          f"p99 {np.percentile(pooled, 99):.4f}  max {pooled.max():.4f}")
    print(f"   偏离 > 0.3 m 的步数占比 {float((pooled > 0.3).mean()):.3f}；"
          f"> 0.5 m 的占比 {float((pooled > 0.5).mean()):.3f}")
    print(f"   成功 {len(reached)} 张，平均偏离 {mean_reached:.4f}；"
          f"撞墙 {len(crashed)} 张，平均偏离 {mean_crashed:.4f}；"
          f"比值 {mean_crashed / mean_reached:.2f}×")

    ok = (
        len(records) == len(SEEDS)
        and 4 <= len(crashed) <= 6
        and mean_crashed > 2.0 * mean_reached
        and 0.40 < float(np.percentile(pooled, 90)) < 0.55
        and abs(float(pooled.mean()) - 0.1811) < 0.01
    )

    print()
    print(" 1. 为什么「验证 MSE 很小」不等于「闭环能跑」")
    print("    BC 只在专家分布上被考核：它见过的状态都是 DWA 摆好的。")
    print("    一旦自己偏 5 cm，下一个状态就落到训练集之外，误差继续放大；")
    print("    撞墙回合的平均偏离是成功回合的 3 倍，方向与这个机制一致。")

    print()
    print(" 2. DAgger 改的是什么")
    print("    DAgger 让**当前策略**去跑，再由专家在它踩到的状态上打标签；")
    print("    训练集从「专家分布」变成「专家 + 学生分布的混合」。")
    print("    代价是要多次采集、多次询问专家；本项目的 DWA 是现成的，")
    print("    所以阶段 7 没做 DAgger，只把它留成下一步的作业。")

    print()
    print(" 3. 这道题的边界")
    print("    「偏离越大越容易撞」是相关：撞墙会让轨迹提前结束，")
    print("    失败回合的样本天然更短。要证因果，得做反事实配对实验")
    print("    （同一状态、同一动作噪声、只改初始偏移），这道题没做。")

    print()
    print(" SELF CHECK（答案写在这里，别只写「是」）")
    print("  1. 为什么 BC 的验证集状态来自 DWA，而测试状态来自 BC？")
    print("  2. 点到线段距离里，为什么参数 t 要夹到 [0,1]？不夹会算成什么？")
    print("  3. 如果让你用 DAgger 重训 30 分钟，你会怎么选「问专家」的状态？")
    print()
    print(f" [{'PASS' if ok else 'FAIL'}] 判据：10 张图、撞墙 4–6 张、"
          f"撞墙平均偏离 > 2× 成功、pooled p90∈(0.40, 0.55)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
