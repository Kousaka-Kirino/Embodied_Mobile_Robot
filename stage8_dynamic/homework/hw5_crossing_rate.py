"""==============================================================================
阶段 8 · 作业 5：用一个「行人不让路」的场景，量出 20 个点的差距
==============================================================================

目标
----
用 ``run_scenario()`` 在 **crossing** 场景上各跑 5 张图，把 DWA 与 SocialDWA
的撞人率算出来，写成一张对比表，并回答一个问题：

    「多一行代码，换来的到底是几个百分点？」

答案是 **20 个百分点**（1/5），而且这 20 个点在 crowded 场景里**量不出来**
（那里两个策略都是 100% 成功）——这正是「测试要有区分度」的意思。

原理
----
``ScenarioResult`` 已经把一次压测的账算好了：

    n                 = 跑了几个种子
    success_rate      = 成功数 / n
    collision_rate    = (hit_wall + hit_pedestrian) / n
    pedestrian_hit_rate = hit_pedestrian / n          ← 这道题要看的数
    mean_time         = 成功那几张图的平均用时（秒）

场景参数写在 ``stress.SCENARIOS`` 里，crossing 是「3 个人横穿、速度 0.4–0.8 m/s、
policy=crossing（不看车）」。为什么必须用 crossing：crowded 那 6 个人是 **social**，
他们会主动躲车，于是 DWA 也撞不到人，两个策略都是 100%——指标失效。
一个测试如果对所有被测实现都给满分，它测的不是实现，是场景。

运行
----
    python stage8_dynamic/homework/hw5_crossing_rate.py

产出
----
终端：
    1) 5 个种子的逐图明细（成功 / 撞人 / 撞墙 / 用时）
    2) 两个策略的汇总对比表与差值
    3) 一条 [PASS] 判据行与三问 SELF CHECK
（跑完约 40 秒：2 个策略 × 5 张图 × 每张 20 秒上下。）
"""
from __future__ import annotations

import pathlib
import sys
from typing import Sequence

ROOT = pathlib.Path(__file__).resolve().parents[2]      # homework 是两级
sys.path.insert(0, str(ROOT))

import numpy as np

from stage8_dynamic.policies import DwaPolicy, SocialDwaPolicy
from stage8_dynamic.stress import ScenarioResult, run_scenario

# ==== 1. 常量 ====
#: 场景：crossing（行人不让路），这是唯一能让「撞人」这件事显形的场景。
SCENARIO = "crossing"
#: 种子：取动态分区里的前 5 个（2300–2304，见 README 附录 B 的种子分区）。
SEEDS: tuple[int, ...] = (2300, 2301, 2302, 2303, 2304)
#: 两个被测策略：(显示名, 构造函数)。
POLICIES: tuple[tuple[str, type], ...] = (
    ("DWA", DwaPolicy),
    ("SocialDWA", SocialDwaPolicy),
)


# ==== 2. 待实现 ====
def compare(*, scenario: str = SCENARIO, seeds: Sequence[int] = SEEDS) -> list[ScenarioResult]:
    """跑完两个策略，按 ``POLICIES`` 的顺序返回结果。

    要求
    ----
    - 对 ``POLICIES`` 里的每一项调一次 ``run_scenario(scenario, cls, seeds=seeds)``；
    - 返回的 list 顺序与 ``POLICIES`` 一致，长度 2；
    - 不许改场景参数（``n_peds`` / ``ped_speed`` / ``ped_policy`` 都从
      ``SCENARIOS`` 来），否则两个策略就不是在同一个世界里比。

    提示：``run_scenario`` 的第二个参数是**可调用对象**，直接传类就行——
    它内部会 ``make_policy(env)`` 造实例。
    """
    raise NotImplementedError("请先实现 compare()")


def table_rows(results: Sequence[ScenarioResult]) -> list[str]:
    """把结果写成对比表的正文行（每行一个策略）。

    要求
    ----
    每行至少含：策略名、成功（数/总数 与百分比）、撞人（数/总数 与百分比）、
    撞墙数、平均用时。列宽自己定，但**同一列必须对齐**。
    成功/撞人/撞墙的**个数**从 ``result.report.counts()`` 里取（键就是细类名），
    平均用时用 ``result.mean_time``。

    提示：``f"{name:<12}{rate:>7.1%}"`` 这种宽度写死的格式串最好用；
    ``counts()`` 返回的是 ``dict[str, int]``，缺的键用 ``.get(k, 0)``。
    ``res.policy`` 存的是**类名**（``SocialDwaPolicy``，15 个字符），要显示成
    ``SocialDWA`` 就自己建一个 ``{cls.__name__: name for name, cls in POLICIES}`` 的映射。
    """
    raise NotImplementedError("请先实现 table_rows()")


def verdict(results: Sequence[ScenarioResult]) -> bool:
    """判据：crossing 上 DWA 的撞人率 > 0，SocialDWA 的撞人率 == 0。

    要求
    ----
    - 两条都成立才返回 True；
    - 只用 ``pedestrian_hit_rate``，不要用 ``collision_rate``（后者把撞墙也算进去，
      而这道题问的是「撞人」）。

    提示：``results[0]`` 是 DWA、``results[1]`` 是 SocialDWA（与 ``POLICIES`` 同序）。
    """
    raise NotImplementedError("请先实现 verdict()")


# ==== 3. 主流程 ====
def main() -> int:
    print("=" * 78)
    print(" 作业 5：用一个「行人不让路」的场景，量出 20 个点的差距")
    print("=" * 78)
    print()

    try:
        print(f" 场景 {SCENARIO}（3 人横穿、0.40–0.80 m/s、policy=crossing），"
              f"种子 {SEEDS[0]}–{SEEDS[-1]}（{len(SEEDS)} 张图）")
        print()

        results = compare()
        disp = {cls.__name__: name for name, cls in POLICIES}

        # ---- 3.1 逐图明细 ----
        print(f"   {'策略':<12}{'种子':>6}{'成功':>6}{'撞人':>6}{'撞墙':>6}{'用时':>9}")
        print("   " + "-" * 74)
        for res in results:
            for tr in res.report.traces:
                print(f"   {disp.get(res.policy, res.policy):<12}{tr.map_seed:>6}"
                      f"{'是' if tr.success else '否':>5}"
                      f"{'是' if tr.hit_pedestrian else '否':>6}"
                      f"{'是' if tr.outcome == 'collision' and not tr.hit_pedestrian else '否':>6}"
                      f"{tr.t[-1] if len(tr) else 0.0:>8.1f}s")

        # ---- 3.2 汇总表 ----
        print()
        print(f"   {'策略':<12}{'成功':>14}{'撞人':>14}{'撞墙':>10}{'平均用时':>10}")
        print("   " + "-" * 74)
        for line in table_rows(results):
            print("   " + line)

        # ---- 3.3 差值 ----
        dwa, soc = results[0], results[1]
        d_ped = dwa.pedestrian_hit_rate
        s_ped = soc.pedestrian_hit_rate
        d_succ = dwa.success_rate
        s_succ = soc.success_rate
        print()
        print(f"   撞行人：DWA {d_ped:.1%} → SocialDWA {s_ped:.1%}"
              f"（少了 {(d_ped - s_ped) * 100:.0f} 个百分点）")

        # ---- 3.4 区分度对照：同一个策略换到 crowded，指标就失效了 ----
        print("   对照：同一个 DWA 在 crowded（6 个 social 行人）里撞人 0%"
              "（README §5 的压测总表）——不是它变强了，是行人躲开了；"
              "所以这道题只能用 crossing 量。")

        print()
        ok = bool(verdict(results))

        print(" SELF CHECK（答案写在这里，别只写「是」）")
        print(f"  1. 为什么两个策略的成功率差 20 个点、正好等于撞人率？因为它们的"
              f"唯一分歧就是行人：DWA 的候选轨迹里只有墙，人不在它的碰撞检测里，"
              f"于是照直开过去；环境记账时才判 collision。所以「撞了人」这一条"
              f"在 DWA 的第一人称里根本不存在（实测成功 {d_succ:.0%} vs {s_succ:.0%}）。")
        print(f"  2. 5 张图里 1 张撞人，这个 20% 能推广吗？不能：n=5 时 1/5 的 95% 区间"
              f"是 3.6%–62.4%，0/5 是 0%–43.4%，两个区间是重叠的。它的价值不在"
              f"「统计显著」，在「机制显形」——换成 20 张图，这个差会稳定下来。")
        print(f"  3. 为什么平均用时要一并打印？因为「快」有两种：绕过去快，或者"
              f"直接撞过去快。没有撞人率对照，用时这个数会被读反（实测 DWA "
              f"{dwa.mean_time:.1f} s，SocialDWA {soc.mean_time:.1f} s）。")
        print()
        print(f" [{'PASS' if ok else 'FAIL'}] 判据：{SCENARIO} 上 DWA 撞人 "
              f"{d_ped:.1%}（{int(round(d_ped * dwa.n))}/{dwa.n}）> 0，"
              f"SocialDWA 撞人 {s_ped:.1%}（{int(round(s_ped * soc.n))}/{soc.n}）= 0")
        return 0 if ok else 1

    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        print(" 提示：compare 就是两行循环；table_rows 里的「个数」来自 "
              "report.counts()，别从 rate 反乘（5 张图反乘会得到 1.0000000000000002）。")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
