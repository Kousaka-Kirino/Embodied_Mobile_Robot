"""
============================================================================
阶段 7 · 作业 6：从 12 个 checkpoint 里挑冠军，你挑到的是策略还是噪声？
============================================================================
目标
----
v8 训了 1.2M 步，每 100k 存一个 checkpoint。`runs/v8_sweep.json` 是它们在
30 张 easy 验证图上的成绩：

    100k 50.0%  200k 60.0%  300k 56.7%  400k 50.0%  500k 70.0%
    600k 66.7%  700k 60.0%  800k 60.0%  900k 46.7%  1.0M 60.0%
    1.1M 53.3%  1.2M 53.3%

看起来 500k 是明确的冠军。但这道题要你算两件事：

1. **Wilson 区间有多宽。** 30 张图、70% 成功率，95% 区间大约是
   [52%, 83%]——宽 31 个百分点。相邻 checkpoint 的差距（70% vs 66.7%）
   只有 1 张图，完全在噪声里。
2. **「取最大值」本身有偏。** 如果 12 个 checkpoint 的真实水平全是 50%，
   每个都在 30 张图上估一次，取最大值，期望会得到约 65%。
   这叫选择偏差（selection bias）——你挑的不是最好的策略，
   是「运气最好的那次测量」。

最后你会看到：500k 在 30 张 val 上是 70%，在 20 张**留出** test 图上只有
40%。这不是说「别选 checkpoint」，而是说「选完必须用没参与选择的图报数」。

运行
----
    python stage7_ppo/homework/hw6_checkpoint_select.py

产出
----
    终端：
      1) 12 行表：步数、k/n、成功率、Wilson 区间、区间宽度、SPL
      2) 按 (成功率, 下界) 排序的冠军 + 与亚军的差距
      3) 选择偏差模拟：12 个真·50% 的候选，取最大值的分布
      4) [PASS]/[FAIL] 判据

提示
----
- Wilson 区间自己实现，别 import 阶段 10 的 ``stats.py``：
  按课程顺序，你现在还没学到那里。
- 公式（z=1.96）：
  ``center = (p + z²/(2n)) / (1 + z²/n)``
  ``half = z·sqrt(p(1−p)/n + z²/(4n²)) / (1 + z²/n)``
- 模拟用 ``np.random.default_rng(0)``，固定种子才能复现。
- ``v8_sweep.json`` 里有一行 ``steps="easy"`` 的脏数据（扫描脚本把模型
  文件名当成了步数）；读的时候必须过滤掉，否则排序会崩。
============================================================================
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]   # homework 是两级
sys.path.insert(0, str(ROOT))

import numpy as np

#: checkpoint 扫描结果。
SWEEP_PATH = ROOT / "runs" / "v8_sweep.json"

#: 每个 checkpoint 在多少张验证图上评测。
N_MAPS = 30

#: 95% 正态分位。不要为了「更准」改成 1.0，那会变成 68% 区间。
Z = 1.959963984540054


# ============================================================================
# 1. Wilson 区间
# ============================================================================
def wilson_interval(k: int, n: int, *, z: float = Z) -> tuple[float, float]:
    """``k/n`` 的 Wilson 得分区间，返回 ``(下界, 上界)``，都夹在 ``[0,1]``。

    要求
    ----
    - ``n <= 0`` 返回 ``(nan, nan)``；
    - ``k`` 不在 ``[0, n]`` 时抛 ``ValueError``；
    - 中心与半宽：
      ``denom = 1 + z²/n``
      ``center = (p + z²/(2n)) / denom``
      ``half = z·sqrt(p(1−p)/n + z²/(4n²)) / denom``
    - 返回 ``(max(0, center−half), min(1, center+half))``。

    提示：``p = k/n`` 用 float 算；不要先四舍五入成功率再代公式。
    """
    raise NotImplementedError("请先实现 wilson_interval()")


# ============================================================================
# 2. 读扫描结果
# ============================================================================
def load_sweep(
    path: pathlib.Path = SWEEP_PATH,
    *,
    n_maps: int = N_MAPS,
) -> list[dict[str, float]]:
    """读 ``v8_sweep.json``，返回干净的 checkpoint 记录。

    要求
    ----
    - 文件是一个 list，每项至少有 ``steps``、``success``、``spl``、``t``；
    - **只保留** ``steps`` 能转成整数的项（过滤 ``"easy"`` 这行脏数据）；
    - 把 ``success`` 换算成计数 ``k = round(success · n_maps)``；
    - 返回按 ``steps`` 升序的列表，每项含
      ``steps``、``success``、``k``、``n``、``spl``、``t``；
    - 文件不存在时抛 ``FileNotFoundError``。

    提示：``str(item.get("steps", "")).strip().isdigit()`` 是最省事的过滤；
    但如果以后步数写成 ``"500000.0"``，这个判断会漏——那时改用 try/float。
    """
    raise NotImplementedError("请先实现 load_sweep()")


def rank_by_lower_bound(rows: list[dict[str, float]]) -> list[dict[str, float]]:
    """给每行补上 ``lo`` / ``hi`` / ``width``，并按 (成功率, 下界) 降序排。

    要求
    ----
    - 对每个 ``row`` 调 ``wilson_interval(int(row["k"]), int(row["n"]))``；
    - 补三个键：``lo``、``hi``、``width = hi − lo``；
    - 排序键：先 ``success`` 降序，再 ``lo`` 降序，最后 ``steps`` 升序
      （完全并列时让早的 checkpoint 排前面）；
    - 返回新列表，不要原地改输入。

    提示：``sorted`` 的 key 里用负号实现降序，比 ``reverse=True`` 好组合。
    """
    raise NotImplementedError("请先实现 rank_by_lower_bound()")


# ============================================================================
# 3. 选择偏差模拟
# ============================================================================
def selection_bias_demo(
    *,
    n_candidates: int = 12,
    n_maps: int = N_MAPS,
    trials: int = 20_000,
    true_rate: float = 0.5,
    seed: int = 0,
) -> dict[str, float]:
    """模拟「12 个真·50% 的候选，各测 30 张图，取最大值」。

    要求
    ----
    - ``rng = np.random.default_rng(seed)``；
    - 每次 trial 抽 ``n_candidates × n_maps`` 个 Bernoulli(true_rate)，
      reshape 成 ``(n_candidates, n_maps)``，按行求成功率，取最大值；
    - 返回 ``{"mean_max", "p50_max", "p90_max", "n_candidates",
      "n_maps", "true_rate"}``；
    - 用 ``trials`` 次的经验分布，不要解析近似。

    提示：``rng.random((n_candidates, n_maps)) < true_rate`` 就是 Bernoulli；
    ``.mean(axis=1).max()`` 一次拿到「本次 trial 的冠军成绩」。
    跑 2 万次大约 0.1 秒。
    """
    raise NotImplementedError("请先实现 selection_bias_demo()")


# ============================================================================
# 4. 主流程
# ============================================================================
def main() -> int:
    print("=" * 78)
    print(" 作业 6：checkpoint 选择 —— 70% 的冠军，有多少是噪声")
    print("=" * 78)
    print(f" 数据：{SWEEP_PATH}；每个 checkpoint {N_MAPS} 张 easy 验证图；"
          f"Wilson z={Z:.4f}")

    try:
        rows = load_sweep()
        ranked = rank_by_lower_bound(rows)
        sim = selection_bias_demo()
    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        return 1

    print()
    print(f" {'步数':>9}{'k/n':>10}{'成功率':>9}{'Wilson 95%':>20}"
          f"{'宽度':>8}{'SPL':>8}")
    print(" " + "-" * 66)
    for row in ranked:
        interval = f"[{row['lo']:.3f}, {row['hi']:.3f}]"
        print(f" {int(row['steps']):>9}{int(row['k']):>5}/{int(row['n']):<4}"
              f"{row['success']:>9.3f}{interval:>20}"
              f"{row['width']:>8.3f}{row['spl']:>8.3f}")

    best = ranked[0]
    runner = ranked[1]
    print()
    print(f" 冠军：{int(best['steps']) // 1000}k，"
          f"{int(best['k'])}/{int(best['n'])} = {best['success']:.1%}，"
          f"Wilson [{best['lo']:.3f}, {best['hi']:.3f}]")
    print(f" 亚军：{int(runner['steps']) // 1000}k，"
          f"{int(runner['k'])}/{int(runner['n'])} = {runner['success']:.1%}，"
          f"Wilson [{runner['lo']:.3f}, {runner['hi']:.3f}]")
    print(f" 两者只差 {int(best['k']) - int(runner['k'])} 张图；"
          f"区间宽度 {best['width']:.3f}，是差距 "
          f"{best['success'] - runner['success']:.3f} 的 "
          f"{best['width'] / max(best['success'] - runner['success'], 1e-9):.1f} 倍。")

    print()
    print(f" 选择偏差模拟：{int(sim['n_candidates'])} 个候选，真实成功率都是 "
          f"{sim['true_rate']:.0%}，各测 {int(sim['n_maps'])} 张图，取最大值")
    print(f"   {int(sim['n_candidates'])} 次测量的期望冠军成绩："
          f"{sim['mean_max']:.3f}（中位 {sim['p50_max']:.3f}，"
          f"90 分位 {sim['p90_max']:.3f}）")
    print(f"   也就是说，即使所有 checkpoint 一样好，你也会「测出」一个 "
          f"{sim['mean_max']:.0%} 的冠军。")

    print()
    print(" 1. 为什么「选最好 checkpoint」会引入选择偏差")
    print("    每个 checkpoint 的成绩都是 30 张图上的**带噪估计**；")
    print("    取 12 个估计的最大值，等于同时取了「策略好」和「这次抽样走运」。")
    print("    估计噪声越大（图越少）、候选越多，偏差越大。")

    print()
    print(" 2. 正确的做法")
    print("    ① 用**没参与选择**的留出集报最终数字，并给 Wilson 区间；")
    print("    ② 先按「下界」排序，而不是按点估计——下界高的 checkpoint")
    print("       至少说明「差也差不到哪去」；")
    print("    ③ 候选不要太多；12 个已经能把 50% 吹到 65%，")
    print("       如果每 20k 存一个（61 个），冠军会接近 80%。")

    print()
    print(" 3. 本仓库的真实结果（不是模拟）")
    print("    500k 在 30 张 val 上是 70.0%（21/30），")
    print("    在 20 张没参与选择的 test 图上只有 40.0%（8/20），")
    print("    而 1.2M 的最后一版在 test 上是 45.0%（9/20）。")
    print("    点估计差 5 个点、只差 1 张图，但「70%」这个数不能直接对外报。")

    ok = (
        len(rows) == 12
        and int(best["steps"]) == 500_000
        and int(best["k"]) == 21
        and abs(best["lo"] - 0.5212) < 0.001
        and 0.62 <= sim["mean_max"] <= 0.68
        and runner["width"] > 0.30
    )

    print()
    print(" SELF CHECK（答案写在这里，别只写「是」）")
    print("  1. 30 张图、70% 成功率的 Wilson 区间为什么这么宽？n 要多大才能窄一半？")
    print("  2. 「12 个真·50% 的冠军期望 65%」和「500k 测出 70%」是同一回事吗？")
    print("  3. 如果只能看 30 张图，你会怎么在 500k 和 1.2M 之间选？")
    print()
    print(f" [{'PASS' if ok else 'FAIL'}] 判据：12 个 checkpoint；冠军 500k（21/30，"
          f"下界≈0.521）；模拟冠军均值∈[0.62, 0.68]；亚军区间宽>0.30")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
