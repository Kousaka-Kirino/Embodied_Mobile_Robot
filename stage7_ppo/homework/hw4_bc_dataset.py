"""
============================================================================
阶段 7 · 作业 4：行为克隆的示范数据，藏着两个会咬人的分布
============================================================================
目标
----
``runs/bc_demos.npz`` 里有 60,000 条 ``(obs, act)``：DWA 老师跑的，
状态是 123 维观测，动作是 [−1,1] 的 ``(v, ω)``。训练 BC 之前，
先花五分钟看清这两个动作分布：

1. **速度不是连续的，是「84% 打满 + 16% 长尾」。** DWA 在空旷走廊里把
   ``v`` 打满 +1；剩下 15.7% 散在整条区间上，其中 8.8% 为负、0.7% 恰好
   −1（倒挡）。所以「平均速度 0.83」这个数字没有意义，它只是把
   「大部分时间全速」平均出来的假连续。
2. **速度和角速度的线性相关几乎是 0。** 但这不是「转弯不减速」：
   按 ``|ω|`` 分桶后，急转弯（|ω|≥0.8）的平均 ``v`` 从 0.83 掉到 0.64。
   线性相关系数被那 16% 的长尾（含倒挡）抹平了。

这道题就是让你把这两个结论从数据里算出来，而不是从教程里抄。

数据
----
    runs/bc_demos.npz   obs (60000, 123) float32；act (60000, 2) float32
    动作是归一化值：v_norm = 2·v/V_MAX − 1，ω_norm = ω/W_MAX

运行
----
    python stage7_ppo/homework/hw4_bc_dataset.py

产出
----
    终端：
      1) 动作的均值/标准差/分位数/饱和比例
      2) Pearson 相关、按 |ω| 分桶的条件均值
      3) 物理解释 + [PASS]/[FAIL] 判据

提示
----
- ``np.corrcoef(v, w)[0, 1]`` 是 Pearson 相关；它对倒挡这种离群簇很敏感。
- 分位数用 ``np.percentile``，别自己排序。
- 物理速度换算：``v = (v_norm + 1) / 2 * V_MAX``，
  ``ω = w_norm * W_MAX``；常量从 ``stage0_env.config`` 拿。
- 判据里的数字来自本仓库的真实数据，允许 1e-3 的误差。
============================================================================
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]   # homework 是两级
sys.path.insert(0, str(ROOT))

import numpy as np

from stage0_env.config import OBS_DIM, V_MAX, W_MAX
from stage7_ppo.imitation import DEMO_PATH

#: 认为「打满」的阈值：归一化动作 > 0.9 或 < −0.9。
SAT = 0.9

#: 角速度分桶的下界（归一化 |ω|）。
TURN_EDGES: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8)


# ============================================================================
# 1. 读数据
# ============================================================================
def load_demos(path: pathlib.Path = DEMO_PATH) -> tuple[np.ndarray, np.ndarray]:
    """读 ``bc_demos.npz``，返回 ``(obs, act)``，都是 float64。

    要求
    ----
    - 用 ``np.load(path)``，取 ``obs`` 与 ``act`` 两个键；
    - 转成 ``float64``（后面要算统计量，float32 的舍入会污染分位数）；
    - 校验：``obs.ndim == 2``、``obs.shape[1] == OBS_DIM``、``act.shape == (n, 2)``；
    - 不满足就抛 ``ValueError``，消息里带上实际形状。

    提示：``np.load`` 返回的是 ``NpzFile``，用完可以 ``close()``；
    这里数据小，不关也不影响，但养成习惯。
    """
    raise NotImplementedError("请先实现 load_demos()")


# ============================================================================
# 2. 动作统计
# ============================================================================
def describe_actions(
    actions: np.ndarray,
    *,
    v_max: float = V_MAX,
    w_max: float = W_MAX,
) -> dict[str, float]:
    """算动作分布的汇总统计，返回一个扁平字典。

    要求
    ----
    至少包含这些键（全部 float）：
    - ``n``：样本数；
    - ``mean_v``、``std_v``、``mean_w``、``std_w``；
    - ``q05_v``、``q50_v``、``q95_v``：``v`` 的 5/50/95 分位；
    - ``frac_full_forward``：``v_norm > 0.9`` 的比例；
    - ``frac_reverse``：``v_norm < −0.9`` 的比例；
    - ``frac_negative``：``v_norm < 0`` 的比例（含小幅倒车，不只是倒挡）；
    - ``frac_below_full``：``v_norm ≤ 0.9`` 的比例（没打满前进的「长尾」，
      含 0.87% 的倒挡和 14.8% 的中间段）；
    - ``corr_vw``：``v_norm`` 与 ``w_norm`` 的 Pearson 相关；
    - ``physical_mean_v``：换算成 m/s 后的平均速度；
    - ``physical_mean_abs_w``：换算成 rad/s 后的平均 |ω|。

    提示：``np.corrcoef`` 在某一列方差为 0 时返回 nan，
    这里不会发生，但可以留一个 ``np.isfinite`` 的兜底。
    """
    raise NotImplementedError("请先实现 describe_actions()")


def turn_bins(
    actions: np.ndarray,
    *,
    edges: tuple[float, ...] = TURN_EDGES,
) -> list[tuple[float, int, float, float]]:
    """按 ``|ω_norm| ≥ 阈值`` 分桶，返回每桶的 ``(阈值, 样本数, 平均 v, 平均 |ω|)``。

    要求
    ----
    - 阈值取 ``edges`` 里的每一个；
    - 每个桶是「累计」的：``|ω| ≥ 0.2`` 包含 ``|ω| ≥ 0.8`` 的样本；
    - 样本数为 0 时均值返回 ``nan``，不要抛错；
    - 返回顺序与 ``edges`` 一致。

    提示：累计桶才能看出「转得越急，速度越慢」的趋势；
    互斥桶在 |ω| 的尾巴上只有几十个样本，均值会抖。
    """
    raise NotImplementedError("请先实现 turn_bins()")


# ============================================================================
# 3. 主流程
# ============================================================================
def main() -> int:
    print("=" * 78)
    print(" 作业 4：BC 示范数据的动作分布 —— 84% 打满、8.8% 倒车、转弯减速")
    print("=" * 78)
    print(f" 数据：{DEMO_PATH}")
    print(f" V_MAX={V_MAX:g} m/s  W_MAX={W_MAX:g} rad/s  "
          f"动作归一化：v_norm = 2v/V_MAX − 1，ω_norm = ω/W_MAX")

    try:
        obs, act = load_demos()
        stats = describe_actions(act)
        bins = turn_bins(act)
    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        return 1

    print()
    print(f" 1. 形状：obs {obs.shape}，act {act.shape}，dtype float64（已转）")
    print(f"    样本数 {int(stats['n'])}，"
          f"v_norm 均值 {stats['mean_v']:+.4f}，标准差 {stats['std_v']:.4f}")
    print(f"    v_norm 分位：5% {stats['q05_v']:+.4f}  50% {stats['q50_v']:+.4f}  "
          f"95% {stats['q95_v']:+.4f}")
    print(f"    v_norm > {SAT:g} 的比例 {stats['frac_full_forward']:.4f}；"
          f"v_norm < −{SAT:g} 的比例 {stats['frac_reverse']:.4f}")
    print(f"    v_norm < 0 的比例 {stats['frac_negative']:.4f}；"
          f"v_norm ≤ {SAT:g} 的比例 {stats['frac_below_full']:.4f}")
    print(f"    ω_norm 均值 {stats['mean_w']:+.4f}，标准差 {stats['std_w']:.4f}")

    print()
    print(" 2. 相关与条件均值")
    print(f"    Pearson corr(v_norm, ω_norm) = {stats['corr_vw']:+.4f}")
    print(f"    {'阈值':<12}{'样本数':>8}{'平均 v_norm':>14}{'平均 |ω_norm|':>16}")
    print("    " + "-" * 50)
    for edge, n, mean_v, mean_abs_w in bins:
        print(f"    |ω|≥{edge:<8.1f}{n:>8d}{mean_v:>14.4f}{mean_abs_w:>16.4f}")

    print()
    print(" 3. 换算成物理量")
    print(f"    平均速度 {stats['physical_mean_v']:.4f} m/s（V_MAX 的 "
          f"{stats['physical_mean_v'] / V_MAX * 100:.1f}%）")
    print(f"    平均 |ω| {stats['physical_mean_abs_w']:.4f} rad/s（W_MAX 的 "
          f"{stats['physical_mean_abs_w'] / W_MAX * 100:.1f}%）")

    ok = (
        int(stats["n"]) == 60_000
        and obs.shape == (60_000, 123)
        and abs(stats["mean_v"] - 0.833957) < 1e-3
        and abs(stats["corr_vw"] - (-0.022215)) < 1e-3
        and abs(stats["frac_full_forward"] - 0.843133) < 1e-3
        and abs(stats["frac_reverse"] - 0.008683) < 1e-3
        and abs(stats["frac_below_full"] - 0.156867) < 1e-3
        and bins[-1][2] < 0.70
    )

    print()
    print(" 4. 结论")
    print("    ① 不是「双峰」，是「84.3% 打满 + 15.7% 长尾」：只有 0.87% 的样本")
    print("       恰好 −1，但有 8.8% 为负、整条区间上都有人。BC 学的不是")
    print("       「连续调速」，而是「绝大多数时候全速」这张极其偏的分布。")
    print("    ② 线性相关 −0.022 看起来像「转弯不减速」，但分桶后急转弯")
    print("       （|ω|≥0.8，611 个样本）的平均 v_norm 只有 0.636，比整体")
    print("       0.834 低 0.20。那 15.7% 的长尾把 Pearson 拉平了——")
    print("       先看条件均值，再信相关系数。")
    print("    ③ 倒挡只占 0.87%，却是 DWA 的「脱困」动作：它总和窄缝一起出现。")
    print("       BC 会把「倒车」和「窄缝」的关联一起学走；换个地图，它会在")
    print("       不该倒车的地方挂倒挡——这是 BC 闭环撞墙 60% 的机制之一。")

    print()
    print(" SELF CHECK（答案写在这里，别只写「是」）")
    print("  1. 为什么「平均速度 0.83」不能描述这份数据？这种分布该看哪些量？")
    print("  2. Pearson 相关接近 0，但急转弯明显更慢；这两个事实矛盾吗？")
    print("  3. 倒挡只占 0.87%，为什么仍然值得单独统计？BC 学错它会怎样？")
    print()
    print(f" [{'PASS' if ok else 'FAIL'}] 判据：n=60000、均值 0.83396、"
          f"corr −0.02221、打满 0.84313、倒挡 0.00868、未打满 0.15687、"
          f"|ω|≥0.8 的均值 < 0.70")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
