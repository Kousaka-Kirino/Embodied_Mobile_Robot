"""
统计工具：把一个「成功率」变成「成功率 ± 区间」
================================================

为什么需要这一层
----------------
阶段 5–9 里我们一直用「成功 12/12」这种说法。12 次全成功看起来很稳，但它
的 95% 置信下界只有 0.76（Wilson）；而「50 张图里成功 45 张」的下界是 0.79。
两个数字看起来差不多，实际差了 3 个百分点——**不算区间就没法比较**。

这一模块只做四件事，全部与「配对」有关：

1. :func:`wilson_interval` —— 比例的置信区间。二项分布的 Wald 区间在
   p 接近 0/1 时会给出负的下界，Wilson 不会，n 小的时候也更保守。
2. :func:`bootstrap_mean_ci` —— 任意统计量（这里是均值）的 bootstrap 区间。
   用于「平均到达时间」「SPL」这类不是比例的指标。
3. :func:`bootstrap_diff_ci` —— **配对**差值。同一个地图种子下 A 成功、B 失败，
   这两条记录不独立，必须按种了对齐后再重采样，否则区间会偏窄。
4. :func:`mcnemar` —— 两个策略在同一批地图上的「谁成功谁失败」2×2 表检验。
   零假设是「两者成功率相同」，用精确二项检验（不是卡方近似，样本小的时候
   近似会高估显著性）。

一个容易犯的错误
----------------
把「20 张图上成功 4 张」和「200 张图上成功 40 张」当成同一个 20%。前者
的 95% 区间是 [8%, 42%]，后者是 [30%, 51%] —— 区间宽度差 3 倍。所以本项目
所有表格都必须带 n 与区间，不允许只写一个百分数。

跑法::

    python -m stage10_eval.stats --demo
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from stage0_env.config import BOOTSTRAP_ALPHA, N_BOOTSTRAP, STAT_CHECK_TOL, WILSON_Z

ROOT_TOL = STAT_CHECK_TOL


# ==== 1. 比例区间 ==========================================================


def wilson_interval(k: int, n: int, *, z: float = WILSON_Z) -> tuple[float, float]:
    """``k/n`` 的 Wilson 得分区间。``n<=0`` 返回 ``(nan, nan)``。"""
    if n <= 0:
        return (float("nan"), float("nan"))
    if k < 0 or k > n:
        raise ValueError(f"k 必须在 [0, n] 里，收到 k={k}、n={n}")
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(max(p * (1.0 - p) / n + z * z / (4.0 * n * n), 0.0)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def rate_text(k: int, n: int, *, digits: int = 3) -> str:
    """``0.45 [0.32, 0.59] (n=50)`` 这种一行字，表格里直接用。"""
    lo, hi = wilson_interval(k, n)
    if n <= 0:
        return "n/a"
    return f"{k / n:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}] (n={n})"


# ==== 2. Bootstrap 区间 ====================================================


def bootstrap_mean_ci(
    values: Sequence[float] | np.ndarray,
    *,
    n_boot: int = N_BOOTSTRAP,
    alpha: float = BOOTSTRAP_ALPHA,
    seed: int = 0,
) -> tuple[float, float, float]:
    """均值的百分位 bootstrap 区间，返回 ``(low, high, mean)``。"""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return (float("nan"), float("nan"), float("nan"))
    if arr.size == 1:
        v = float(arr[0])
        return (v, v, v)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return (lo, hi, float(arr.mean()))


def bootstrap_diff_ci(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
    *,
    n_boot: int = N_BOOTSTRAP,
    alpha: float = BOOTSTRAP_ALPHA,
    seed: int = 0,
) -> tuple[float, float, float]:
    """**配对**差 ``mean(a − b)`` 的区间。

    调用方负责让 ``a[i]`` 与 ``b[i]`` 是同一张地图。这里不检查配对，因为
    「同一张图跑两次」在本项目里由调用方保证（种子对齐）。
    """
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    if va.shape != vb.shape:
        raise ValueError(f"配对差要求等长，收到 {va.shape} 与 {vb.shape}")
    d = va - vb
    lo, hi, mean = bootstrap_mean_ci(d, n_boot=n_boot, alpha=alpha, seed=seed)
    return (lo, hi, mean)


def paired_diff_text(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
    *,
    seed: int = 0,
) -> str:
    lo, hi, mean = bootstrap_diff_ci(a, b, seed=seed)
    sign = "显著" if (lo > 0 and hi > 0) or (lo < 0 and hi < 0) else "不显著"
    return f"{mean:+.3f} [{lo:+.3f}, {hi:+.3f}]（{sign}）"


# ==== 3. McNemar 精确检验 ==================================================


def _binom_two_sided(k: int, n: int, p: float = 0.5) -> float:
    """精确二项检验的双侧 p 值（n 一般不大，直接求和）。"""
    if n == 0:
        return 1.0
    log_pmf = [
        math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
        + i * math.log(p) + (n - i) * math.log(1.0 - p)
        for i in range(n + 1)
    ]
    pmf = np.exp(np.asarray(log_pmf, dtype=np.float64))
    obs = min(k, n - k)
    tail = float(pmf[pmf <= pmf[obs] + 1e-12].sum())
    return min(1.0, tail)


def mcnemar(
    b: int,
    c: int,
    *,
    exact: bool = True,
) -> tuple[float, float]:
    """McNemar 检验：``b`` = A 成功 B 失败，``c`` = A 失败 B 成功。

    精确版用二项检验（``b+c`` 个「不一致对」里 ``b`` 个偏向 A）；连续校正
    卡方版在 ``exact=False`` 时返回 ``((|b-c|-1)^2 / (b+c), p)``。

    方向说明（原先这里写反了）：**带 Yates 校正**的卡方在小样本下比精确检验
    **更保守**（9:1 时 p=0.0269 vs 精确 0.0215）；只有**不校正**的
    ``(|b-c|)^2/(b+c)`` 才会偏乐观（9:1 时 p=0.0114）。所以默认 ``exact=True``，
    卡方版只用来演示「同一数据不同近似会给出不同 p」。
    """
    if b < 0 or c < 0:
        raise ValueError("b/c 不能为负")
    n = b + c
    if n == 0:
        return (0.0, 1.0)
    if exact:
        p = _binom_two_sided(b, n)
        return (float(b), p)
    stat = (abs(b - c) - 1.0) ** 2 / n
    # 自由度 1 的卡方尾概率：p = erfc(sqrt(stat/2))
    p = math.erfc(math.sqrt(max(stat, 0.0) / 2.0))
    return (float(stat), float(p))


# ==== 4. 结果容器 ==========================================================


@dataclass(frozen=True)
class Rate:
    """一个「k/n」及其区间。"""

    k: int
    n: int

    @property
    def p(self) -> float:
        return self.k / self.n if self.n > 0 else float("nan")

    @property
    def interval(self) -> tuple[float, float]:
        return wilson_interval(self.k, self.n)

    def text(self) -> str:
        lo, hi = self.interval
        return f"{self.p * 100:5.1f}% [{lo * 100:5.1f}, {hi * 100:5.1f}] (n={self.n})"


# ==== 5. 自检 ==============================================================


def _selftest() -> int:
    print("=" * 78)
    print("统计工具自检")
    print("=" * 78)

    fails = 0

    def check(name: str, ok: bool, detail: str) -> None:
        nonlocal fails
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
        print(f"        {detail}")
        if not ok:
            fails += 1

    lo, hi = wilson_interval(12, 12)
    check(
        "Wilson：12/12 的下界明显低于 1",
        0.70 < lo < 0.80 and hi == 1.0,
        f"12/12 → [{lo:.4f}, {hi:.4f}]（这正是「12 次全过」不等于 100% 的意思）",
    )
    lo, hi = wilson_interval(45, 50)
    check("Wilson：45/50", 0.75 < lo < 0.82 and 0.93 < hi < 0.98, f"45/50 → [{lo:.4f}, {hi:.4f}]")
    lo1, hi1 = wilson_interval(4, 20)
    lo2, hi2 = wilson_interval(40, 200)
    check(
        "Wilson：同样的 20%，样本少时区间更宽",
        (hi1 - lo1) > 2.5 * (hi2 - lo2),
        f"4/20 宽 {hi1 - lo1:.3f}，40/200 宽 {hi2 - lo2:.3f}，比值 {(hi1 - lo1) / (hi2 - lo2):.2f}",
    )

    rng = np.random.default_rng(0)
    vals = rng.normal(20.0, 3.0, size=200)
    lo, hi, mean = bootstrap_mean_ci(vals, n_boot=2000, seed=0)
    check(
        "Bootstrap：均值的 95% 区间覆盖真值 20 且不太宽",
        lo < 20.0 < hi and (hi - lo) < 2.0,
        f"均值 {mean:.3f}，区间 [{lo:.3f}, {hi:.3f}]，宽 {hi - lo:.3f}（真值 20）",
    )

    a = np.array([1] * 10 + [0] * 10, dtype=float)
    b = np.array([1] * 12 + [0] * 8, dtype=float)
    lo, hi, mean = bootstrap_diff_ci(a, b, seed=0)
    check(
        "配对差：A 比 B 少成功 2/20",
        abs(mean + 0.1) < 1e-12 and lo < 0.0 <= hi,
        f"差 {mean:+.3f}，区间 [{lo:+.3f}, {hi:+.3f}]：上界正好落在 0（20 张图差 2 张，"
        "按比例算不显著，这正是「不能只看点估计」的例子）",
    )

    stat, p = mcnemar(9, 1)
    check("McNemar：9 比 1 显著", p < 0.05, f"b=9, c=1 → p={p:.5f}")
    stat, p = mcnemar(6, 5)
    check("McNemar：6 比 5 不显著", p > 0.5, f"b=6, c=5 → p={p:.5f}")
    stat, p = mcnemar(0, 0)
    check("McNemar：没有不一致对时 p=1", p == 1.0, f"b=c=0 → p={p:.5f}")
    stat, p_approx = mcnemar(9, 1, exact=False)
    check(
        "McNemar：精确与卡方近似量级一致",
        abs(p_approx - mcnemar(9, 1)[1]) < 0.1,
        f"精确 {mcnemar(9, 1)[1]:.5f} vs 卡方 {p_approx:.5f}（小样本时卡方偏乐观）",
    )

    r = Rate(45, 50)
    check("Rate：文本带 n 与区间", "n=50" in r.text() and "[" in r.text(), r.text())

    print("-" * 78)
    print(f"总计 9 项，失败 {fails} 项")
    return 0 if fails == 0 else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="阶段 10：统计工具")
    ap.add_argument("--demo", action="store_true", help="跑自检")
    args = ap.parse_args(argv)
    if args.demo:
        return _selftest()
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
