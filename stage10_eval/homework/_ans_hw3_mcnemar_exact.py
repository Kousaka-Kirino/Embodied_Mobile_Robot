"""==============================================================================
阶段 10 · 作业 3：用二项分布算精确 McNemar（★★☆）

目标
    不调 stage10_eval.stats.mcnemar，自己写：
        binom_two_sided()  —— 双侧精确二项 p 值（零假设 p=1/2）
        mcnemar_exact()    —— 精确 McNemar，只吃 b、c 两个格子
        mcnemar_chi2()     —— 带连续性校正的卡方近似，用来对比偏到哪边
    然后与 scipy.stats.binomtest 逐个对拍。

原理
    配对比较里，同一批地图上的两个策略只贡献两种「不一致对」：
        b = 只有 A 成功的地图数
        c = 只有 B 成功的地图数
    零假设「两者成功率相同」成立时，每一个不一致对偏向 A 还是偏向 B 是抛硬币，
    于是 b ~ Binomial(b + c, 1/2)。双侧 p 值用「点概率法」：把所有概率不大于
    观测点的取值概率加起来。
        P(i) = C(n, i) / 2ⁿ
        p    = Σ { P(i) : P(i) ≤ P(obs) }，其中 obs = min(b, c)
    b=9、c=1 时 obs=1，P(i) ≤ P(1) 的 i 是 0、1、9、10：
        p = (1 + 10 + 10 + 1) / 1024 = 22/1024 = 0.021484375

    卡方近似带连续性校正：
        χ² = (|b − c| − 1)² / (b + c)，p = erfc(√(χ²/2))
    b+c 小时它通常给出**更大**的 p（更保守），这与「卡方偏乐观」的流行说法相反。

运行
    python stage10_eval/homework/hw3_mcnemar_exact.py

产出
    终端 1) 五组 (b, c) 的精确 p、卡方 p、scipy 对拍差值
         2) 9:1 那一组的分子/分母展开（22/1024）
         3) 三行 SELF CHECK，最后一行 [PASS] 才算做完
=============================================================================="""

from __future__ import annotations

import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]  # homework 是两级
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scipy.stats import binomtest  # noqa: E402  （只用来对拍，不能用来算答案）

from stage0_env import config as C  # noqa: E402

# ==== 1. 常量 ====

#: McNemar 零假设下「不一致对偏向 A」的概率
P_NULL: float = 0.5

#: 要对拍的 (b, c) 组合：9:1 是验收里手算过的那组，5:5 是最不显著的那组
CASES: tuple[tuple[int, int], ...] = ((9, 1), (5, 5), (6, 0), (1, 0), (6, 1))

#: 报告里 9:1 的精确 p（22/1024，stage10_report.txt 第 6 项）
REPORT_9_1: float = 22.0 / 1024.0


# ==== 2. 待实现 ====


def binom_two_sided(k: int, n: int, *, p: float = P_NULL) -> float:
    """双侧精确二项检验的 p 值（点概率法）。

    要求
    ----
    - 用 math.comb 直接数「路径条数」（整数），最后才做除法，别用浮点 pmf 比较——
      浮点比较要靠容差，容差本身又是一个错误来源。
    - 只要求 p = 0.5（McNemar 的零假设），因此分母是 2ⁿ。
    - n = 0 时返回 1.0（没有不一致对，什么都不能拒绝）。
    - k 越界、p ≠ 0.5 时 raise ValueError。
    - obs = min(k, n − k)；把所有「条数 ≤ 观测点条数」的条数加起来除以 2ⁿ。

    返回
    ----
    0–1 的浮点。
    """
    if n < 0:
        raise ValueError("n 不能是负数")
    if abs(p - 0.5) > 1e-12:
        raise ValueError("这个作业只算 p = 0.5 的双侧检验")
    if n == 0:
        return 1.0
    if not 0 <= k <= n:
        raise ValueError(f"k={k} 不在 0..{n} 之间")
    counts = [math.comb(n, i) for i in range(n + 1)]
    obs = counts[min(k, n - k)]
    total = sum(cnt for cnt in counts if cnt <= obs)
    return total / 2 ** n


def mcnemar_exact(b: int, c: int) -> tuple[float, float]:
    """精确 McNemar：返回 (b, p)。

    要求
    ----
    - 统计量就取 b（与 stats.py 保持一致），p 由 binom_two_sided(b, b+c) 给出。
    - b + c == 0 时返回 (0.0, 1.0)。
    - b、c 任一为负时 raise ValueError。

    返回
    ----
    (stat, p)
    """
    if b < 0 or c < 0:
        raise ValueError("b、c 不能是负数")
    n = b + c
    if n == 0:
        return (0.0, 1.0)
    return (float(b), binom_two_sided(b, n))


def mcnemar_chi2(b: int, c: int) -> tuple[float, float]:
    """带连续性校正的卡方近似：返回 (χ², p)。

    要求
    ----
    - χ² = (|b − c| − 1)² / (b + c)；b + c == 0 时返回 (0.0, 1.0)。
    - p = math.erfc(math.sqrt(χ² / 2))（自由度为 1 的卡方尾概率）。
    - 注意 (|b−c|−1) 当 b == c 时是 (−1)² = 1，别写成 abs(...-1) 之外的东西。

    返回
    ----
    (chi2, p)
    """
    if b < 0 or c < 0:
        raise ValueError("b、c 不能是负数")
    n = b + c
    if n == 0:
        return (0.0, 1.0)
    chi2 = (abs(b - c) - 1) ** 2 / n
    return (float(chi2), math.erfc(math.sqrt(chi2 / 2.0)))


def pct(p: float) -> str:
    """p 值格式化成 "0.021484" 这种六位小数文本。"""
    return f"{p:.6f}"


# ==== 3. 主流程 ====


def main() -> int:
    print("=" * C.LINE_WIDTH)
    print(" 阶段 10 · 作业 3：精确 McNemar vs 卡方近似 vs scipy 对拍")
    print("=" * C.LINE_WIDTH)

    try:
        print()
        print(f" {'b:c':<8}{'n=b+c':>7}{'精确 p':>12}{'卡方 p':>12}"
              f"{'scipy p':>12}{'|差|':>10}")
        print(" " + "-" * (C.LINE_WIDTH - 2))

        worst = 0.0
        for b, c in CASES:
            _, p_exact = mcnemar_exact(b, c)
            _, p_chi2 = mcnemar_chi2(b, c)
            p_scipy = float(binomtest(min(b, c), b + c, P_NULL).pvalue)
            diff = abs(p_exact - p_scipy)
            worst = max(worst, diff)
            print(
                f" {b}:{c:<6}{b + c:>7}{p_exact:>12.6f}{p_chi2:>12.6f}"
                f"{p_scipy:>12.6f}{diff:>10.2e}"
            )

        print()
        print(" 9:1 的分子分母展开")
        print(" " + "-" * (C.LINE_WIDTH - 2))
        n = 9 + 1
        counts = [math.comb(n, i) for i in range(n + 1)]
        obs = counts[1]
        picked = [i for i, cnt in enumerate(counts) if cnt <= obs]
        print(f" n=10，各取值条数 C(10,i) = {counts}")
        print(f" obs=min(9,1)=1，条数 {obs}；≤ {obs} 的 i = {picked}")
        print(f" p = ({' + '.join(str(counts[i]) for i in picked)}) / 2^10"
              f" = {sum(counts[i] for i in picked)}/{2 ** n}"
              f" = {sum(counts[i] for i in picked) / 2 ** n:.9f}")

        # ---- SELF CHECK（答案写在这里，别只写「是」） ----
        print()
        print(" SELF CHECK（答案写在这里，别只写「是」）")
        print(" " + "-" * (C.LINE_WIDTH - 2))

        _, p91 = mcnemar_exact(9, 1)
        _, p55 = mcnemar_exact(5, 5)
        _, p10 = mcnemar_exact(1, 0)
        print(f" 1) 9:1 的精确 p = {p91:.9f}，是不是等于 22/1024 = "
              f"{REPORT_9_1:.9f}？")
        print(f" 2) 5:5 的 p = {p55:.6f}、1:0 的 p = {p10:.6f}。"
              f"「一成一败」只有 1 个时，p 为什么等于 1？")
        print(f" 3) 五组里精确值与 scipy 的最大差 = {worst:.2e}；"
              f"卡方与精确在同侧还是反侧？")

        _, p91_chi = mcnemar_chi2(9, 1)
        ok1 = abs(p91 - REPORT_9_1) < 1e-12
        ok2 = abs(p55 - 1.0) < 1e-12 and abs(p10 - 1.0) < 1e-12
        ok3 = worst < 1e-12
        ok = ok1 and ok2 and ok3
        print()
        print(
            f" [{'PASS' if ok else 'FAIL'}] 判据：9:1 = {p91:.9f} 与 22/1024 差 "
            f"{abs(p91 - REPORT_9_1):.2e}；5:5 与 1:0 都 = 1（差 "
            f"{max(abs(p55 - 1.0), abs(p10 - 1.0)):.2e}）；对拍最大差 {worst:.2e} < 1e-12；"
            f"卡方 9:1 = {p91_chi:.6f}（更保守，方向别写反）"
        )
        return 0 if ok else 1
    except NotImplementedError as exc:  # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        print(" 提示：先写 binom_two_sided()，用 math.comb 数条数；再包一层 mcnemar_exact()。")
        print("       卡住时看 stage10_eval/homework/HW10_提示.md 第 3 题。")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
