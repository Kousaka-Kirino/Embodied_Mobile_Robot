"""==============================================================================
阶段 10 · 作业 1：亲手把 Wilson 区间写出来（★☆☆）

目标
    不许 import stage10_eval.stats，自己实现两个区间：
        wilson_interval()   —— 本阶段主用的那个
        wald_interval()     —— 正态近似，反面教材
    然后在 0/10、10/10、5/10、9/12 四个点上并排比较，看 Wald 在端点怎样退化。

原理
    正态近似（Wald）把 p̂ 当成已知，方差直接代入 p̂：
        p̂ ± z·√( p̂(1−p̂) / n )
    Wilson 反过来问「哪些真实比例 p 会让观测到 k/n 不算离谱」：
        |p̂ − p| / √( p(1−p)/n ) ≤ z
    平方整理成一元二次方程，解出两根，等价地写成：
        denom  = 1 + z²/n
        center = (p̂ + z²/(2n)) / denom
        half   = z·√( p̂(1−p̂)/n + z²/(4n²) ) / denom
        区间   = [max(0, center−half), min(1, center+half)]
    注意 half 里那一项 z²/(4n²)：它保证 k=0 时 half 不为 0。

运行
    python stage10_eval/homework/hw1_wilson_by_hand.py

产出
    终端 1) 四个点、两种区间的对照表（百分比，带宽度）
         2) 0/10 与 5/10 的中间量展开（denom / center / half）
         3) 三行 SELF CHECK，最后一行 [PASS] 才算做完
=============================================================================="""

from __future__ import annotations

import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]  # homework 是两级
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stage0_env import config as C  # noqa: E402

# ==== 1. 常量 ====

#: 对照的四个观测点：(成功数, 总数)
CASES: tuple[tuple[int, int], ...] = ((0, 10), (10, 10), (5, 10), (9, 12))

#: 要展开中间量的两个点：一个贴边（0/10），一个在中间（5/10）
HAND_CASES: tuple[tuple[int, int], ...] = ((0, 10), (5, 10))

#: 报告里 9/12 的 Wilson 区间（stage10_eval/outputs/stage10_report.txt 第 9 项）
REPORT_9_12: tuple[float, float] = (0.4677, 0.9111)


# ==== 2. 待实现 ====


def wald_interval(k: int, n: int, *, z: float = C.WILSON_Z) -> tuple[float, float]:
    """正态近似区间 p̂ ± z·√(p̂(1−p̂)/n)，端点裁到 [0, 1]。

    要求
    ----
    - k、n 都是整数，0 ≤ k ≤ n；n ≤ 0 或 k 越界时 raise ValueError。
    - 方差用 p̂ = k/n 代入，这里**不要**加任何修正（这正是它坏掉的原因）。
    - 记得裁端点：k=0 时算出来是 (-0.0, 0.0)，返回 (0.0, 0.0)。

    返回
    ----
    (lo, hi)，都是 0–1 的浮点。
    """
    if n <= 0:
        raise ValueError("n 必须 > 0")
    if not 0 <= k <= n:
        raise ValueError(f"k={k} 不在 [0, {n}] 内")
    p = k / n
    half = z * math.sqrt(p * (1.0 - p) / n)
    return (max(0.0, p - half), min(1.0, p + half))


def wilson_parts(
    k: int, n: int, *, z: float = C.WILSON_Z
) -> tuple[float, float, float]:
    """把 Wilson 的三个中间量单独拆出来，给「手算展开」用。

    要求
    ----
    - 返回 (denom, center, half)，三个都是未裁剪的原始值。
    - denom 必须写成 1 + z²/n 的形式，别提前化简——报告里要展示这个数。
    - 0/10 时 center 和 half 必须相等（这是反解出的左根正好落在 0 的原因）。

    返回
    ----
    (denom, center, half)
    """
    if n <= 0:
        raise ValueError("n 必须 > 0")
    if not 0 <= k <= n:
        raise ValueError(f"k={k} 不在 [0, {n}] 内")
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(max(p * (1.0 - p) / n + z * z / (4.0 * n * n), 0.0)) / denom
    return (denom, center, half)


def wilson_interval(k: int, n: int, *, z: float = C.WILSON_Z) -> tuple[float, float]:
    """Wilson 区间，用 wilson_parts() 的三个量组装。

    要求
    ----
    - 返回 [max(0, center−half), min(1, center+half)]。
    - 不要重复抄一遍公式，直接调 wilson_parts()；这一题要练的是「拆得开」。
    """
    _, center, half = wilson_parts(k, n, z=z)
    return (max(0.0, center - half), min(1.0, center + half))


def width(interval: tuple[float, float]) -> float:
    """区间宽度（比例，不是百分点）。"""
    lo, hi = interval
    return float(hi - lo)


def interval_text(interval: tuple[float, float], digits: int = 2) -> str:
    """把区间格式化成 "[ 0.00, 27.75]" 这样的百分比文本（含方括号）。"""
    lo, hi = interval
    return f"[{lo * 100:>5.{digits}f}, {hi * 100:>5.{digits}f}]"


# ==== 3. 主流程 ====


def main() -> int:
    print("=" * C.LINE_WIDTH)
    print(" 阶段 10 · 作业 1：Wilson 区间手写版 vs 正态近似")
    print("=" * C.LINE_WIDTH)

    try:
        print()
        print(f" {'k/n':>8}{'比例':>7}  {'Wald 95%':^18}{'Wilson 95%':^18}{'宽度(pt)':>9}")
        print(" " + "-" * (C.LINE_WIDTH - 2))
        for k, n in CASES:
            wald = wald_interval(k, n)
            wil = wilson_interval(k, n)
            print(
                f" {k:>2}/{n:<5}{k / n * 100:6.1f}%  "
                f"{interval_text(wald):<18}{interval_text(wil):<18}"
                f"{width(wil) * 100:9.1f}"
            )

        print()
        print(" 中间量展开（Wilson 为什么贴边也不塌）")
        print(" " + "-" * (C.LINE_WIDTH - 2))
        for k, n in HAND_CASES:
            denom, center, half = wilson_parts(k, n)
            print(f" {k}/{n}: denom={denom:.5f}  center={center:.5f}  half={half:.5f}")
            print(
                f"        → [{center - half:+.5f}, {center + half:+.5f}]"
                f"  裁端点后 {interval_text(wilson_interval(k, n))}"
            )

        print()
        wald0 = width(wald_interval(0, 10))
        wald10 = width(wald_interval(10, 10))
        print(f" 对照：Wald 在 0/10 的宽度 = {wald0 * 100:.1f} pt，"
              f"在 10/10 的宽度 = {wald10 * 100:.1f} pt")
        print(" 两个都是 0 —— 这就是它不能用的原因（全胜/全败时宣称零误差）")

        # ---- SELF CHECK（答案写在这里，别只写「是」） ----
        print()
        print(" SELF CHECK（答案写在这里，别只写「是」）")
        print(" " + "-" * (C.LINE_WIDTH - 2))

        lo0, hi0 = wilson_interval(0, 10)
        print(f" 1) 0/10 的 Wilson 上界 = {hi0 * 100:.2f}%，Wald 宽度 = "
              f"{wald0 * 100:.2f} pt。为什么两者不能同时成立？")

        lo5, hi5 = wilson_interval(5, 10)
        print(f" 2) 5/10 的 lo+hi = {lo5 * 100:.2f}% + {hi5 * 100:.2f}% = "
              f"{(lo5 + hi5) * 100:.2f}%，这说明区间关于什么对称？")

        lo9, hi9 = wilson_interval(9, 12)
        print(f" 3) 9/12 的 Wilson = {interval_text((lo9, hi9))}，宽度 "
              f"{width((lo9, hi9)) * 100:.1f} pt；比 0/10 的 "
              f"{width((lo0, hi0)) * 100:.1f} pt 宽多少？")

        ok1 = abs(hi0 - 0.2775) < 1e-3
        ok2 = abs(lo5 + hi5 - 1.0) < 1e-9
        ok3 = abs(lo9 - REPORT_9_12[0]) < 1e-3 and abs(hi9 - REPORT_9_12[1]) < 1e-3
        ok = ok1 and ok2 and ok3
        print()
        print(
            f" [{'PASS' if ok else 'FAIL'}] 判据：0/10 上界 ≈ 27.75%"
            f"（差 {abs(hi0 - 0.2775) * 100:.3f} pt）、5/10 关于 0.5 对称"
            f"（|lo+hi−1|={abs(lo5 + hi5 - 1.0):.2e}）、9/12 落在 [46.77, 91.11]"
            f"（差 {max(abs(lo9 - REPORT_9_12[0]), abs(hi9 - REPORT_9_12[1])) * 100:.2f} pt）"
        )
        return 0 if ok else 1
    except NotImplementedError as exc:  # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        print(" 提示：先写 wald_interval()，再写 wilson_parts()，最后用 parts 拼出区间。")
        print("       卡住时看 stage10_eval/homework/HW10_提示.md 第 1 题。")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
