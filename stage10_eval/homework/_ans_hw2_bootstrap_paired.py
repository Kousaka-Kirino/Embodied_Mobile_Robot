"""==============================================================================
阶段 10 · 作业 2：配对 bootstrap —— 为什么必须「先相减，再重采样」（★★☆）

目标
    手写三个函数（不许 import stage10_eval.stats）：
        bootstrap_mean_ci()  —— 对一组数重采样，给均值的百分位区间
        paired_diff()        —— 先逐张地图相减，再对差值重采样
        unpaired_diff()      —— 两边的数据各自独立重采样（错误做法，用来对照）
    在同一份「12 张地图、两个策略」的数据上，量出两种做法差多少。

原理
    区间估计要的是「统计量的抽样分布」。均值没有解析式可用时，就用 bootstrap：
    从样本里有放回地抽 n 个，算一次均值，重复 n_boot 次，取 2.5% 与 97.5% 分位。

    配对数据里，第 i 张地图上的 a[i] 与 b[i] 是相关的（难图两个都慢）。正确做法：
        d[i] = a[i] − b[i]           ← 先相减，把「地图难」减掉
        d 的 bootstrap 区间          ← 只对差值重采样
    错误做法是分别对 a 和 b 重采样再相减：它假设 a[i] 与 b[i] 独立，
    于是把「同一张图的共同波动」当成两次独立的噪声，差值的方差被高估，
    区间变宽——宽到「看起来不显著」，于是错过一个真效应。

运行
    python stage10_eval/homework/hw2_bootstrap_paired.py

产出
    终端 1) 12 张地图的逐张对照（a、b、差值）
         2) 配对区间 vs 不配对区间的宽度和比值
         3) 零方差退化那一组的宽度（提示：不是 0 就错了）
         4) 三行 SELF CHECK，最后一行 [PASS] 才算做完
=============================================================================="""

from __future__ import annotations

import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]  # homework 是两级
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stage0_env import config as C  # noqa: E402

# ==== 1. 常量 ====

#: 地图张数（合成数据，不跑仿真）
N_MAPS: int = 12

#: 合成数据的随机种子；换它会换一组数，SELF CHECK 的判据是范围不是定值
DATA_SEED: int = 2024

#: 策略 A 的平均用时（秒）与「地图难度」的波动
BASE_MEAN: float = 22.0
BASE_SD: float = 3.0

#: 策略 B 比 A 慢多少（真实效应，秒）
TRUE_EFFECT: float = 1.5

#: 同一策略在同一张图上的抖动（秒）
MAP_NOISE: float = 0.40

#: 重采样次数与本轮 seed（固定住，答案才能对账）
N_BOOT: int = 600
BOOT_SEED: int = 7


# ==== 2. 待实现 ====


def bootstrap_mean_ci(
    values: np.ndarray,
    *,
    n_boot: int = N_BOOT,
    alpha: float = C.BOOTSTRAP_ALPHA,
    seed: int = BOOT_SEED,
) -> tuple[float, float, float]:
    """对 values 的均值做百分位 bootstrap，返回 (lo, hi, mean)。

    要求
    ----
    - 用 np.random.default_rng(seed) 建随机源，别用全局 np.random。
    - 一次抽出 (n_boot, size) 的下标矩阵，再按行取均值——不要写 Python for 循环。
    - 返回的 lo / hi 是 np.quantile 的 alpha/2 与 1−alpha/2 分位。
    - size == 1 时直接返回 (v, v, v)；size == 0 时 raise ValueError。
    - mean 就是原始样本的均值（不是重采样均值的均值，虽然两者几乎一样）。

    返回
    ----
    (lo, hi, mean)
    """
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    size = int(arr.size)
    if size == 0:
        raise ValueError("values 里没有有限值")
    mean = float(arr.mean())
    if size == 1:
        return (mean, mean, mean)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, size, (int(n_boot), size))
    means = arr[idx].mean(axis=1)
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return (lo, hi, mean)


def paired_diff(
    a: np.ndarray,
    b: np.ndarray,
    *,
    n_boot: int = N_BOOT,
    alpha: float = C.BOOTSTRAP_ALPHA,
    seed: int = BOOT_SEED,
) -> tuple[float, float, float]:
    """配对差值 b − a 的 bootstrap 区间，返回 (lo, hi, mean)。

    要求
    ----
    - 先 assert 两者等长，否则 raise ValueError（配对的全部意义就在等长）。
    - d = b − a，然后对 d 调 bootstrap_mean_ci()；不要自己再写一遍重采样。
    - 这样得到的区间宽度应该明显小于 unpaired_diff() 的那个。

    返回
    ----
    (lo, hi, mean)
    """
    va = np.asarray(a, dtype=float)
    vb = np.asarray(b, dtype=float)
    if va.shape != vb.shape:
        raise ValueError("配对比较要求 a 与 b 等长")
    return bootstrap_mean_ci(vb - va, n_boot=n_boot, alpha=alpha, seed=seed)


def unpaired_diff(
    a: np.ndarray,
    b: np.ndarray,
    *,
    n_boot: int = N_BOOT,
    alpha: float = C.BOOTSTRAP_ALPHA,
    seed: int = BOOT_SEED,
) -> tuple[float, float, float]:
    """错误做法：a 与 b 各自独立重采样，再相减。

    要求
    ----
    - 分别抽两组下标矩阵（同一个 rng 连着抽即可），各自算均值，再取差。
    - 这一步是**故意写错的**，目的是让配对与不配对的宽度差有数字可比。
    - 不做等长检查（错误做法本来就不关心配对）。

    返回
    ----
    (lo, hi, mean)
    """
    va = np.asarray(a, dtype=float)
    vb = np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    ia = rng.integers(0, va.size, (int(n_boot), va.size))
    ib = rng.integers(0, vb.size, (int(n_boot), vb.size))
    diffs = vb[ib].mean(axis=1) - va[ia].mean(axis=1)
    lo = float(np.quantile(diffs, alpha / 2.0))
    hi = float(np.quantile(diffs, 1.0 - alpha / 2.0))
    return (lo, hi, float(vb.mean() - va.mean()))


def make_data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """合成 12 张地图上的两个策略用时。

    要求
    ----
    - rng = np.random.default_rng(DATA_SEED)。
    - base = rng.normal(BASE_MEAN, BASE_SD, N_MAPS)          ← 地图难度，两个策略共用
    - a = base + rng.normal(0, MAP_NOISE, N_MAPS)            ← 策略 A
    - b = base + TRUE_EFFECT + rng.normal(0, MAP_NOISE, N_MAPS)  ← 策略 B，慢 TRUE_EFFECT
    - 按这个顺序抽随机数，别调换——换顺序会换一组数，答案里的数字就对不上了。

    返回
    ----
    (a, b, base)
    """
    rng = np.random.default_rng(DATA_SEED)
    base = rng.normal(BASE_MEAN, BASE_SD, N_MAPS)
    a = base + rng.normal(0.0, MAP_NOISE, N_MAPS)
    b = base + TRUE_EFFECT + rng.normal(0.0, MAP_NOISE, N_MAPS)
    return (a, b, base)


# ==== 3. 主流程 ====


def main() -> int:
    print("=" * C.LINE_WIDTH)
    print(" 阶段 10 · 作业 2：配对 bootstrap vs 不配对 bootstrap")
    print("=" * C.LINE_WIDTH)

    try:
        a, b, base = make_data()

        print()
        print(f" {'#':>3}{'地图难度(共用)':>16}{'策略A':>9}{'策略B':>9}{'B−A':>9}")
        print(" " + "-" * (C.LINE_WIDTH - 2))
        for i in range(len(a)):
            print(f" {i:>3}{base[i]:>16.2f}{a[i]:>9.2f}{b[i]:>9.2f}{b[i] - a[i]:>9.2f}")

        lo_p, hi_p, mean_p = paired_diff(a, b)
        lo_u, hi_u, mean_u = unpaired_diff(a, b)
        w_p = hi_p - lo_p
        w_u = hi_u - lo_u

        print()
        print(f" 配对区间   ：{mean_p:+.3f} [{lo_p:+.3f}, {hi_p:+.3f}]  宽 {w_p:.3f}")
        print(f" 不配对区间 ：{mean_u:+.3f} [{lo_u:+.3f}, {hi_u:+.3f}]  宽 {w_u:.3f}")
        print(f" 宽度比值   ：{w_u / w_p:.2f}×（不配对把区间撑宽了多少）")

        d = np.full(N_MAPS, float(np.mean(b - a)))
        lo_z, hi_z, _ = bootstrap_mean_ci(d, n_boot=N_BOOT, seed=BOOT_SEED)
        print(f" 零方差退化 ：[{lo_z:+.3f}, {hi_z:+.3f}]  宽 {hi_z - lo_z:.3f}"
              f"（12 个差值全相同）")

        # ---- SELF CHECK（答案写在这里，别只写「是」） ----
        print()
        print(" SELF CHECK（答案写在这里，别只写「是」）")
        print(" " + "-" * (C.LINE_WIDTH - 2))

        print(f" 1) 配对宽 {w_p:.3f}、不配对宽 {w_u:.3f}，比值 {w_u / w_p:.2f}。"
              f"「不配对」多出来的那部分宽度来自哪里？")
        print(f" 2) 差值均值 {mean_p:+.3f} s、区间 [{lo_p:+.3f}, {hi_p:+.3f}]，"
              f"跨不跨 0？跨 0 与「不跨 0」各该怎么说？")
        print(f" 3) 零方差那组的宽度是 {hi_z - lo_z:.3f}。"
              f"这个 0 说明「效应确定」还是「样本没有变异」？")

        ok1 = w_p < w_u
        ok2 = lo_p <= mean_p <= hi_p
        ok3 = (hi_z - lo_z) < 1e-12
        ok = ok1 and ok2 and ok3
        print()
        print(
            f" [{'PASS' if ok else 'FAIL'}] 判据：配对宽 {w_p:.3f} < 不配对宽 {w_u:.3f}"
            f"（比值 {w_u / w_p:.2f} ≥ 1）；均值 {mean_p:+.3f} 落在区间内；"
            f"零方差宽 {hi_z - lo_z:.1e} < 1e-12"
        )
        return 0 if ok else 1
    except NotImplementedError as exc:  # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        print(" 提示：先写 bootstrap_mean_ci() 并让它对「零方差」返回 0 宽，再包配对那一层。")
        print("       卡住时看 stage10_eval/homework/HW10_提示.md 第 2 题。")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
