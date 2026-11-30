"""
============================================================================
阶段 2 · 作业 3：36 个扇区各取最小 —— 先剔丢点，再取 min
============================================================================

目标
----
``lidar.to_bins`` 只有三行，但里面有两个容易写错的判断：**丢点先换成
r_max**、**每区取 min 而不是 mean**。这道题要你手写一遍（``bins_min``），
再写一个故意不剔 nan 的版本（``bins_naive``），看它怎么被一条 nan 毁掉，
最后和 ``lidar.to_bins`` 逐位对拍。

原理
----
    360 束分 36 个扇区，每区 10 束（per = 360/36）。归一化后：

        b_j = min{ r_i : i in bin j } / r_max        j = 0..35
        r_i = r_max  若 r_i 是 nan（这束没回波）

    为什么 nan 必须先换掉：``min(nan, 0.9) = nan``。IEEE 754 规定 nan 参与
    比较一律为假，numpy 的 min 会把它原样传出去，于是**整个扇区**变成 nan，
    再喂给 123 维观测，策略看到的就是一列 nan。

    为什么取 min 不取 mean：柱子只占 2 束，``(8*3.0 + 2*0.3)/10 = 2.46 m``，
    看起来「前面很空」；取 min 得到 0.3 m，与「这一片有东西」一致。安全性
    判断宁可提前刹车。代价是单束噪声会直接改成扇区值 —— 实测残差 σ=14 mm，
    所以扇区的抖动在 1 厘米量级，可接受。

运行
----
    python stage2_perception/homework/hw3_bin_min_nan.py

产出
----
    终端：3 次带噪声扫描的丢点数 / 受污染扇区数；``bins_min`` 与 ``to_bins``
    的逐位最大差；``bins_naive`` 里变成 nan 的扇区数；一个扇区的原始 10 束
    与两种写法结果；min 与 mean 的一例对比；判据与结论
============================================================================
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]   # homework 是两级
sys.path.insert(0, str(ROOT))

import numpy as np

from stage0_env.config import LIDAR_R_MAX, OBS_SECTORS
from stage1_maps.mapgen import make_map
from stage2_perception import lidar

#: 地图种子：2000-2999 是 test 区，这里用 2100（与验收脚本同一张图）。
SEED = 2100
DIFFICULTY = "medium"
#: 同一个位姿扫几次。丢点率 0.5%，360 束一次大约 2 个丢点，3 次够看到污染。
N_SCANS = 3
#: 噪声种子。固定它，输出才能复现。
RNG_SEED = 7
#: 判据：与 to_bins 的逐位最大差。两边都是同一个算式，只允许浮点重排误差。
TOL = 1e-12


def bins_min(
    ranges: np.ndarray, n_bins: int = OBS_SECTORS, r_max: float = LIDAR_R_MAX
) -> np.ndarray:
    """把 360 束压成 ``n_bins`` 个扇区，每区取最小值并归一化到 ``[0, 1]``。

    步骤提示：
        1. 先检查 ``ranges.shape[0] % n_bins``，不能整除就 ``raise ValueError``
           （360/36=10 正好，但别假设调用方也这么好运）。
        2. ``np.where(np.isnan(ranges), r_max, ranges)`` 把丢点换成一个「最远」
           的假距离，再 ``reshape(n_bins, per)``、``min(axis=1)``。
        3. 最后除以 ``r_max``，让 36 个数落在 [0, 1]，和观测的其它分量同量级。

    自检：全 8.0 m 的输入，输出应该全是 1.0。
    """
    raise NotImplementedError("请先实现 bins_min()")


def bins_naive(
    ranges: np.ndarray, n_bins: int = OBS_SECTORS, r_max: float = LIDAR_R_MAX
) -> np.ndarray:
    """故意写错：不剔 nan，直接 reshape 取 min。用来演示 nan 怎么扩散。

    这个版本在**没有丢点**的扫描上和正确版逐位相同 —— 所以它才危险：
    平时测不出来，等某一次丢点出现，一个扇区就整片变 nan。
    """
    raise NotImplementedError("请先实现 bins_naive()")


def bins_mean(
    ranges: np.ndarray, n_bins: int = OBS_SECTORS, r_max: float = LIDAR_R_MAX
) -> np.ndarray:
    """每区取平均的版本（给定的对照，不是 TODO）：用来看 min 与 mean 差多少。"""
    per = ranges.shape[0] // n_bins
    r = np.where(np.isnan(ranges), r_max, ranges).reshape(n_bins, per)
    return np.asarray(r.mean(axis=1) / r_max, dtype=np.float64)


def main() -> int:
    print("=" * 78)
    print(" 作业 3：36 个扇区各取最小 —— 先剔丢点，再取 min")
    print("=" * 78)
    try:
        spec = make_map(SEED, DIFFICULTY)
        pose = (float(spec.start[0]), float(spec.start[1]), float(spec.start_yaw))
        per = 360 // OBS_SECTORS
        print(f"  0. 地图 seed={SEED}（{DIFFICULTY}），车在 ({pose[0]:.3f}, {pose[1]:.3f})，"
              f"航向 {pose[2]:+.4f} rad；{OBS_SECTORS} 扇区 × {per} 束")

        # ---- 1. 3 次带噪声扫描，收集丢点 ----
        rng = np.random.default_rng(RNG_SEED)
        scans = [lidar.scan(spec.grid, pose, rng=rng) for _ in range(N_SCANS)]
        n_nan = int(sum(int(np.isnan(r).sum()) for r in scans))
        bad_bins: set[int] = set()
        for r in scans:
            for i in np.where(np.isnan(r))[0]:
                bad_bins.add(int(i) // per)
        print(f"  1. {N_SCANS} 次扫描：丢点 {n_nan} 束（{n_nan / (N_SCANS * 360) * 100:.2f}%），"
              f"落在 {len(bad_bins)} 个扇区里 {sorted(bad_bins)}")

        # ---- 2. bins_min 与 to_bins 逐位对拍 ----
        diffs = []
        n_naive_nan = 0
        for r in scans:
            mine = bins_min(r)
            ref = lidar.to_bins(r)
            diffs.append(float(np.max(np.abs(mine - ref))))
            if np.isnan(mine).any():
                print("  [XX] bins_min 输出里有 nan —— 丢点没剔干净")
            n_naive_nan += int(np.isnan(bins_naive(r)).sum())
        print(f"  2. 与 to_bins 逐位对照：最大差 {max(diffs):.3e}"
              f"（{N_SCANS} 次 × {OBS_SECTORS} 扇区）；bins_min 里的 nan 数 "
              f"{sum(int(np.isnan(bins_min(r)).sum()) for r in scans)}")

        # ---- 3. 朴素写法被 nan 污染 ----
        print(f"  3. bins_naive（不剔 nan）：{n_naive_nan} 个扇区变成 nan，"
              f"正确版是 0 个 —— 差的就是这 {n_nan} 束丢点")
        for r in scans:
            hit = [int(i) // per for i in np.where(np.isnan(r))[0]]
            if hit:
                b = hit[0]
                seg = r[b * per:(b + 1) * per]
                print(f"     受影响扇区 #{b} 的 {per} 束原始值：{np.round(seg, 3)}")
                print(f"       bins_naive -> {bins_naive(r)[b]:.3f}   "
                      f"bins_min -> {bins_min(r)[b]:.3f}   "
                      f"扇区内最小真实值 {np.nanmin(seg):.3f} m")
                break

        # ---- 4. min 与 mean 的差别：柱子会不会被稀释 ----
        r0 = scans[0]
        b_min, b_mean = bins_min(r0), bins_mean(r0)
        gap = b_mean - b_min
        j = int(np.argmax(gap))
        print(f"  4. min 与 mean 差得最多的扇区 #{j}：min {b_min[j] * LIDAR_R_MAX:.3f} m、"
              f"mean {b_mean[j] * LIDAR_R_MAX:.3f} m，差 {gap[j] * LIDAR_R_MAX:.3f} m")
        print("     这一片有东西时 mean 会把它平摊成「看着挺空」，min 不会")

        ok = (
            max(diffs) <= TOL
            and n_naive_nan > 0
            and n_nan > 0
            and not any(np.isnan(bins_min(r)).any() for r in scans)
        )
    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        print("  提示：先 np.where(np.isnan(ranges), r_max, ranges)，再 reshape 后 min(axis=1)")
        return 1

    print("-" * 78)
    print(f"  判据：与 to_bins 最大差 ≤ {TOL:.0e}、正确版无 nan、朴素版确有 nan")
    print("  结论：" + ("[PASS] 扇区最小值与官方实现逐位一致，丢点不会扩散"
                       if ok else "[FAIL] 有检查未通过"))
    print(" SELF CHECK（答案写在这里，别只写「是」）")
    print("  1. 为什么 min(nan, 0.9) 还是 nan？换成 mean 会不一样吗？")
    print("  2. 把丢点换成 r_max（8 m）而不是 0，为什么这个方向是安全的？")
    print("  3. 如果某个扇区 10 束全部丢点，bins_min 会输出什么？这对策略意味着什么？")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
