"""
============================================================================
阶段 11 · 作业 1：把 Webots 的束序搬回我们的 −180°…+179°
============================================================================

目标
----
Webots 的 Lidar 用 ``horizontalResolution = n`` 表示「从 −fov/2 到 +fov/2，
两端都含」的 n 个点；我们的 360 束是「从 −π 开始，间距 2π/n，不含 +π」。
两套刻度差半个束宽：n=360 时 0.501°；fov=270° 时相当于角度乘 0.75，
边缘错 45°。

这道题要求你不调用 ``bridge.nearest_index_table``，自己写出「我们的第 i 束
应该取 Webots 的第几束」，再和库里的实现交叉验证，并量出「直接按下标读」
到底会偏多少。**这是五处契约里最隐蔽的一处**：不报错，只是障碍物横着走。

原理
----
    我们的第 i 束：  θ_i = −π + i·(2π/n),          i = 0…n−1
    Webots 第 j 束： φ_j = −fov/2 + j·fov/(n−1),   j = 0…n−1

    对每一束 i，取使 |wrap(θ_i − φ_j)| 最小的 j：

        j*(i) = argmin_j |wrap(θ_i − φ_j)|

    若这个最小差 > Webots 半束宽（fov/(n−1)/2，放宽 1% 容差），说明这一束
    落在雷达视野之外，记 −1；重排时填 inf（盲区），不能拿边界值凑数。

    n=360、fov=2π 时两套刻度的间距只差 0.0028°，但起点对齐、终点差半格，
    于是每一束都错开约半束宽。当 fov=270° 时，直读相当于把角度乘 0.75：
    正前方几乎不差，越往两边越偏，边缘整整差 45°，而车尾 90° 是物理盲区。

运行
----
    python stage11_webots/homework/hw1_beam_order.py

产出
----
    终端：360° / 270° 两种 fov 下的重排束数、最大角度误差、直读误差、
          正前方那一束来自 Webots 的几号、盲区的角度范围
============================================================================
"""
from __future__ import annotations

import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]   # homework 是两级
sys.path.insert(0, str(ROOT))

import numpy as np

from stage0_env.config import LIDAR_BEAMS
from stage11_webots import bridge as B
from stage11_webots.bridge import WEBOTS_FOV

#: 270° 雷达，用来演示「fov 不是 2π 时直读会被缩放 0.75 倍」。
FOV_270 = 1.5 * math.pi
#: 判定「落在视野内」时对半束宽的放宽系数，只吸收浮点误差，不放宽几何。
TOL = 1.01


def wrap(a: np.ndarray | float) -> np.ndarray | float:
    """把角度折到 (−π, π]，只给本题内部用（不要 import 库里的实现）。

    提示：``(a + π) % (2π) − π`` 的值域是 [−π, π)；本题比较的是两套束角的
    差，差正好落在 ±π 上时两者等价，所以不必再搬 −π。标量进、标量出。
    """
    raise NotImplementedError("请先实现 wrap()")


def ours_angles(n: int = LIDAR_BEAMS) -> np.ndarray:
    """我们的 n 束角：−π + i·2π/n，不含 +π。"""
    raise NotImplementedError("请先实现 ours_angles()")


def webots_beam_angles(n: int = LIDAR_BEAMS, *, fov: float = WEBOTS_FOV) -> np.ndarray:
    """Webots 的 n 束角：−fov/2 到 +fov/2，**两端都含**，间距 fov/(n−1)。

    边界：``n <= 1`` 时返回 ``[0.0]``（只有一个点，没有间距可言）。
    """
    raise NotImplementedError("请先实现 webots_beam_angles()")


def nearest_index(n: int = LIDAR_BEAMS, *, fov: float = WEBOTS_FOV) -> np.ndarray:
    """我们的第 i 束 → Webots 的下标；视野外的束记 **−1**。

    提示：用广播一次算出 n×n 的角度差矩阵，再沿 axis=1 取 ``argmin``；
    不要写双重 Python 循环 —— n=360 时是 129600 次比较，numpy 一行就够。
    """
    raise NotImplementedError("请先实现 nearest_index()")


def map_ranges(
    ranges: np.ndarray, *, fov: float = WEBOTS_FOV, fill: float = math.inf
) -> np.ndarray:
    """把 Webots 的距离数组重排成我们的束序；盲区与非有限值统一填 ``fill``。

    边界：``ranges`` 长度为 0 时返回空数组；长度 1 时返回 ``[ranges[0]]``。
    """
    raise NotImplementedError("请先实现 map_ranges()")


def main() -> int:
    print("=" * 78)
    print(" 作业 1：把 Webots 的束序搬回我们的 −180°…+179°")
    print("=" * 78)

    n = LIDAR_BEAMS
    try:
        ours = ours_angles(n)
        theirs = webots_beam_angles(n)
        table = nearest_index(n)
        theirs270 = webots_beam_angles(n, fov=FOV_270)
        table270 = nearest_index(n, fov=FOV_270)
        mapped = map_ranges(np.arange(n, dtype=float))
        mapped270 = map_ranges(np.arange(n, dtype=float), fov=FOV_270)
    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        return 1

    # ---- 1) fov = 2π：重排多少束、误差多大、直读错多少 ----
    seen = table >= 0
    err = np.abs(wrap(ours[seen] - theirs[table[seen]]))
    naive = np.abs(wrap(ours - theirs))
    half_step = max(2.0 * math.pi / n, 2.0 * math.pi / (n - 1)) / 2.0
    remapped = int((table != np.arange(n)).sum())
    i_front = n // 2
    j_front = int(table[i_front])
    i_side = 3 * n // 4
    j_side = int(table[i_side])
    print()
    print(" 1) 360 束、fov=360°：本实现 vs 库里的 nearest_index_table")
    print(f"    重排 {remapped} 束（共 {n} 束），最大角度误差 {math.degrees(float(err.max())):.3f}°"
          f"（半束宽 {math.degrees(half_step):.3f}°）")
    print(f"    直读下标的最大误差 {math.degrees(float(naive.max())):.3f}°"
          f"（等于一整个束宽）")
    print(f"    我们的第 {i_front} 束（{math.degrees(ours[i_front]):+.3f}°）"
          f"来自 Webots 第 {j_front} 束（{math.degrees(theirs[j_front]):+.3f}°）")
    print(f"    +90° 那束：我们的第 {i_side} 束来自 Webots 第 {j_side} 束"
          f"（{math.degrees(theirs[j_side]):+.3f}°），偏半束宽")

    # ---- 2) fov = 270°：271 束可见、89 束盲区、边缘直读错 45° ----
    seen270 = table270 >= 0
    err270 = np.abs(wrap(ours[seen270] - theirs270[table270[seen270]]))
    naive270 = np.abs(wrap(ours - theirs270))
    blind_deg = np.degrees(ours[~seen270])
    left_blind = blind_deg[blind_deg < 0.0]
    right_blind = blind_deg[blind_deg > 0.0]
    print()
    print(" 2) fov=270°：视野缩成 0.75 倍，越靠边越偏")
    print(f"    视野内 {int(seen270.sum())} 束、盲区 {int((~seen270).sum())} 束；"
          f"视野内最大误差 {math.degrees(float(err270.max())):.3f}°")
    print(f"    盲区范围：{left_blind.min():+.0f}°…{left_blind.max():+.0f}°、"
          f"{right_blind.min():+.0f}°…{right_blind.max():+.0f}°")
    print(f"    直读下标的最大误差 {math.degrees(float(naive270.max())):.1f}°"
          f"（= fov 的 1/6）")
    print(f"    重排后盲区被填成 inf 的束数 = {int(np.isinf(mapped270).sum())}")

    # ---- 3) 与库实现逐束比对，并给出判据 ----
    same = bool(np.array_equal(table, B.nearest_index_table(n)))
    same270 = bool(np.array_equal(table270, B.nearest_index_table(n, fov=FOV_270)))
    ok = (
        same
        and same270
        and float(err.max()) <= half_step * TOL
        and int(seen270.sum()) == 271
        and int((~seen270).sum()) == 89
        and int(np.isinf(mapped270).sum()) == 89
        and float(mapped[i_front]) == float(j_front)
        and math.degrees(float(naive.max())) >= 0.9
        and math.degrees(float(naive270.max())) >= 40.0
    )
    print()
    print(f" 3) 与库实现逐束一致：360° {same} / 270° {same270}")
    print(" SELF CHECK（答案写在这里，别只写「是」）")
    print("  1. 为什么重排后的最大误差是半束宽，而直读是一整个束宽？")
    print("  2. fov=270° 时为什么是 271 束可见、89 束盲区，而不是 270 / 90？")
    print("  3. 盲区为什么必须填 inf，而不是填最大量程 8.0 m？")
    print()
    print(f" [{'PASS' if ok else 'FAIL'}] 判据：两套 fov 与库逐束一致、误差 ≤ 半束宽、"
          f"270° 时 271 可见 / 89 盲区")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
