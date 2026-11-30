"""==============================================================================
阶段 8 · 作业 3：机器人挡在前方，行人往哪边拐
==============================================================================

目标
----
写一个 ``yield_direction()``：行人本来想沿 ``base`` 方向走，但**机器人正好在
它前方 1.5 m 以内**时，把期望方向朝**切向**偏一点——朝哪一侧由叉积定，
偏多少由距离定。

这是 ``stage8_dynamic/pedestrian.py`` 里 ``step_pedestrian()`` 的「让路」分支，
也是整个阶段唯一一处**行人主动为机器人让路**的代码（其余都是各自绕墙）。

原理
----
设行人位置 ``p``、机器人位置 ``r``，那么

    u   = (r - p) / ‖r - p‖          （从行人指向机器人的单位向量）
    d   = ‖r - p‖                     （距离）
    dot = base · u                    （机器人是不是在前方）

只有 ``d < PED_AVOID_RANGE``（1.50 m）**且** ``dot > 0.2``（前方 ±78.5° 以内）
才让路；否则原样返回 ``base``。

让路的方向是「绕过去」，不是「退回去」：把 ``u`` 逆时针转 90° 得到切向

    tang = [-u_y · s, u_x · s],   s = +1 if (base × u) ≥ 0 else -1

其中 ``base × u = base_x·u_y - base_y·u_x``。叉积的符号告诉你机器人偏在
**左侧**还是**右侧**；``s`` 让切向永远指向「远离机器人的那一侧」。

最后按距离混合：

    blend = clip((PED_AVOID_RANGE - d) / (PED_AVOID_RANGE - 0.70), 0, 1)
    cand  = (1 - blend)·base + blend·(tang + 0.30·base)

``+0.30·base`` 是「一边绕、一边还往前走」：完全走切向等于绕着机器人转圈，
行人会永远到不了自己的目标（README §2.3）。

运行
----
    python stage8_dynamic/homework/hw3_social_yield.py

产出
----
终端：
    1) 6 种相对位置的偏差角表（正面 1.0 m / 正面 0.7 m / 侧前 / 正侧 / 背后 / 远处）
    2) 镜像检查：机器人偏左 0.3 m 与偏右 0.3 m，切向必须反号
    3) 一条 [PASS] 判据行与三问 SELF CHECK
"""
from __future__ import annotations

import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]      # homework 是两级
sys.path.insert(0, str(ROOT))

import numpy as np

from stage8_dynamic.pedestrian import PED_AVOID_RANGE

# ==== 1. 常量 ====
#: 行人的「让路起点」：行人位置（原点）到机器人位置。第一个是正前方，最后一个在 2 m 外。
CASES: tuple[tuple[str, tuple[float, float], float], ...] = (
    ("正面 1.0 m", (1.00, 0.00), 1.00),
    ("正面 0.7 m", (0.70, 0.00), 0.70),
    ("侧前 60°  1.0 m", (0.50, 0.87), 1.00),
    ("正侧 90°  0.8 m", (0.00, 0.80), 0.80),
    ("背后 180° 1.0 m", (-1.00, 0.00), 1.00),
    ("远处 2.0 m", (2.00, 0.00), 2.00),
)
#: 「往前还在走」的权重：切向之外再叠 0.30 倍的原方向。
FORWARD_KEEP = 0.30
#: blend 从 0 到 1 的距离区间（米）：1.50 m 时完全不让，0.70 m 时让到底。
BLEND_NEAR = 0.70
#: 判据：单位向量的模长误差上限。
UNIT_TOL = 1e-12


# ==== 2. 待实现 ====
def yield_direction(
    base: np.ndarray,
    robot_xy: np.ndarray,
    ped_xy: np.ndarray,
    *,
    avoid_range: float = PED_AVOID_RANGE,
) -> np.ndarray:
    """算出让路后的期望方向（单位向量）。

    要求
    ----
    - ``base`` 是行人的原期望方向（不必是单位向量，进来先归一化）；
    - ``d >= avoid_range`` **或** ``dot(base, u) <= 0.2``：原样返回归一化后的 ``base``；
    - 否则 ``side = +1 if (base × u) >= 0 else -1``，``tang = [-u_y·side, u_x·side]``；
    - ``blend = clip((avoid_range - d) / (avoid_range - BLEND_NEAR), 0, 1)``；
    - ``cand = (1-blend)·base + blend·(tang + FORWARD_KEEP·base)``，**归一化后**返回；
    - 返回值模长与 1 的误差 < 1e-12。

    提示：先算 ``u`` 和 ``d``，再算点积——点积是「机器人是否在视野锥内」的判据，
    叉积是「在左还是右」的判据。两个都是 2 维的标量，不要写成矩阵。
    """
    raise NotImplementedError("请先实现 yield_direction()")


# ==== 3. 主流程 ====
def deviation_deg(base: np.ndarray, new: np.ndarray) -> float:
    """两个单位向量之间的夹角（度）。"""
    c = float(np.clip(np.dot(base, new), -1.0, 1.0))
    return math.degrees(math.acos(c))


def main() -> int:
    print("=" * 78)
    print(" 作业 3：机器人挡在前方，行人往哪边拐")
    print("=" * 78)
    print()

    try:
        ped = np.zeros(2, dtype=float)
        base = np.asarray([1.0, 0.0], dtype=float)
        print(f" 行人站在原点，想去 (∞, 0) 方向；让路范围 {PED_AVOID_RANGE:.2f} m，"
              f"前方锥 dot > 0.2（±78.5°）")
        print()
        print(f"   {'场景':<18}{'机器人位置':>18}{'dot':>8}{'偏差角':>10}"
              f"{'|dir|':>10}{'侧向':>6}")
        print("   " + "-" * 74)

        rows: list[tuple[str, np.ndarray, float, float, float, float, int]] = []
        for name, robot_xy, _dist in CASES:
            robot = np.asarray(robot_xy, dtype=float)
            u = (robot - ped) / max(float(np.linalg.norm(robot - ped)), 1e-12)
            dot = float(np.dot(base, u))
            d = float(np.linalg.norm(robot - ped))
            new = yield_direction(base, robot, ped)
            norm = float(np.linalg.norm(new))
            side = int(np.sign(base[0] * new[1] - base[1] * new[0]))
            dev = deviation_deg(base, new)
            rows.append((name, new, d, dot, dev, norm, side))
            arrow = "→" if side == 0 else ("↑" if side > 0 else "↓")
            print(f"   {name:<18}({robot[0]:>6.2f},{robot[1]:>6.2f})"
                  f"{dot:>8.2f}{dev:>9.1f}°{norm:>10.6f}{arrow:>6}")

        print()
        # ---- 3.1 三个判据 ----
        front_1 = rows[0][4]
        front_07 = rows[1][4]
        back = rows[4][4]
        far = rows[5][4]
        norms_ok = all(abs(r[5] - 1.0) < UNIT_TOL for r in rows)
        angles_ok = (40.0 < front_1 < 56.0) and (65.0 < front_07 < 80.0)
        close_closer = front_07 > front_1 + 15.0
        ignore_ok = back < 1e-9 and far < 1e-9

        # ---- 3.2 镜像：机器人偏左 / 偏右，切向必须反号 ----
        left = yield_direction(base, np.asarray([1.0, 0.30]), ped)
        right = yield_direction(base, np.asarray([1.0, -0.30]), ped)
        mirror_ok = (abs(float(np.linalg.norm(left - right)) - 0.0) > 0.3
                     and float(left[1]) * float(right[1]) < 0.0)

        # ---- 3.3 侧别：叉积为正（机器人在 base 左侧）→ 行人朝左让 ----
        # 这一条专门抓「叉积写成 u × base」——它把所有侧别整体反过来，
        # 而正面两条 case 的叉积是 0，镜像判据又只要求「两者反号」，
        # 三处都不报错，只有这里能看出来。
        side_ok = float(left[1]) > 0.0 > float(right[1])

        print(f"   偏差角：正面 1.0 m {front_1:.1f}°；正面 0.7 m {front_07:.1f}°；"
              f"越近偏得越多（+{front_07 - front_1:.1f}°）")
        print(f"   不该让的：背后 {back:.1f}°、远处 {far:.1f}°（判据 < 1e-9°）")
        print(f"   镜像：机器人偏左 → dir=({left[0]:.3f}, {left[1]:.3f})；"
              f"偏右 → ({right[0]:.3f}, {right[1]:.3f})；y 分量反号 {mirror_ok}")
        print(f"   侧别：偏左时行人往左让（y {left[1]:+.3f} > 0）、偏右时往右让"
              f"（y {right[1]:+.3f} < 0）：{side_ok}")

        print()
        ok = (norms_ok and angles_ok and close_closer and ignore_ok
              and mirror_ok and side_ok)

        print(" SELF CHECK（答案写在这里，别只写「是」）")
        print(f"  1. 为什么用叉积定侧而不是「机器人 x 坐标的正负」？因为 base 不一定是"
              f"+x：行人朝北走时机器人在东边，x 的符号说的不是「左/右」；叉积 "
              f"base×u 是「在行驶方向的左侧还是右侧」，与朝向无关（实测镜像两侧 "
              f"y 分量 {left[1]:+.3f} / {right[1]:+.3f}）。")
        print(f"  2. 为什么 blend 的分母是 {PED_AVOID_RANGE - BLEND_NEAR:.2f} m 而不是 "
              f"{PED_AVOID_RANGE:.2f} m？因为让路区是 [{BLEND_NEAR:.2f}, {PED_AVOID_RANGE:.2f}]："
              f"在 {BLEND_NEAR:.2f} m 之内已经「让到底」，再往里还是同一个方向；"
              f"分母写成 {PED_AVOID_RANGE:.2f}，0.7 m 处的 blend 只有 "
              f"{(PED_AVOID_RANGE - 0.7) / PED_AVOID_RANGE:.2f} 而不是 1.00，"
              f"行人贴到脸上还只拐半步。")
        print(f"  3. 为什么让路方向要叠 +{FORWARD_KEEP:.2f}·base？纯切向是绕圈："
              f"行人会绕着机器人转，永远到不了目标；叠一点原方向，才是「一边绕一边靠近」"
              f"（实测正前方 0.7 m 的偏差 {front_07:.1f}°，不是 90°）。")
        print()
        print(f" [{'PASS' if ok else 'FAIL'}] 判据：{len(rows)} 个场景的返回值模长误差 "
              f"< {UNIT_TOL:.0e}；正面 1.0 m 偏 {front_1:.1f}°（40–56°）、0.7 m 偏 "
              f"{front_07:.1f}°（65–80°）且比 1.0 m 多 {front_07 - front_1:.1f}°（> 15°）；"
              f"背后/远处的偏差 < 1e-9°；镜像反号 {mirror_ok}；侧别与叉积同号 {side_ok}")
        return 0 if ok else 1

    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        print(" 提示：三段——① 算 u、d、dot，先写「不该让」的提前返回；"
              "② 叉积定 side、转 90° 得 tang；③ blend 混合后归一化。")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
