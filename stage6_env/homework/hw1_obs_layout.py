"""
============================================================================
阶段 6 · 作业 1：123 维观测里，有 12 维你不看代码就能手算出来
============================================================================

目标
----
观测是策略唯一看得见的东西，也是全项目里**最容易悄悄漂掉**的契约：
阶段 7 训练、阶段 9 换视觉、阶段 10 评测，读的都是同一个 123 维向量。
这道题让你只拿 ``env.state``、``env.goal``、``env._prev_action``、
``env._ranges``、``env._sem`` 这几个量，把第 0–6 维与第 118–122 维
自己算一遍，再和 ``env.step()`` 返回的观测逐位对拍。

算得出来，说明你真的知道每一位是什么；算不出来，说明你只是「读过」
``observation.py``——那在阶段 9 改观测布局时会立刻变成事故。

原理
----
    0        min(d_g / OBS_DG_SCALE, 1)       目标距离，OBS_DG_SCALE 之外饱和
    1..2     sin θ_g, cos θ_g                θ_g = wrap(atan2(dy,dx) − θ)
    3..4     clip(v / V_MAX), clip(ω / W_MAX) 自身速度
    5..6     clip(a_{t−1})                   上一步动作（reset 后是全 0）
    118      mean(sem == 家具 or sem == 行人) 语义占比（墙不算、目标不算）
    119      min(行人数 / 5, 1)              easy 档没有行人 → 0
    120..121 sin / cos(最近行人方位)          没有行人 → 0 与 1
    122      clip(min(有效回波) / 1 m, 0, 1)  最近距离，8 m 处饱和到 1

    注意 122 的除数不是 ``LIDAR_R_MAX`` 而是 ``OBS_CLEARANCE_REF = 1.0``：
    1 m 之外一律按 1.0 记，因为「3 m 还是 5 m」对避障决策没有区别。

运行
----
    python stage6_env/homework/hw1_obs_layout.py

产出
----
    终端：
      1) 12 段切片（起止下标 + 维数）+ 覆盖性检查
      2) 12 拍里「手算 vs 环境」的最大逐位误差（判据 < 1e-6）
      3) 结论：哪些维度是纯当前帧、哪些依赖历史状态
============================================================================
"""
from __future__ import annotations

import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]   # homework 是两级
sys.path.insert(0, str(ROOT))

import numpy as np

from stage0_env.config import (
    CLEARANCE_WEDGE_DEG,
    LIDAR_R_MAX,
    OBS_CLEARANCE_REF,
    OBS_DG_SCALE,
    OBS_DIM,
    OBS_HISTORY,
    OBS_IDX_CLEARANCE,
    OBS_IDX_COS_THETA,
    OBS_IDX_DG,
    OBS_IDX_LIDAR_BINS,
    OBS_IDX_MIN_RANGE,
    OBS_IDX_PED_BEARING,
    OBS_IDX_PED_COUNT,
    OBS_IDX_PREV_ACTION,
    OBS_IDX_SEM_RATIO,
    OBS_IDX_SIN_THETA,
    OBS_IDX_V,
    OBS_IDX_W,
    OBS_PED_COUNT_SCALE,
    OBS_SECTORS,
    SEM_FURNITURE,
    SEM_PEDESTRIAN,
    V_MAX,
    W_MAX,
)
from stage0_env.kinematics import STH, SV, SW, SX, SY, wrap_angle
from stage6_env.emr_env import EMREnv

#: 12 拍脚本动作。只用小幅前进 + 轻微转向：1.2 s 内不撞、不卡、不到。
ACTIONS: tuple[tuple[float, float], ...] = (
    (0.20, 0.00),
    (0.20, 0.10),
    (0.30, 0.00),
    (0.20, -0.10),
    (0.20, 0.00),
    (0.10, 0.20),
    (0.30, 0.00),
    (0.20, 0.00),
    (0.20, -0.20),
    (0.10, 0.10),
    (0.30, 0.00),
    (0.20, 0.00),
)

#: 判据：手算与环境的逐位误差上限。float32 的舍入在 1e-7 量级，留一个量级余量。
TOL = 1e-6


# ============================================================================
# 1. 手算观测
# ============================================================================
def hand_head7(state: np.ndarray, goal: tuple[float, float]) -> np.ndarray:
    """手算观测的第 0–6 维，返回 ``(7,)`` 的 float64。

    要求
    ----
    - 第 0 维 = ``min(d_g / OBS_DG_SCALE, 1.0)``，``d_g`` 是车心到目标的欧氏距离；
    - 第 1–2 维 = ``sin`` / ``cos`` 的 ``θ_g``，其中
      ``θ_g = wrap_angle(atan2(gy − y, gx − x) − θ)``（车体系夹角）；
    - 第 3–4 维 = ``v / V_MAX``、``ω / W_MAX``，都要 ``clip`` 到 ``[-1, 1]``；
    - 第 5–6 维 = 上一步动作（本函数拿不到，返回全 0 占位，由 ``main`` 覆盖）。

    提示：``state`` 的布局是 ``[x, y, θ, v, ω]``，索引常量在
    ``stage0_env.kinematics`` 里（``SX, SY, STH, SV, SW``）。
    千万不要用 ``state[2]`` 这种裸下标——阶段 0 就是为了消灭它。
    """
    raise NotImplementedError("请先实现 hand_head7()")


def hand_tail5(ranges: np.ndarray, sem: np.ndarray) -> np.ndarray:
    """手算观测的第 118–122 维，返回 ``(5,)`` 的 float64。

    要求
    ----
    - 118 = ``mean(sem == SEM_FURNITURE 或 sem == SEM_PEDESTRIAN)``，
      注意**墙不算**（贴墙多近激光已经知道了），**目标区也不算**；
    - 119 = ``min(行人数 / OBS_PED_COUNT_SCALE, 1.0)``；easy 档没有行人 → 0；
    - 120–121 = 最近行人的 ``sin`` / ``cos`` 方位；没有行人时是 ``0`` 与 ``1``；
    - 122 = ``clip(min(有效回波) / OBS_CLEARANCE_REF, 0, 1)``，
      ``nan``（丢点）必须先剔除；全是 ``nan`` 时取 ``LIDAR_R_MAX``。

    提示：``ranges`` 是 360 束的**米**，``sem`` 是 BEV 语义图的类别图，
    形状不重要，只数比例。
    """
    raise NotImplementedError("请先实现 hand_tail5()")


def obs_slices() -> dict[str, tuple[int, int]]:
    """列出 123 维的 12 段切片（左闭右开），键是给人看的中文名。

    要求
    ----
    - 12 段必须**恰好覆盖** ``0..122``：无重叠、无缺口；
    - 各段维数之和 = ``OBS_DIM``；
    - 激光那 3 帧要**分开列**（每帧 36 维），不要合并成一段——
      合并了就看不出「历史帧从哪开始」。

    提示：下标常量以 ``OBS_IDX_`` 开头，在 ``stage0_env.config`` 里；
    每段长度由 ``OBS_HISTORY``、``OBS_SECTORS`` 这些量算出来，别写死 36 和 108。
    """
    raise NotImplementedError("请先实现 obs_slices()")


# ============================================================================
# 2. 主流程
# ============================================================================
def main() -> int:
    print("=" * 78)
    print(" 作业 1：手算 123 维观测的前 7 维与后 5 维")
    print("=" * 78)

    try:
        slices = obs_slices()
        env = EMREnv(difficulty="easy", map_seed=2000)
        obs, info0 = env.reset(seed=0)
        err_head = 0.0
        err_tail = 0.0
        n = 0
        for k in range(len(ACTIONS)):
            act = np.array(ACTIONS[k], dtype=np.float32)
            obs, rew, term, trunc, info = env.step(act)
            head = hand_head7(env.state, env.goal)
            head[OBS_IDX_PREV_ACTION:OBS_IDX_PREV_ACTION + 2] = np.clip(act, -1.0, 1.0)
            tail = hand_tail5(env._ranges, env._sem)
            err_head = max(err_head, float(np.abs(head - obs[:7]).max()))
            err_tail = max(err_tail, float(np.abs(tail - obs[118:]).max()))
            n += 1
            if term or trunc:
                break
    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        return 1

    print(f" 地图 seed={info0['map_seed']}（{info0['difficulty']}），"
          f"起点 {info0['start']}，目标 {info0['goal']}")
    print(f" 跑了 {n} 拍，最终 outcome={info['outcome']}")
    print()
    print(f"    {'区间':<14}{'名称':<14}{'维数':>5}")
    for name, (a, b) in slices.items():
        print(f"    [{a:3d}, {b:3d})   {name:<14}{b - a:>5d}")

    ordered = sorted((a, b) for a, b in slices.values())
    cov_ok = (
        ordered[0][0] == 0
        and ordered[-1][1] == OBS_DIM
        and all(ordered[i][1] == ordered[i + 1][0] for i in range(len(ordered) - 1))
        and sum(b - a for a, b in ordered) == OBS_DIM
    )
    n_lidar = OBS_HISTORY * OBS_SECTORS
    print()
    print(f"    覆盖性：0..{ordered[-1][1] - 1} 共 {sum(b - a for a, b in ordered)} 维，"
          f"无缺口无重叠：{cov_ok}；激光段 {n_lidar} 维 = "
          f"{OBS_HISTORY} 帧 × {OBS_SECTORS} 扇区")
    print(f"    扇区角宽：{360.0 / OBS_SECTORS:.1f}°（360 束 / {OBS_SECTORS} 扇区 = "
          f"{360 // OBS_SECTORS} 束一区）；楔形半角 {CLEARANCE_WEDGE_DEG / 2.0:.0f}°")
    print()
    print(f"    手算 vs 环境（{n} 拍，判据 逐位误差 < {TOL:g}）：")
    print(f"      第   0–  6 维 最大差 {err_head:.2e}")
    print(f"      第 118–122 维 最大差 {err_tail:.2e}")
    print(f"    样例（最后一拍）：d_g={obs[0] * OBS_DG_SCALE:.3f} m  "
          f"sinθ_g={obs[1]:+.3f}  cosθ_g={obs[2]:+.3f}")
    print(f"      v={obs[3] * V_MAX:.3f} m/s  ω={obs[4] * W_MAX:+.3f} rad/s  "
          f"a_prev=({obs[5]:+.2f}, {obs[6]:+.2f})")
    print(f"      语义占比={obs[118]:.4f}  最近距离={obs[122] * OBS_CLEARANCE_REF:.3f} m"
          f"（回波最小 {np.nanmin(env._ranges):.3f} m，上限 {LIDAR_R_MAX:.1f} m）")

    ok = cov_ok and n == len(ACTIONS) and err_head < TOL and err_tail < TOL
    print()
    print(" SELF CHECK（答案写在这里，别只写「是」）")
    print(f"  1. 第 0 维为什么除以 {OBS_DG_SCALE:g} 再截到 1？因为超过 {OBS_DG_SCALE:g} m "
          "的「更远」对决策没有信息量，截断让输入有界，"
          "网络不用去拟合 20 m 和 40 m 的区别")
    print("  2. 哪几维依赖历史？第 5–6 维（上一步动作）与第 7–114 维（过去 3 帧激光）"
          "都依赖上一拍；0–4 维只由当前位姿与速度决定")
    print("  3. 第 122 维的除数为什么是 1.0 而不是 8.0？1 m 内才需要精确，"
          "1 m 外一律记 1.0；用 8 m 当除数会把「贴脸 0.25 m」压成 0.03，"
          "分辨率全浪费在安全区")
    print()
    print(f" [{'PASS' if ok else 'FAIL'}] 判据：12 段覆盖 0..122、手算前 7 维与后 5 维"
          f"逐位误差 < {TOL:g}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
