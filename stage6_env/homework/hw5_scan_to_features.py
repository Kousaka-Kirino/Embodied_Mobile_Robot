"""
============================================================================
阶段 6 · 作业 5：360 束怎么变成 36 个数，缝宽 0.45 m 又是谁在说话
============================================================================
目标
----
策略每拍只拿到 36 个扇区值、3 个楔形净空、1 个最近距离。这道题要你自己
从 360 束原始回波里把这三样算出来，和 ``env.info`` 逐位对拍；然后建一张
带窄缝的合成地图，量一件更要紧的事：

    **「单帧够不够」和「碰撞判定该用哪个量」是两个不同的问题。**

答案会有点反直觉：距离场（碰撞判定用的那个数）比激光读数**大 2 cm**、
比真实墙面**大 2.5 cm**（正好半格）。它算的是「车心到最近障碍**格心**」，
而真实墙面在格子的边缘。于是 0.45 m 的缝（车宽 0.44 m）在距离场里读 0.25 m，
看着还有 3 cm 富余，真实余量只有 5 mm——那半格偏差比真实余量大 5 倍。

原理
----
    扇区（36 个）：把 360 束按 10 束一组切开，每组取**最小值**，再除以
        ``LIDAR_R_MAX = 8 m`` 归一化。取最小不取平均，因为「这个方向有没有
        东西」是安全判断，平均会把一根柱子稀释掉。

    楔形（3 个）：正前 / 左前 30° / 右前 −30°，**半角 15°**，区间取
        左闭右开 ``[-15°, +15°)``。闭区间会让 +15° 那一束同时属于两个楔形，
        正前的净空被侧面的东西压低。

    最近距离（1 个）：全部有效回波的最小值。``nan``（丢点）先剔除。

    窄缝的三种口径（同一个位置、三个不同的数）：
        几何真值余量 = (缝宽 − 2·车半径) / 2
        距离场读数   = 车心到最近**障碍格心**的距离（比真值大半格）
        回波读数     = 二分到距离场归零处，即车心到墙面（≈真值）

运行
----
    python stage6_env/homework/hw5_scan_to_features.py

产出
----
    终端：
      1) 168 拍里扇区 / 楔形 / 最近距离三组特征的最大误差（判据 < 1e-9）
      2) 单帧最近回波与整回合最小净空的对照
      3) 三种缝宽（0.60 / 0.45 / 0.40 / 0.35 m）的距离场读数与判定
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
    GRID_RES,
    LIDAR_R_MAX,
    OBS_SECTORS,
    ROBOT_RADIUS,
    WALL_THICKNESS,
)
from stage1_maps.grid import GridMap
from stage2_perception.lidar import scan_static
from stage6_env.emr_env import EMREnv, act_twist
from stage6_env.episode import collides

#: 判据：手算特征与 ``env.info`` 的误差上限。
TOL = 1e-9
#: 三种缝宽（米）。都取 5 cm 的奇数倍，这样缝的中线正好落在某一格的中心，
#: 比较才有意义：0.55 宽裕、0.45 只差 5 mm、0.35 比车还窄。
GAPS: tuple[float, ...] = (0.55, 0.45, 0.35)
#: 合成地图边长（米）与缝所在的那堵墙的 x 区间。
MAP_SIDE = 6.0
WALL_X = (2.95, 3.05)


# ============================================================================
# 1. 从 360 束到 36 + 3 + 1
# ============================================================================
def sector_min_m(ranges: np.ndarray, n_bins: int = OBS_SECTORS) -> np.ndarray:
    """把 360 束压成 ``n_bins`` 个扇区，返回**米**（不是归一化值）。

    要求
    ----
    - 每 ``len(ranges) // n_bins`` 束一组，取最小值；
    - ``nan`` 必须先替换成 ``LIDAR_R_MAX``，否则 ``min`` 会被 nan 污染；
    - 返回值除以 ``LIDAR_R_MAX`` 之后要与 ``info["bins"]`` 一致——
      所以这里return米，归一化留给调用方，方便肉眼检查。

    提示：``env.info["bins"]`` 是**归一化**过的（``to_bins`` 里除了 r_max），
    这是本作业最容易对不上的地方。
    """
    raise NotImplementedError("请先实现 sector_min_m()")


def wedge_clearance_hand(ranges: np.ndarray) -> np.ndarray:
    """正前 / 左前 30° / 右前 −30° 三个楔形里的最小距离（米），顺序固定。

    要求
    ----
    - 光束角度约定与雷达一致：第 0 束是正后方（−180°），第 n/2 束是正前方；
      即 ``ang = −π + i·2π/n``，逆时针为正；
    - 楔形半角 = ``CLEARANCE_WEDGE_DEG / 2``，区间**左闭右开**；
    - ``nan`` 先换成 ``LIDAR_R_MAX``。

    提示：把角度换成度再算，别在弧度上做 ``% 360``——两者的周期不一样，
    而且 ``np.degrees`` 之后打印出来好对账。
    """
    raise NotImplementedError("请先实现 wedge_clearance_hand()")


def min_range_hand(ranges: np.ndarray) -> float:
    """最近的有效回波（米）；全是 nan 时返回 ``LIDAR_R_MAX``。"""
    raise NotImplementedError("请先实现 min_range_hand()")


# ============================================================================
# 2. 窄缝实验
# ============================================================================
def gap_probe(gap_w: float) -> dict[str, float]:
    """建一张中间有 ``gap_w`` 宽窄缝的地图，量四个数。

    要求
    ----
    返回字典至少包含：

        field       ``grid.clearance(车心)``，距离场读数（米）
        scan        360 束最近回波（米）
        collided    ``collides(grid, 车心)`` 的布尔值，转成 0.0 / 1.0
        true_margin (gap_w − 2·ROBOT_RADIUS) / 2，几何真值的每侧余量（米）

    做法
    ----
    - 建 ``MAP_SIDE × MAP_SIDE``、分辨率 ``GRID_RES`` 的自由栅格，
      四周留 ``WALL_THICKNESS`` 的外墙；
    - 在 ``WALL_X`` 处竖一堵墙，只留 ``y ∈ [3 − gap_w/2, 3 + gap_w/2)`` 的缝；
    - 车心放在缝正中 ``(3.0, 3.0)``、朝向 0（正对 +x）。

    提示：``GridMap.from_free(free, res=GRID_RES)`` 直接吃一个布尔掩码，
    ``True`` 是自由。缝宽除以 ``GRID_RES`` 之后要四舍五入到整数格——
    0.45 m 只有 9 格，所以「缝宽」在这张图上本来就是量化的。
    """
    raise NotImplementedError("请先实现 gap_probe()")


# ============================================================================
# 3. 主流程
# ============================================================================
def main() -> int:
    print("=" * 78)
    print(" 作业 5：360 束怎么变成 36 个数，缝宽 0.45 m 又是谁在说话")
    print("=" * 78)

    try:
        env = EMREnv(difficulty="easy", map_seed=2000)
        env.reset(seed=0)
        from stage4_astar.astar import plan, smooth_path
        from stage5_dwa.dwa import DwaController

        res = plan(env.grid, env.state[:2], env.goal)
        path = smooth_path(res.path, env.grid)
        ctrl = DwaController()
        err_bins = err_wedge = err_min = 0.0
        frame_min_seen = math.inf
        frame_clearance_gap = 0.0
        n = 0
        info: dict = {}
        for _ in range(800):
            cmd = ctrl.step(env.state, path, env.grid, env.goal)
            obs, rew, term, trunc, info = env.step(act_twist(cmd.v, cmd.w))
            bins = sector_min_m(env._ranges) / LIDAR_R_MAX
            wedges = wedge_clearance_hand(env._ranges)
            r_min = min_range_hand(env._ranges)
            err_bins = max(err_bins, float(np.abs(bins - info["bins"]).max()))
            err_wedge = max(err_wedge, float(np.abs(wedges - info["clearance"]).max()))
            err_min = max(err_min, abs(r_min - float(info["min_range"])))
            frame_min_seen = min(frame_min_seen, r_min)
            frame_clearance_gap = max(
                frame_clearance_gap, abs(r_min - env.grid.clearance(*env.state[:2]))
            )
            n += 1
            if term or trunc:
                break
        probes = [(g, gap_probe(g)) for g in GAPS]
        episode_clear = float(info["min_clearance"])
    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        return 1

    print(f" 回合：{n} 拍、结局 {info['outcome']}、地图 seed={info['map_seed']}；"
          f"36 个扇区 = {360 // OBS_SECTORS} 束一区，扇区角宽 "
          f"{360.0 / OBS_SECTORS:.1f}°")
    print()
    print(f"    {'特征':<24}{'最大误差':>12}{'判据':>14}")
    print(f"    {'36 扇区（归一化）':<24}{err_bins:>12.2e}{'< ' + f'{TOL:g}':>14}")
    print(f"    {'3 楔形净空（米）':<24}{err_wedge:>12.2e}{'< ' + f'{TOL:g}':>14}")
    print(f"    {'最近距离（米）':<24}{err_min:>12.2e}{'< ' + f'{TOL:g}':>14}")
    print()
    print("    单帧 vs 整段：")
    print(f"      单帧最近回波的最小值  {frame_min_seen:.3f} m"
          f"（回合末 info['min_range']={float(info['min_range']):.3f} m）")
    print(f"      整回合距离场最小净空  {episode_clear:.3f} m（tracker.min_clearance）")
    print(f"      单帧「回波 − 距离场」最大差 {frame_clearance_gap * 100:.1f} cm"
          f"——这是 0.05 m 栅格 + 二分步长带来的口径差")
    print()
    print(f"    窄缝实验（车宽 {2 * ROBOT_RADIUS:.2f} m，车心放在缝正中）：")
    print(f"      {'缝宽 m':>8}{'几何余量 m':>12}{'距离场 m':>10}{'回波 m':>9}"
          f"{'collides':>10}{'结论':>16}")
    for gap, p in probes:
        verdict = "放行（漏判）" if (p["collided"] < 0.5 and p["true_margin"] < 0.0) else (
            "放行" if p["collided"] < 0.5 else "判碰撞")
        print(f"      {gap:>8.2f}{p['true_margin']:>12.3f}{p['field']:>10.3f}"
              f"{p['scan']:>9.3f}{int(p['collided']):>10d}{verdict:>16}")
    print(f"      记住：距离场比真实墙面差半格（{GRID_RES / 2 * 100:.1f} cm）——"
          f"它把「车心到墙格心」当成了「车心到墙面」")

    feat_ok = err_bins < TOL and err_wedge < TOL and err_min < TOL
    tables_ok = all(p["field"] >= ROBOT_RADIUS - 1e-9 or p["collided"] > 0.5 for _, p in probes)
    ok = feat_ok and info["outcome"] == "reached" and tables_ok
    print()
    print(" SELF CHECK（答案写在这里，别只写「是」）")
    print("  1. 扇区为什么取最小值不取平均？平均会把一根 0.1 m 的柱子稀释成"
          "「这里很空」，最小值不会；安全判断宁可保守")
    print("  2. 单帧扇区够用吗？够——策略只需要知道「这个方向堵不堵」，"
          "10° 一格的保守性正好是它需要的；但碰撞判定不能用它，"
          "因为碰撞是几何事实（车心到墙 < 半径），必须用距离场逐拍算")
    print("  3. 距离场为什么比回波读数大 2 cm？它算的是「车心到最近障碍格心」，"
          "真实墙面在格子边缘；0.45 m 的缝读数 0.25 m，看着比 0.22 m 的半径"
          "宽 3 cm，真实余量只有 5 mm——"
          "所以阈值不能卡死在半径上，要留 margin")
    print()
    print(f" [{'PASS' if ok else 'FAIL'}] 判据：三组特征误差 < {TOL:g}、回合到达、"
          f"三种缝宽的判定与距离场读数自洽")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
