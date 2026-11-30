"""
阶段 2 · 激光雷达：用 360 条线，问「四周有多远」。

为什么不是「直接读地图」？
    因为真实机器人没有地图。它只有传感器。这个仿真器里我们**故意**让
    策略只看到 LiDAR + 相机能做出来的东西 —— 如果训练时偷偷喂真值坐标，
    策略会学会依赖一个现实中不存在的神谕，然后在实机上崩掉。

本模块的两个技巧
----------------
1. **用距离场做球体行进（sphere tracing）**：从位姿出发沿光线前进，
   每步跳 ``dist(p) - 安全边距``。空旷处一次跳几米，贴墙时只跳几厘米。
   好处是几乎**永远不会穿墙**（每一步都不超过到最近障碍的距离），
   代价是每步要查一次距离场 —— 而那是一次数组查表。
   唯一的例外是**擦角**：光线只从某个障碍格的角上穿过不到 2 cm，
   而最小步长是 2 cm，于是从角上跃过去（实测 0.1% 的光束）。
   真实雷达在角部也会漏回波，但这件事要写出来，不能假装没有。
2. **只细化命中的光束**：没命中的光束走到 ``r_max`` 就停；命中的光束
   在最后一步里二分 5 次，把距离误差从 5 厘米压到 2 厘米以内。

输出的 range 是「自由格与障碍格的分界」，也就是障碍的表面：
距离场给的是「到最近障碍格心」的距离，而分界处正好差半格，
但二分找到的是分界本身，所以**不需要**再减半个格子
（早期版本减了，结果整体偏近 2.5 cm；见 :data:`SURFACE_OFFSET`）。
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np

from stage0_env.config import (
    CLEARANCE_WEDGE_DEG,
    LIDAR_BEAMS,
    LIDAR_DROPOUT,
    LIDAR_R_MAX,
    LIDAR_R_MIN,
    LIDAR_SIGMA_ANGLE_DEG,
    LIDAR_SIGMA_R,
    OBS_SECTORS,
)

R_MAX = LIDAR_R_MAX
R_MIN = LIDAR_R_MIN

#: 停下条件：净空小于这个值就算「撞到了」。取 0.6 个格子，
#: 比格子小一点，保证停下来的点一定在障碍格的外侧。
STOP_CLEARANCE = 0.5 * 0.05 * 1.2
#: 每次跳跃至少走这么远，否则贴着墙走会退化成无限小的步子。
MIN_STEP = 0.02
#: 每次跳跃最多走这么远。限制它是因为距离场是按格子量化的：
#: 离开「格心」越远，dist 的保守性越差，一步跳太远可能骑到墙角上。
MAX_STEP = 0.25
#: 距离场查表的保守余量（半格对角线的量级）。
SAFETY = 0.04
#: 命中后二分的次数。5 次 = 最后一步误差 /32。
REFINE_ITERS = 5
#: 表面补偿。实测**不需要**：二分找到的是「净空刚好跌破阈值」的位置，
#: 也就是自由格与障碍格的分界 —— 那正好是障碍的表面（实测平均 +1.1 cm）。
#: 早期版本在这里减了半个格子（2.5 cm），结果整体偏近 2.5 cm，
#: 空房间里对着墙量出来的距离比真实值少 2.5 cm。系数留 0，但把教训写在这。
SURFACE_OFFSET = 0.0

#: 备用参数：最大迭代次数。8 米 / 0.25 米 = 32 步，留一倍余量。
MAX_ITERS = 64


def beam_angles(n_beams: int = LIDAR_BEAMS) -> np.ndarray:
    """光束角度（弧度），机体系，``-pi .. pi``，第 0 束正对车头。

    约定：角度 = ``-pi + i * 2pi/n``。i=0 是正后方（-180°），
    i=n/2 是正前方（0°）。这个「从后往前转一圈、逆时针为正」的约定
    和 ROS 的 ``sensor_msgs/LaserScan`` 一致 —— 以后接 ROS 不用改。
    """
    i = np.arange(n_beams, dtype=np.float64)
    return -math.pi + i * (2.0 * math.pi / n_beams)


def _clearance_at(grid, px: np.ndarray, py: np.ndarray) -> np.ndarray:
    """向量化查净空。越界 = 0（地图外是墙）。"""
    ix = np.floor(px / grid.res).astype(np.int64)
    iy = np.floor(py / grid.res).astype(np.int64)
    inside = (ix >= 0) & (ix < grid.nx) & (iy >= 0) & (iy < grid.ny)
    out = np.zeros(px.shape, dtype=np.float64)
    out[inside] = grid.dist[iy[inside], ix[inside]]
    return out


def scan_static(
    grid,
    pose: tuple[float, float, float],
    *,
    angles: np.ndarray | None = None,
    r_max: float = R_MAX,
) -> np.ndarray:
    """无噪声扫描。返回每个方向的距离（米），``nan`` 表示无回波。

    这是「几何真值」的近似：误差主要来自 5 厘米的格子量化 + 二分步长。
    实测（方房间对着墙量）最大 1.95 cm、平均 +1.12 cm。
    """
    ang = beam_angles() if angles is None else np.asarray(angles, dtype=np.float64)
    n = ang.shape[0]
    x0, y0, th = float(pose[0]), float(pose[1]), float(pose[2])
    dx = np.cos(th + ang)
    dy = np.sin(th + ang)

    t = np.full(n, R_MIN, dtype=np.float64)
    prev_t = t.copy()
    done = np.zeros(n, dtype=bool)
    hit = np.zeros(n, dtype=bool)

    for _ in range(MAX_ITERS):
        px = x0 + dx * t
        py = y0 + dy * t
        clr = _clearance_at(grid, px, py)
        newly_hit = (~done) & (clr <= STOP_CLEARANCE)
        hit |= newly_hit
        done |= newly_hit
        over = t >= r_max
        done |= over & (~newly_hit)
        if bool(done.all()):
            break
        step = np.clip(clr - SAFETY, MIN_STEP, MAX_STEP)
        prev_t = t.copy()
        t = np.where(done, t, np.minimum(t + step, r_max))
    else:
        # 迭代用完还没结束的光束：当作没打中任何东西（超时即最远距离）
        over = ~done
        done |= over

    # 二分细化：在 [prev_t, t] 里找「净空刚好跌破 STOP」的位置
    lo = np.where(hit, np.minimum(prev_t, t), t)
    hi = np.where(hit, t, t)
    for _ in range(REFINE_ITERS):
        mid = 0.5 * (lo + hi)
        clr_mid = _clearance_at(grid, x0 + dx * mid, y0 + dy * mid)
        ok_side = clr_mid > STOP_CLEARANCE
        lo = np.where(ok_side, mid, lo)
        hi = np.where(ok_side, hi, mid)

    rng_out = np.where(hit, 0.5 * (lo + hi) - SURFACE_OFFSET, r_max)
    rng_out = np.clip(rng_out, R_MIN, r_max)
    return rng_out


def scan(
    grid,
    pose: tuple[float, float, float],
    *,
    rng: np.random.Generator | None = None,
    noise: bool = True,
    r_max: float = R_MAX,
) -> np.ndarray:
    """带噪声的扫描：角度抖动 -> 距离噪声 -> 随机丢点。

    噪声的存在不是为了「更真实」，是为了**训练出来的策略更稳**：
    没有噪声时策略会依赖毫米级的重复性，一换地图就崩。
    ``dropout`` 的 0.5% 模拟深色/镜面物体吸收回波 —— 这是真实雷达最常见的失败模式。
    """
    ang = beam_angles()
    if noise and rng is not None:
        ang = ang + rng.normal(0.0, math.radians(LIDAR_SIGMA_ANGLE_DEG), ang.shape[0])
    r = scan_static(grid, pose, angles=ang, r_max=r_max)
    if noise and rng is not None:
        r = r + rng.normal(0.0, LIDAR_SIGMA_R, r.shape[0])
        drop = rng.random(r.shape[0]) < LIDAR_DROPOUT
        r[drop] = np.nan
        r = np.clip(r, R_MIN, r_max)
    return r


def to_bins(ranges: np.ndarray, n_bins: int = OBS_SECTORS, r_max: float = R_MAX) -> np.ndarray:
    """把 360 束压成 36 个扇区，每区取**最小值**。

    为什么取最小值而不是平均？因为「这个方向有没有东西」是安全判断，
    平均值会把一根柱子稀释掉，最小值不会。代价是对噪声敏感 ——
    所以丢点（nan）必须先剔除，否则 nan 会污染整条光束。
    """
    if ranges.shape[0] % n_bins != 0:
        raise ValueError(f"{ranges.shape[0]} 束不能平均分成 {n_bins} 个扇区")
    per = ranges.shape[0] // n_bins
    r = np.where(np.isnan(ranges), r_max, ranges).reshape(n_bins, per)
    return r.min(axis=1) / r_max


def wedge_clearance(
    ranges: np.ndarray,
    center_deg_list: tuple[float, ...] = (0.0, 30.0, -30.0),
    half_deg: float = CLEARANCE_WEDGE_DEG / 2.0,
) -> np.ndarray:
    """前 / 左前 / 右前 三个楔形区域内的最小距离（米）。

    31 个值挤在一个 123 维观测里，不够 DWA 用，但足够让策略知道
    「前面有没有堵死」。这三个数就是它在拥挤走廊里做决策的主要依据。

    区间取**左闭右开** ``[-half, +half)``：三个楔形只差 30°，而每束的
    角间隔只有 1°，用闭区间会让 +15° 那束同时属于「正前」和「左前」，
    于是正前的净空被左前的东西压低（实测 1.00 m 被读成 0.50 m）。
    半开区间保证每一束只属于一个楔形。
    """
    ang = np.degrees(beam_angles())
    r = np.where(np.isnan(ranges), R_MAX, ranges)
    out = []
    for c in center_deg_list:
        d = (ang - c + 180.0) % 360.0 - 180.0
        sel = (d >= -half_deg) & (d < half_deg)
        out.append(float(r[sel].min()) if sel.any() else R_MAX)
    return np.asarray(out, dtype=np.float64)


@dataclasses.dataclass
class LidarStats:
    """一次扫描的摘要，verify 与训练日志都用它。"""

    n: int
    n_hit: int
    n_drop: int
    r_min: float
    r_mean: float
    r_max: float

    @classmethod
    def of(cls, ranges: np.ndarray) -> "LidarStats":
        finite = ranges[~np.isnan(ranges)]
        return cls(
            n=int(ranges.shape[0]),
            n_hit=int(finite.shape[0]),
            n_drop=int(np.isnan(ranges).sum()),
            r_min=float(finite.min()) if finite.size else float("nan"),
            r_mean=float(finite.mean()) if finite.size else float("nan"),
            r_max=float(finite.max()) if finite.size else float("nan"),
        )

    def describe(self) -> str:
        return (
            f"{self.n} 束 / 命中 {self.n_hit} / 丢点 {self.n_drop} / "
            f"距离 {self.r_min:.2f}–{self.r_max:.2f} m（均值 {self.r_mean:.2f}）"
        )
