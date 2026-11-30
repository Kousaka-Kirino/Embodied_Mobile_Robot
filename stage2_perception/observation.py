"""
阶段 2 · 观测拼接：把传感器变成 123 个数字。

这是整个项目的「契约中心」。策略网络只认识这个向量；
环境、评测、可视化、归一化全部依赖它的**每一位的含义固定不变**。
改一位，所有跑过的实验就不可比 —— 所以这份布局写死在 ``config.py`` 里，
这里只负责按布局填数。

123 维是怎么来的::

    0        d_g / 12                  目标距离（米 -> 0..1）
    1..2     sin θ_g, cos θ_g          目标方位（车体系，相对车头的夹角）
    3..4     v/V_MAX, ω/W_MAX          当前速度（策略需要知道自己多快）
    5..6     a_{t-1}                   上一步动作（让动作更平滑）
    7..114   3 帧 × 36 扇区            激光，每帧 36 个扇区的最小距离
    115..117 前 / 左前 / 右前 30° 净空
    118      语义非空占比（标量）       视觉的全部带宽
    119      行人数 / 5
    120..121 最近行人的 sin/cos 方位
    122      全局最近距离 / 1 m

三个设计决定，都值得被追问
--------------------------
1. **为什么激光要 3 帧？** 单帧 LiDAR 只是「距离」，看不出「靠近的速度」。
   一个 3 m/s 走过来的行人，在两帧间距离差 0.6 m —— 这 0.6 m 才是
   「该躲还是该等」的关键。所以每帧 36 个扇区，堆 3 帧。
2. **为什么目标用 sin/cos 而不是角度？** 角度在 ±π 处不连续，
   网络会把「差一点点」当成「差一整个圆」。sin/cos 把圆嵌进二维平面，
   距离度量才连续 —— 这一条在阶段 0 的 ``wrap_angle`` 就埋下了伏笔。
3. **为什么视觉只有一个标量？** 因为这一阶段还没有语义分割器。
   先给一个标量，阶段 9 再换成真正的语义图 —— 那时你才能诚实地回答
   「视觉到底带来了多少」。
"""
from __future__ import annotations

import collections
import dataclasses

import numpy as np

from stage0_env.config import (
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
    SEM_EMPTY,
    V_MAX,
    W_MAX,
)
from stage0_env.kinematics import STATE_DIM, STH, SV, SW, SX, SY, wrap_angle
from stage2_perception import lidar
from stage2_perception.camera import sem_ratio

#: 各字段在观测向量里的区间（含左端、不含右端）。打印和 verify 都用它。
OBS_SLICES: dict[str, tuple[int, int]] = {
    "d_g": (OBS_IDX_DG, OBS_IDX_DG + 1),
    "sin/cos θ_g": (OBS_IDX_SIN_THETA, OBS_IDX_COS_THETA + 1),
    "v/ω": (OBS_IDX_V, OBS_IDX_W + 1),
    "上一步动作": (OBS_IDX_PREV_ACTION, OBS_IDX_PREV_ACTION + 2),
    "激光 3×36": (OBS_IDX_LIDAR_BINS, OBS_IDX_LIDAR_BINS + OBS_HISTORY * OBS_SECTORS),
    "前向净空": (OBS_IDX_CLEARANCE, OBS_IDX_CLEARANCE + 3),
    "语义占比": (OBS_IDX_SEM_RATIO, OBS_IDX_SEM_RATIO + 1),
    "行人数": (OBS_IDX_PED_COUNT, OBS_IDX_PED_COUNT + 1),
    "行人方位": (OBS_IDX_PED_BEARING, OBS_IDX_PED_BEARING + 2),
    "最近距离": (OBS_IDX_MIN_RANGE, OBS_IDX_MIN_RANGE + 1),
}


@dataclasses.dataclass
class PedFeatures:
    """行人的两个特征：数量、最近那个的方位与距离。"""

    count: int
    dist: float
    bearing: float

    @classmethod
    def from_peds(cls, peds: np.ndarray | None, state: np.ndarray) -> "PedFeatures":
        if peds is None or len(peds) == 0:
            return cls(0, LIDAR_R_MAX, 0.0)
        p = np.atleast_2d(np.asarray(peds, dtype=np.float64))[:, :2]
        dx = p[:, 0] - state[SX]
        dy = p[:, 1] - state[SY]
        d = np.hypot(dx, dy)
        k = int(np.argmin(d))
        bearing = wrap_angle(float(np.arctan2(dy[k], dx[k])) - float(state[STH]))
        return cls(int(p.shape[0]), float(d[k]), bearing)


class ObservationBuilder:
    """有状态的观测构造器 —— 因为它要记住过去两帧的激光。

    用法::

        ob = ObservationBuilder()
        ob.reset(state, ranges)              # episode 开始：用当前帧填满历史
        obs = ob.build(state, goal, prev_action, ranges, sem=sem, peds=peds)
    """

    def __init__(self) -> None:
        self._hist: collections.deque[np.ndarray] = collections.deque(maxlen=OBS_HISTORY)

    # ------------------------------------------------------------------ 历史
    def reset(self, ranges: np.ndarray) -> None:
        """用**当前帧**填满历史，而不是用 0。

        用 0 填充的隐藏代价：episode 前两步的「历史」看起来像「三面都是墙」，
        策略会学到一个错误的开机行为。用当前帧填满等于告诉它「没动」。
        """
        bins = lidar.to_bins(ranges, OBS_SECTORS)
        self._hist.clear()
        for _ in range(OBS_HISTORY):
            self._hist.append(bins.copy())

    def _push(self, ranges: np.ndarray) -> np.ndarray:
        bins = lidar.to_bins(ranges, OBS_SECTORS)
        self._hist.append(bins)
        while len(self._hist) < OBS_HISTORY:  # 首次调用前没 reset 的兜底
            self._hist.appendleft(bins.copy())
        return np.concatenate(list(self._hist))  # 旧 -> 新

    # ------------------------------------------------------------------ 构造
    def build(
        self,
        state: np.ndarray,
        goal: tuple[float, float],
        prev_action: np.ndarray,
        ranges: np.ndarray,
        *,
        sem: np.ndarray | None = None,
        peds: np.ndarray | None = None,
    ) -> np.ndarray:
        """返回 ``(123,)`` 的 float32 观测。所有分量都在 [-1, 1] 或 [0, 1]。"""
        obs = np.zeros(OBS_DIM, dtype=np.float32)

        # 0..2 目标
        dx = float(goal[0]) - float(state[SX])
        dy = float(goal[1]) - float(state[SY])
        d_g = float(np.hypot(dx, dy))
        theta_g = wrap_angle(float(np.arctan2(dy, dx)) - float(state[STH]))
        obs[OBS_IDX_DG] = min(d_g / OBS_DG_SCALE, 1.0)
        obs[OBS_IDX_SIN_THETA] = float(np.sin(theta_g))
        obs[OBS_IDX_COS_THETA] = float(np.cos(theta_g))

        # 3..4 自身速度
        obs[OBS_IDX_V] = float(np.clip(float(state[SV]) / V_MAX, -1.0, 1.0))
        obs[OBS_IDX_W] = float(np.clip(float(state[SW]) / W_MAX, -1.0, 1.0))

        # 5..6 上一步动作
        pa = np.asarray(prev_action, dtype=np.float64).reshape(-1)
        n_pa = min(pa.shape[0], 2)
        obs[OBS_IDX_PREV_ACTION: OBS_IDX_PREV_ACTION + n_pa] = np.clip(pa[:n_pa], -1.0, 1.0)

        # 7..114 激光 3 帧
        obs[OBS_IDX_LIDAR_BINS: OBS_IDX_CLEARANCE] = self._push(ranges)

        # 115..117 前向三楔形净空
        wedges = lidar.wedge_clearance(ranges)
        obs[OBS_IDX_CLEARANCE: OBS_IDX_CLEARANCE + 3] = np.clip(wedges / OBS_CLEARANCE_REF, 0.0, 1.0)

        # 118 语义占比
        if sem is not None:
            obs[OBS_IDX_SEM_RATIO] = float(np.clip(sem_ratio(sem), 0.0, 1.0))

        # 119..121 行人
        pf = PedFeatures.from_peds(peds, state)
        obs[OBS_IDX_PED_COUNT] = min(pf.count / OBS_PED_COUNT_SCALE, 1.0)
        obs[OBS_IDX_PED_BEARING] = float(np.sin(pf.bearing))
        obs[OBS_IDX_PED_BEARING + 1] = float(np.cos(pf.bearing))

        # 122 最近距离（不含 nan）
        finite = ranges[~np.isnan(ranges)]
        r_min = float(finite.min()) if finite.size else LIDAR_R_MAX
        obs[OBS_IDX_MIN_RANGE] = float(np.clip(r_min / OBS_CLEARANCE_REF, 0.0, 1.0))

        return obs


def describe_obs(obs: np.ndarray) -> str:
    """把一条观测打印成人能读的几行 —— 调试时最常用的工具。"""
    lines = []
    for name, (a, b) in OBS_SLICES.items():
        vals = np.asarray(obs[a:b])
        if vals.size <= 3:
            body = " ".join(f"{v:+.3f}" for v in vals)
        else:
            body = f"{vals.min():.3f}..{vals.max():.3f}（{vals.size} 维）"
        lines.append(f"  {a:3d}-{b-1:3d} {name:<10s} {body}")
    return "\n".join(lines)


__all__ = ["OBS_SLICES", "ObservationBuilder", "PedFeatures", "describe_obs", "STATE_DIM", "SEM_EMPTY"]
