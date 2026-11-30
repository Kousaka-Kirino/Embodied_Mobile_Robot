"""
阶段 6 · 用 A* 路径长度当势函数（引导塑形）

为什么欧氏距离不够
------------------
奖励里的进度项 ``γφ' − φ`` 需要一个「离目标还有多远」的度量。最自然的选择是
欧氏距离，但在地图里它不是「路有多远」：目标在墙后面时，欧氏距离的局部梯度
指向墙，而不是指向那扇门。策略沿梯度走，只会贴着墙磨 —— 实测就是这样：
欧氏势训练 200k 步，成功率卡在 0%–20%，明明是「近处会走、远处原转圈」，
而 ``d0 > 12 m`` 的图全部超时。

A* 给出的最短路径长度才是「路有多远」。于是这里做了一件很常见的事：
**离线规划器的输出只用来做奖励塑形，不进观测**。策略仍然只看 360 束激光、
速度、目标方位这些本地信息；它要自己学会沿着走廊走、绕开家具。

塑形仍然满足 PBRS 的形式：``φ(s) = −(s_along_path + |lateral|) / L`` ∈ [−1, 0]，
其中 ``s_along_path`` 是投影到路径上的弧长。乘上 ``R_PROGRESS_SCALE`` 之后
最优策略不变（Ng et al. 1999），变的只是「梯度指得对不对」。

为什么用 ``s + |lat|`` 而不是只用 ``s``
--------------------------------------
只用 ``s`` 时，横着偏离路径 2 m 与贴在路径上没有区别（只要投影点不变）。
加上横向偏差让「贴着走廊中心走」比「擦着墙走」更值钱，也顺便解决了
路径自交时投影点跳变的问题（跳变会被 |lat| 惩罚）。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PathPotential:
    """把一条折线路径变成势函数。

    Attributes:
        path: ``(M, 2)`` 世界坐标的折线。
        cum: ``(M,)`` 每个顶点的累计弧长。
        length: 总弧长（米）。
    """

    path: np.ndarray
    cum: np.ndarray
    length: float

    @classmethod
    def from_path(cls, path: np.ndarray, *, min_length: float = 1.0) -> "PathPotential | None":
        """构造；路径太短（< ``min_length``）或点数不足时返回 ``None``（调用方退回欧氏势）。"""
        pts = np.asarray(path, dtype=float)
        if pts.ndim != 2 or pts.shape[0] < 2:
            return None
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        if cum[-1] < min_length:
            return None
        return cls(path=pts, cum=cum, length=float(cum[-1]))

    def project(self, xy: np.ndarray | tuple[float, float]) -> tuple[float, float]:
        """把点投影到折线，返回 ``(弧长坐标, 横向偏差)``。"""
        p = np.asarray(xy, dtype=float)[:2]
        a = self.path[:-1]
        ab = self.path[1:] - a
        rel = p - a
        denom = np.einsum("nk,nk->n", ab, ab)
        t = np.einsum("nk,nk->n", rel, ab) / np.maximum(denom, 1e-12)
        t = np.clip(t, 0.0, 1.0)
        proj = a + t[:, None] * ab
        dist = np.linalg.norm(p - proj, axis=1)
        k = int(np.argmin(dist))
        # 第 k 段的起点弧长 + 段内位置
        s = float(self.cum[k] + t[k] * np.sqrt(max(denom[k], 0.0)))
        return s, float(dist[k])

    def value(self, xy: np.ndarray | tuple[float, float]) -> float:
        """势函数值，值域 ``[-1, 0]``：起点处约 -1，终点处 0。

        方向必须与欧氏势一致（越来越靠近目标时势**上升**到 0），
        否则 ``γφ' − φ`` 会把「往回走」算成进步。第一版就写反了：
        ``−(s+lat)/L`` 让起点是 0、终点是 −1，训练出来的回报一路为负
        （20k 步时 ep_rew −15），策略被奖励着往起点退。
        """
        s, lat = self.project(xy)
        return min(1.0, (s + lat) / self.length) - 1.0

    def describe(self) -> str:
        return f"路径势：{self.path.shape[0]} 个顶点、{self.length:.2f} m"


__all__ = ["PathPotential"]
