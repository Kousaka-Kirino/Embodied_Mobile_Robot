"""
阶段 1 · 栅格地图：把「世界」变成一张可以查的表格。

为什么用栅格？
    连续几何（多边形、线段）做碰撞检测需要「点在不在多边形里」，
    而机器人每走一步要问几十次这个问题。栅格把这个问题变成**一次数组查表**：
    ``free[iy, ix]``。代价是精度 —— 5 厘米一格，比车半径小 4 倍，够用。

本模块的三件东西
----------------
1. :class:`GridMap` —— 地图本身（free 掩码 + 类型掩码 + 距离场）
2. 世界坐标 <-> 栅格坐标的换算（``cell_of`` / ``world_of``）
3. 距离场 ``distance_field`` —— 每个自由格到最近障碍的距离（米）。
   它同时是：碰撞判据、奖励里的净空项、规划器的膨胀图、可视化。

坐标约定（和阶段 0 一致，别记混）
--------------------------------
- 世界系：+x 向右，+y 向上，原点在地图左下角。
- 数组下标：``free[iy, ix]``，``iy=0`` 对应 ``y ∈ [0, res)``。
- 格心坐标：``x = (ix + 0.5) * res``。**不是** ``ix * res`` ——
  差半个格子（2.5 厘米），在 0.22 米的车身上看不出来，在「离墙 0.25 米」
  的判据上就是 10% 的误差。

为什么距离场要预先算一次？
    ``scipy.ndimage.distance_transform_edt`` 是 C 实现的精确欧氏距离变换，
    400×400 实测约 5 毫秒。每次碰撞检测都重算是浪费；每张地图算一次，
    存成 ``float32``（400×400×4B = 640KB），后面所有阶段共享。
"""
from __future__ import annotations

import dataclasses
import pathlib

import numpy as np
from scipy.ndimage import distance_transform_edt

from stage0_env.config import (
    GRID_N,
    GRID_RES,
    MAP_SIZE,
    ROBOT_RADIUS,
    SEM_EMPTY,
    SEM_FURNITURE,
    SEM_WALL,
)

#: 栅格类型掩码的取值。与语义相机共用一套 ID（见 config.SEM_*）。
KIND_FREE = SEM_EMPTY
KIND_WALL = SEM_WALL
KIND_FURNITURE = SEM_FURNITURE


@dataclasses.dataclass
class GridMap:
    """一张二维占据栅格。

    字段
    ----
    free:
        ``(ny, nx)`` 的 bool 数组，True = 可通行。
    kind:
        ``(ny, nx)`` 的 uint8 数组，0 空 / 1 墙 / 2 家具，用来画图和做语义。
    res:
        分辨率（米/格）。
    origin:
        左下角格子的世界坐标下界，默认 (0, 0)。
    """

    free: np.ndarray
    kind: np.ndarray
    res: float = GRID_RES
    origin: tuple[float, float] = (0.0, 0.0)
    _dist: np.ndarray | None = dataclasses.field(default=None, repr=False, compare=False)

    # ------------------------------------------------------------------ 基本属性
    def __post_init__(self) -> None:
        if self.free.shape != self.kind.shape:
            raise ValueError(f"free {self.free.shape} 与 kind {self.kind.shape} 形状不一致")
        if self.free.ndim != 2:
            raise ValueError("地图必须是二维数组")
        self.free = self.free.astype(bool, copy=False)
        self.kind = self.kind.astype(np.uint8, copy=False)

    @property
    def ny(self) -> int:
        return int(self.free.shape[0])

    @property
    def nx(self) -> int:
        return int(self.free.shape[1])

    @property
    def width(self) -> float:
        """地图宽度（米）。"""
        return self.nx * self.res

    @property
    def height(self) -> float:
        """地图高度（米）。"""
        return self.ny * self.res

    @property
    def free_fraction(self) -> float:
        """自由格占比。用来比较不同难度的「拥挤程度」。"""
        return float(self.free.mean())

    # ------------------------------------------------------------------ 坐标换算
    def cell_of(self, x: float, y: float) -> tuple[int, int]:
        """世界坐标 -> 格下标。可能越界，调用方自己用 :meth:`in_bounds` 判断。"""
        ix = int(np.floor((float(x) - self.origin[0]) / self.res))
        iy = int(np.floor((float(y) - self.origin[1]) / self.res))
        return ix, iy

    def world_of(self, ix: int, iy: int) -> tuple[float, float]:
        """格下标 -> 格心世界坐标。"""
        return (
            self.origin[0] + (ix + 0.5) * self.res,
            self.origin[1] + (iy + 0.5) * self.res,
        )

    def in_bounds(self, ix: int, iy: int) -> bool:
        return 0 <= ix < self.nx and 0 <= iy < self.ny

    def in_bounds_xy(self, x: float, y: float) -> bool:
        return (
            self.origin[0] <= x < self.origin[0] + self.width
            and self.origin[1] <= y < self.origin[1] + self.height
        )

    # ------------------------------------------------------------------ 查询
    def is_free_cell(self, ix: int, iy: int) -> bool:
        """越界一律当作「不自由」—— 地图外面是墙，不是虚空。"""
        if not self.in_bounds(ix, iy):
            return False
        return bool(self.free[iy, ix])

    def is_free_xy(self, x: float, y: float) -> bool:
        if not self.in_bounds_xy(x, y):
            return False
        return self.is_free_cell(*self.cell_of(x, y))

    def is_free_points(self, points: np.ndarray) -> np.ndarray:
        """批量查询 ``(N, 2)`` 的点是否落在自由格。"""
        pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
        ix = np.floor((pts[:, 0] - self.origin[0]) / self.res).astype(np.int64)
        iy = np.floor((pts[:, 1] - self.origin[1]) / self.res).astype(np.int64)
        inside = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        out = np.zeros(pts.shape[0], dtype=bool)
        out[inside] = self.free[iy[inside], ix[inside]]
        return out

    # ------------------------------------------------------------------ 距离场
    @property
    def dist(self) -> np.ndarray:
        """每个自由格到最近障碍的距离（米）；障碍格本身为 0。

        第一次访问时计算（约 5 ms），之后缓存。返回的是**只读视图**，
        想改请先 ``.copy()`` —— 这张表被规划器和奖励共用，改坏了很难查。
        """
        if self._dist is None:
            d = distance_transform_edt(self.free) * self.res
            d.setflags(write=False)
            self._dist = d.astype(np.float32)
        return self._dist

    def clearance(self, x: float, y: float) -> float:
        """某点的净空（米）。越界返回 0（等价于「撞墙」）。"""
        ix, iy = self.cell_of(x, y)
        if not self.in_bounds(ix, iy):
            return 0.0
        return float(self.dist[iy, ix])

    def traversable(self, radius: float = ROBOT_RADIUS, margin: float = 0.0) -> np.ndarray:
        """圆心能待的位置掩码：``dist >= radius + margin``。

        这就是「把机器人当成一个圆，问圆心能放哪」的标准做法 —— 比
        「把障碍物膨胀成机器人形状」简单得多，而且对圆形机器人是精确的。
        """
        return self.dist >= (radius + margin)

    # ------------------------------------------------------------------ 构造与存取
    @classmethod
    def from_free(cls, free: np.ndarray, kind: np.ndarray | None = None, res: float = GRID_RES) -> GridMap:
        """从 free 掩码建图；没给 kind 时按 free/墙 推断。"""
        f = np.asarray(free, dtype=bool)
        if kind is None:
            k = np.where(f, np.uint8(KIND_FREE), np.uint8(KIND_WALL))
        else:
            k = np.asarray(kind, dtype=np.uint8)
        return cls(free=f.copy(), kind=k.copy(), res=float(res))

    @classmethod
    def empty(cls, size: float = MAP_SIZE, res: float = GRID_RES) -> GridMap:
        """一整张空白地图（只有外墙）。用来做单元测试的起点。"""
        n = int(round(size / res))
        free = np.ones((n, n), dtype=bool)
        thick = max(1, int(round(0.2 / res)))
        free[:thick, :] = False
        free[-thick:, :] = False
        free[:, :thick] = False
        free[:, -thick:] = False
        kind = np.where(free, np.uint8(KIND_FREE), np.uint8(KIND_WALL))
        return cls(free=free, kind=kind, res=float(res))

    def copy(self) -> GridMap:
        """深拷贝（距离场也一起带过去，避免重复算）。"""
        return GridMap(
            free=self.free.copy(),
            kind=self.kind.copy(),
            res=self.res,
            origin=self.origin,
            _dist=None if self._dist is None else self._dist.copy(),
        )

    # ------------------------------------------------------------------ 保存/读取
    def to_arrays(self) -> dict[str, np.ndarray | float | tuple[float, float]]:
        """压成可存 npz 的形式：free 用位打包（400×400 bool = 20KB → 2.5KB）。"""
        return {
            "free_bits": np.packbits(self.free, axis=None),
            "shape": np.array(self.free.shape, dtype=np.int32),
            "kind": self.kind,
            "res": np.float64(self.res),
            "origin": np.asarray(self.origin, dtype=np.float64),
        }

    @classmethod
    def from_arrays(cls, data: dict[str, np.ndarray]) -> GridMap:
        shape = tuple(int(v) for v in data["shape"])
        n = shape[0] * shape[1]
        free = np.unpackbits(np.asarray(data["free_bits"], dtype=np.uint8))[:n].astype(bool)
        free = free.reshape(shape)
        return cls(
            free=free,
            kind=np.asarray(data["kind"], dtype=np.uint8),
            res=float(data["res"]),
            origin=(float(data["origin"][0]), float(data["origin"][1])),
        )

    def save(self, path: pathlib.Path | str) -> pathlib.Path:
        p = pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, **self.to_arrays())
        return p

    @classmethod
    def load(cls, path: pathlib.Path | str) -> GridMap:
        with np.load(pathlib.Path(path)) as f:
            return cls.from_arrays({k: f[k] for k in f.files})

    # ------------------------------------------------------------------ 统计
    def describe(self) -> str:
        """一行摘要，打印在报告里用。"""
        return (
            f"{self.nx}×{self.ny} 格 / {self.width:.0f}×{self.height:.0f} m / "
            f"自由 {self.free_fraction * 100:.1f}% / 最大净空 {float(self.dist.max()):.2f} m"
        )


def disks_mask(grid: GridMap, center: tuple[float, float], radius: float) -> np.ndarray:
    """返回一个 bool 掩码：以 ``center`` 为心、``radius`` 为半径的圆内的格子。

    只在必要时用（验证 traversable 的正确性、画图）；主循环里请用距离场。
    """
    ix0, iy0 = grid.cell_of(center[0] - radius, center[1] - radius)
    ix1, iy1 = grid.cell_of(center[0] + radius, center[1] + radius)
    ix0, iy0 = max(ix0, 0), max(iy0, 0)
    ix1, iy1 = min(ix1, grid.nx - 1), min(iy1, grid.ny - 1)
    mask = np.zeros((grid.ny, grid.nx), dtype=bool)
    if ix1 < ix0 or iy1 < iy0:
        return mask
    xs = grid.origin[0] + (np.arange(ix0, ix1 + 1) + 0.5) * grid.res
    ys = grid.origin[1] + (np.arange(iy0, iy1 + 1) + 0.5) * grid.res
    dx = xs[None, :] - center[0]
    dy = ys[:, None] - center[1]
    mask[iy0 : iy1 + 1, ix0 : ix1 + 1] = (dx * dx + dy * dy) <= radius * radius
    return mask
