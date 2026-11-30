"""
阶段 12 · 语义区域：把「地图上的坐标」变成「人说的房间」

为什么需要这一层
----------------
前面所有阶段的成功判据都是「走到某个坐标」。但真正让人听懂的部分是
「去厨房」——这句话里既有**语义**（哪块区域是厨房），又有**任务**（去哪、到了算完）。
这一阶段补上语义层，并在文档里说清楚它的边界：

> 这里的区域是**规则划分**（2×2 象限 + 名字），不是视觉识别出来的房间。
> 它证明的是「语言 → 区域 → 目标点 → 规划 → 执行」这条链路能通，
> 不是「机器人看懂了家」。

区域怎么定
----------
1. 把地图按 2×2 切成四块；
2. 每块里取**可通行格**（净空 ≥ 车半径）的质心，作为该区域的「门口点」；
3. 如果某块的可通行面积占比低于 3%，就标成「空区」，不参与语言映射——
   否则「去厨房」会指到一个墙里。

名字与颜色的对应是固定表，``ZONE_NAMES`` 里改一处即可。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from stage0_env.config import GRID_RES, ROBOT_RADIUS
from stage1_maps.grid import GridMap

#: 四个区域的显示名与颜色（颜色给图用）。顺序 = 象限顺序：左上、右上、左下、右下。
ZONE_SPECS: tuple[tuple[str, str], ...] = (
    ("厨房", "#e07b39"),
    ("客厅", "#1f6fd0"),
    ("卧室", "#8e5bd1"),
    ("书房", "#2e9e5b"),
)
#: 可通行面积占比低于这个值的象限视为「空区」。
MIN_ZONE_FRACTION = 0.03


@dataclass(frozen=True)
class Zone:
    """一个语义区域：名字、颜色、矩形范围（格坐标）与代表点（世界坐标）。"""

    name: str
    color: str
    x0: int
    y0: int
    x1: int
    y1: int
    center: tuple[float, float]
    n_free: int
    fraction: float

    def contains_cell(self, ix: int, iy: int) -> bool:
        return self.x0 <= ix < self.x1 and self.y0 <= iy < self.y1

    def describe(self) -> str:
        return (
            f"{self.name}：x[{self.x0 * GRID_RES:.1f}, {self.x1 * GRID_RES:.1f}] "
            f"y[{self.y0 * GRID_RES:.1f}, {self.y1 * GRID_RES:.1f}]、"
            f"代表点 ({self.center[0]:.2f}, {self.center[1]:.2f})、可通行 {self.fraction:.0%}"
        )


def _quadrant_bounds(grid: GridMap) -> list[tuple[int, int, int, int]]:
    """把地图切成四块，返回格坐标范围（左闭右开）。"""
    mx, my = grid.nx // 2, grid.ny // 2
    return [
        (0, my, mx, grid.ny),  # 左上
        (mx, my, grid.nx, grid.ny),  # 右上
        (0, 0, mx, my),  # 左下
        (mx, 0, grid.nx, my),  # 右下
    ]


def zone_map(grid: GridMap, *, margin: float = 0.0) -> list[Zone]:
    """按 2×2 象限划出四个语义区域；空区也会返回，但 ``fraction`` 很低。"""
    traversable = grid.dist >= ROBOT_RADIUS + margin
    zones: list[Zone] = []
    for (name, color), (x0, y0, x1, y1) in zip(ZONE_SPECS, _quadrant_bounds(grid)):
        block = traversable[y0:y1, x0:x1]
        n_free = int(block.sum())
        total = max(1, block.size)
        fraction = n_free / total
        if n_free > 0:
            ys, xs = np.nonzero(block)
            # 取「离该块质心最近的可通行格」，比直接取均值更不容易落在墙里
            cx, cy = float(xs.mean()), float(ys.mean())
            idx = int(np.argmin((xs - cx) ** 2 + (ys - cy) ** 2))
            gx, gy = x0 + int(xs[idx]), y0 + int(ys[idx])
            center = ((gx + 0.5) * GRID_RES, (gy + 0.5) * GRID_RES)
        else:
            center = ((x0 + x1) / 2.0 * GRID_RES, (y0 + y1) / 2.0 * GRID_RES)
        zones.append(
            Zone(
                name=name,
                color=color,
                x0=x0,
                y0=y0,
                x1=x1,
                y1=y1,
                center=center,
                n_free=n_free,
                fraction=float(fraction),
            )
        )
    return zones


def usable_zones(zones: list[Zone]) -> list[Zone]:
    """过滤掉空区，返回能作为语言目标的区域。"""
    return [z for z in zones if z.fraction >= MIN_ZONE_FRACTION and z.n_free > 0]


def zone_at(zones: list[Zone], x: float, y: float, grid: GridMap) -> Zone | None:
    """世界坐标 → 所属区域（按格坐标判断；不在任何区域里返回 None）。"""
    ix, iy = grid.cell_of(x, y)
    for zone in zones:
        if zone.contains_cell(int(ix), int(iy)):
            return zone
    return None


def nearest_zone(zones: list[Zone], x: float, y: float) -> Zone:
    """离给定点最近的区域（用代表点的欧氏距离），总是返回一个。"""
    if not zones:
        raise ValueError("没有可用区域")
    return min(zones, key=lambda z: (z.center[0] - x) ** 2 + (z.center[1] - y) ** 2)


def describe_zones(zones: list[Zone]) -> str:
    usable = usable_zones(zones)
    head = f"{len(zones)} 个象限、{len(usable)} 个可作为目标"
    body = "；".join(f"{z.name}({z.center[0]:.1f},{z.center[1]:.1f})" for z in usable)
    return f"{head}：{body}"


def _hex_to_rgb(color: str) -> tuple[float, float, float]:
    color = color.lstrip("#")
    return tuple(int(color[i : i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore[return-value]


def zone_overlay(grid: GridMap, zones: list[Zone], *, alpha: float = 0.16) -> np.ndarray:
    """生成 (ny, nx, 4) 的 RGBA 覆盖层：**只在空地上色**，墙与家具保持原样。

    直接给矩形填半透明色会把墙一起染淡（也把墙上的黑色重心压掉），
    看起来像「地图变浅了」。改成按格上色以后，墙还是墙，区域只是底色。
    """
    rgba = np.zeros((grid.ny, grid.nx, 4), dtype=np.float32)
    for zone in zones:
        rgb = _hex_to_rgb(zone.color)
        block = rgba[zone.y0 : zone.y1, zone.x0 : zone.x1]
        free = grid.free[zone.y0 : zone.y1, zone.x0 : zone.x1]
        a = alpha if zone.fraction >= MIN_ZONE_FRACTION else alpha * 0.35
        block[free, 0] = rgb[0]
        block[free, 1] = rgb[1]
        block[free, 2] = rgb[2]
        block[free, 3] = a
    return rgba


__all__ = [
    "MIN_ZONE_FRACTION",
    "ZONE_SPECS",
    "Zone",
    "describe_zones",
    "nearest_zone",
    "usable_zones",
    "zone_at",
    "zone_map",
    "zone_overlay",
]
