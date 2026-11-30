"""
阶段 1 · 包入口。

这个包只回答一个问题：**给一个种子，造一张「保证走得通」的地图。**

模块地图
--------
    grid.py     栅格数据结构 + 距离场 + 坐标换算        （被所有阶段使用）
    graph.py    8 连通、连通块、Dijkstra（真值基线）    （S4 的 A* 拿它对照）
    mapgen.py   三种风格 + 五条约束 + 批量缓存          （S6 起的环境直接吃缓存）
    render.py   把地图/距离场/掩码画出来               （报告里的图）

最小用法::

    from stage1_maps.mapgen import make_map
    spec = make_map(seed=0, difficulty="medium")
    spec.grid.free, spec.start, spec.goal, spec.grid.dist
"""
from __future__ import annotations

from stage1_maps.grid import (
    KIND_FREE,
    KIND_FURNITURE,
    KIND_WALL,
    GridMap,
    disks_mask,
)
from stage1_maps.mapgen import (
    CACHE_VERSION,
    CLEARANCE_MARGIN,
    MapSpec,
    build_cache,
    cache_path,
    get_maps,
    load_cache,
    make_map,
)

__all__ = [
    "KIND_FREE",
    "KIND_WALL",
    "KIND_FURNITURE",
    "GridMap",
    "disks_mask",
    "MapSpec",
    "make_map",
    "build_cache",
    "load_cache",
    "get_maps",
    "cache_path",
    "CLEARANCE_MARGIN",
    "CACHE_VERSION",
]
