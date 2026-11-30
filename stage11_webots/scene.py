"""
阶段 11 · 把 2D 栅格地图翻成 Webots 世界文件

核心不是「会写 .wbt」，而是**矩形合并**：一张 400×400 的栅格如果一格一块 Box，
Webots 打开就要建十几万个节点，加载几分钟、渲染个位数帧率。
把相邻格子合并成尽量少的矩形之后，同一个房间通常只剩 20–60 个 Box。

合并算法（贪心、两遍）
----------------------
1. 逐行把连续的可占据格压成「水平段」；
2. 相邻两行的段如果左右端点完全一致，就并成同一个矩形；
3. 端点不一致就收口，开新矩形。

这个算法不保证矩形数最少（那是精确覆盖问题），但对「轴对齐的墙」几乎总是最优或
接近最优，而且实现只有二十行、可逐块验证（见 ``verify_stage11.py`` 的「面积守恒」与
「逐格覆盖」两项）。
"""
from __future__ import annotations

import numpy as np

from stage0_env.config import GRID_RES, LIDAR_BEAMS, SIM_DT
from stage1_maps.grid import KIND_FURNITURE, KIND_WALL, GridMap

#: 墙高（米）。相机与激光都在 1 m 以下，这个高度足够挡住视线。
WALL_HEIGHT = 0.8
#: 家具高度（米）。比墙矮，视觉上能区分，但不影响 2D 碰撞。
FURNITURE_HEIGHT = 0.5
#: 地面边长（米）。取地图边长 + 2 m 余量，避免车开到边缘看到「世界之外」。
FLOOR_MARGIN = 2.0


def row_runs(row: np.ndarray) -> list[tuple[int, int]]:
    """一行布尔数组里的连续 True 段，返回 ``[(x0, x1), ...]``（左闭右开）。"""
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for x, filled in enumerate(row):
        if filled and start is None:
            start = x
        elif not filled and start is not None:
            runs.append((start, x))
            start = None
    if start is not None:
        runs.append((start, len(row)))
    return runs


def merge_rectangles(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    """把布尔掩码合并成矩形列表，元素是 ``(x0, y0, x1, y1)``（左闭右开，格坐标）。"""
    height = mask.shape[0]
    open_rects: dict[tuple[int, int], int] = {}
    rects: list[tuple[int, int, int, int]] = []
    for y in range(height + 1):
        runs = set(row_runs(mask[y])) if y < height else set()
        for key in list(open_rects):
            if key not in runs:
                rects.append((key[0], open_rects.pop(key), key[1], y))
        for key in runs:
            if key not in open_rects:
                open_rects[key] = y
    return rects


def rect_area(rects: list[tuple[int, int, int, int]]) -> int:
    """矩形总面积（格数）。"""
    return sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in rects)


def _box(x0: int, y0: int, x1: int, y1: int, height: float, *, color: str, name: str) -> str:
    """把格坐标矩形写成一个 Solid + Box 节点。"""
    cx = (x0 + x1) / 2.0 * GRID_RES
    cy = (y0 + y1) / 2.0 * GRID_RES
    sx = (x1 - x0) * GRID_RES
    sy = (y1 - y0) * GRID_RES
    return f"""  Solid {{
    translation {cx:.4f} {cy:.4f} {height / 2.0:.4f}
    name "{name}"
    children [
      Shape {{
        appearance PBRAppearance {{ baseColor {color} roughness 0.85 }}
        geometry Box {{ size {sx:.4f} {sy:.4f} {height:.4f} }}
      }}
    ]
    boundingObject Box {{ size {sx:.4f} {sy:.4f} {height:.4f} }}
  }}"""


def world_text(
    grid: GridMap,
    *,
    robot_pose: tuple[float, float, float] = (0.0, 0.0, 0.0),
    goal_xy: tuple[float, float] | None = None,
    title: str = "EMR",
) -> str:
    """生成完整 ``.wbt`` 文本。

    ``robot_pose`` 是 ``(x, y, yaw)``，单位米与弧度；世界坐标与栅格坐标同向
    （x 向右、y 向上），所以不需要翻转——这一点在 ``bridge.py`` 的注释里单独说明，
    因为 Webots 的地图平面是 x-y、竖直方向是 z，和很多 3D 工具的 y-up 习惯相反。
    """
    walls = merge_rectangles(grid.kind == KIND_WALL)
    furniture = merge_rectangles(grid.kind == KIND_FURNITURE)
    nodes = [_box(*r, WALL_HEIGHT, color="0.16 0.16 0.19", name=f"wall_{i}") for i, r in enumerate(walls)]
    nodes += [
        _box(*r, FURNITURE_HEIGHT, color="0.55 0.57 0.6", name=f"furn_{i}")
        for i, r in enumerate(furniture)
    ]
    if goal_xy is not None:
        gx, gy = goal_xy
        nodes.append(
            f"""  Solid {{
    translation {gx:.4f} {gy:.4f} 0.02
    name "goal"
    children [
      Shape {{
        appearance PBRAppearance {{ baseColor 0.13 0.62 0.33 roughness 0.5 }}
        geometry Cylinder {{ radius 0.25 height 0.04 }}
      }}
    ]
  }}"""
        )
    x, y, yaw = robot_pose
    floor = grid.nx * GRID_RES + 2.0 * FLOOR_MARGIN
    return f"""#VRML_SIM R2023b utf8
# 由 stage11_webots/scene.py 生成，请勿手改；地图来自 stage1_maps
WorldInfo {{
  title "{title}"
  basicTimeStep {SIM_DT * 1000.0:.1f}
  coordinateSystem "ENU"
  info [ "栅格 {grid.nx}×{grid.ny}、分辨率 {GRID_RES} m", "{len(walls)} 个墙矩形 + {len(furniture)} 个家具矩形" ]
}}
Viewpoint {{
  orientation -0.577 0.577 0.577 2.094
  position {floor * 0.7:.2f} {-floor * 0.7:.2f} {floor * 0.9:.2f}
}}
TexturedBackground {{}}
TexturedBackgroundLight {{}}
RectangleArena {{
  floorSize {floor:.2f} {floor:.2f}
  floorAppearance PBRAppearance {{ baseColor 0.82 0.84 0.86 roughness 0.9 }}
}}
EMRRobot {{
  translation {x:.4f} {y:.4f} 0.0
  rotation 0 0 1 {yaw:.6f}
  controller "<extern>"
  supervisor TRUE
}}
{chr(10).join(nodes)}
"""


def parse_world(text: str) -> dict[str, float]:
    """抽出世界文件的几个关键数字，供验收比对。"""
    import re

    def one(pattern: str) -> float:
        found = re.search(pattern, text)
        if found is None:
            raise ValueError(f"世界文件里找不到 {pattern!r}")
        return float(found.group(1))

    return {
        "basic_time_step": one(r"basicTimeStep ([0-9.]+)"),
        "n_wall_nodes": float(len(re.findall(r'name "wall_', text))),
        "n_furniture_nodes": float(len(re.findall(r'name "furn_', text))),
        "n_robot_nodes": float(len(re.findall(r"EMRRobot \{", text))),
        "floor_size": one(r"floorSize ([0-9.]+)"),
        "n_boxes": float(len(re.findall(r"geometry Box \{", text))),
    }


def describe_scene(grid: GridMap, text: str) -> str:
    """一行摘要：矩形数、节点数、文件大小。"""
    values = parse_world(text)
    return (
        f"{grid.nx}×{grid.ny} 格 → {int(values['n_wall_nodes'])} 墙 + "
        f"{int(values['n_furniture_nodes'])} 家具矩形、"
        f"{len(text) / 1024.0:.1f} KB、basicTimeStep {values['basic_time_step']:.1f} ms"
    )


__all__ = [
    "FURNITURE_HEIGHT",
    "FLOOR_MARGIN",
    "WALL_HEIGHT",
    "describe_scene",
    "merge_rectangles",
    "parse_world",
    "rect_area",
    "row_runs",
    "world_text",
]
