"""
阶段 9 · 融合：把一张预测语义图变成「策略能用的几个数」。

为什么不是「把整张 96×96 图塞进策略」
------------------------------------
观测是 123 维的低维向量，策略网络是 128×128 的 MLP。如果把 9216 个像素直接拼进去：

- 参数从 4 万涨到 100 万，训练样本却只有几十万步 —— 欠拟合；
- 相机 5 Hz、控制 10 Hz，观测维度一变，缓存与归一化全要重做；
- 更难解释：你没法说「策略是因为看到了哪块像素才让路的」。

所以融合层只提取**几何**：把语义图里属于「障碍」的连通块投影回世界系，变成
DWA 能直接吃的圆 ``(x, y, r)``；再把「前方 N 米内有多少非空像素」压成一两个标量特征。
这和真实系统里「感知 → 障碍物列表」的接口完全一致（代价是丢掉了颜色/纹理信息）。

两个容易写错的地方
------------------
1. **像素中心 vs 像素角**：``row=0`` 的像素中心在前方 ``(48−0.5)·0.0625 = 2.969 m``，
   不是 3.0 m。差半格 = 3 cm，看起来无所谓，但它会让「投影 → 反投影」的往返
   误差变成 6 cm，验收里那项 2 cm 的阈值就过不去。
2. **只要 3 米内的块**：远处一个 2 像素的「家具」块可能是噪声，投影回来是一个
   半径 8 cm 的圆，塞给 DWA 会让车莫名其妙地绕。所以按距离截断，并按面积过滤。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from stage0_env.config import BEV_PX, BEV_RES, GRID_RES, ROBOT_RADIUS, SEM_EMPTY, SEM_FURNITURE, SEM_PEDESTRIAN
from stage2_perception.camera import _FWD, _RIGHT

#: 视为「会挡路」的类别。墙不用管 —— 栅格已经给了；行人走 DWA 的动态障碍通道。
OBSTACLE_CLASSES: tuple[int, ...] = (SEM_FURNITURE,)

#: 连通块最小像素数：``6 px`` 对应半径约 ``0.086 m``，再小基本是噪声。
MIN_AREA_PX = 24

#: 只看车周围这个半径内的块（m）。
DETECT_RANGE = 3.0
#: 太近的检测直接丢掉：0.55 m 以内的东西不可能是真障碍（真障碍车早就撞上了），
#: 但分割在机器人脚下很容易把地面阴影判成家具，写进栅格就会把车自己围死。
MIN_DETECT_RANGE = 0.55


@dataclass(frozen=True)
class Detection:
    """一个被识别出来的障碍块（世界系）。"""

    x: float
    y: float
    r: float
    area_px: int
    dist: float
    bearing: float

    def as_row(self) -> np.ndarray:
        return np.array([self.x, self.y, self.r], dtype=np.float64)


def bev_to_world(pose: tuple[float, float, float], row: float, col: float) -> tuple[float, float]:
    """语义图像素坐标 → 世界坐标（用像素中心）。"""
    x0, y0, th = float(pose[0]), float(pose[1]), float(pose[2])
    fwd = (BEV_PX / 2.0 - (row + 0.5)) * BEV_RES
    right = ((col + 0.5) - BEV_PX / 2.0) * BEV_RES
    c, s = np.cos(th), np.sin(th)
    return x0 + c * fwd + s * right, y0 + s * fwd - c * right


def world_to_bev(pose: tuple[float, float, float], xy: tuple[float, float]) -> tuple[float, float]:
    """世界坐标 → 像素坐标（``(row, col)`` 的浮点值，边界外也能算）。"""
    x0, y0, th = float(pose[0]), float(pose[1]), float(pose[2])
    dx, dy = float(xy[0]) - x0, float(xy[1]) - y0
    c, s = np.cos(th), np.sin(th)
    fwd = c * dx + s * dy
    right = s * dx - c * dy
    row = BEV_PX / 2.0 - fwd / BEV_RES - 0.5
    col = right / BEV_RES + BEV_PX / 2.0 - 0.5
    return row, col


def detect_obstacles(
    sem: np.ndarray,
    pose: tuple[float, float, float],
    *,
    classes: tuple[int, ...] = OBSTACLE_CLASSES,
    min_area: int = MIN_AREA_PX,
    max_range: float = DETECT_RANGE,
    radius_margin: float = 0.05,
) -> list[Detection]:
    """把语义图里的障碍块投影成世界系的圆。

    圆心用连通块像素的**中点**（不是质心：质心会被斜切的墙边拉偏），
    半径取「与块面积等效的圆」再加一点余量。
    """
    from scipy.ndimage import find_objects, label

    mask = np.isin(np.asarray(sem), classes)
    if not mask.any():
        return []
    lab, n = label(mask)
    if n == 0:
        return []
    out: list[Detection] = []
    x0, y0 = float(pose[0]), float(pose[1])
    for i, sl in enumerate(find_objects(lab), start=1):
        if sl is None:
            continue
        sub = lab[sl] == i
        area = int(sub.sum())
        if area < min_area:
            continue
        rows, cols = np.nonzero(sub)
        row = float(rows.mean() + sl[0].start)
        col = float(cols.mean() + sl[1].start)
        wx, wy = bev_to_world(pose, row, col)
        dist = float(np.hypot(wx - x0, wy - y0))
        if dist > max_range:
            continue
        r = float(np.sqrt(area * BEV_RES**2 / np.pi)) + radius_margin
        bearing = float(np.arctan2(wy - y0, wx - x0) - float(pose[2]))
        bearing = float((bearing + np.pi) % (2 * np.pi) - np.pi)
        out.append(
            Detection(x=wx, y=wy, r=r, area_px=area, dist=dist, bearing=bearing)
        )
    out.sort(key=lambda d: d.dist)
    return out


def detections_array(dets: list[Detection]) -> np.ndarray:
    """``(M, 3)`` 的 ``(x, y, r)``，直接喂 ``DwaController.step(obstacles=...)``。"""
    if not dets:
        return np.zeros((0, 3), dtype=np.float64)
    return np.array([d.as_row() for d in dets], dtype=np.float64)


def free_ratio(sem: np.ndarray, *, half_width_rows: int = 16) -> float:
    """车正前方（图像中间那一条）非空像素占比 —— 一个粗糙的「前方有多堵」特征。"""
    mid = slice(BEV_PX // 2 - half_width_rows, BEV_PX // 2 + half_width_rows)
    strip = np.asarray(sem)[:, mid]
    return float(np.mean(strip != SEM_EMPTY))


def pedestrian_ratio(sem: np.ndarray) -> float:
    """行人像素占比（与 ``stage2_perception.camera.sem_ratio`` 同口径）。"""
    arr = np.asarray(sem)
    return float(np.mean((arr == SEM_PEDESTRIAN) | (arr == SEM_FURNITURE)))


def sem_to_cells(
    sem: np.ndarray,
    pose: tuple[float, float, float],
    *,
    res: float = GRID_RES,  # 注意：这里是栅格边长 0.05，不是像素 0.0625
    n: int = BEV_PX,
    classes: tuple[int, ...] = OBSTACLE_CLASSES,
    max_range: float = DETECT_RANGE,
    map_size: float = 20.0,
    min_area: int = MIN_AREA_PX,
) -> tuple[np.ndarray, np.ndarray]:
    """语义图里的障碍像素 → 世界栅格坐标 ``(iy, ix)``。

    这是「语义 → 占据栅格」的最直接做法：不聚类、不拟合圆，把每个障碍像素
    按 ``BEV_RES`` 打进栅格。好处是不会把「椅子 + 旁边的柜子」合成一个大圆
    （那会把走廊整个堵死），坏处是分割噪声会直接变成畸形障碍。
    """
    arr = np.asarray(sem)
    mask = np.isin(arr, classes)
    if not mask.any():
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    # 去掉零散的误检：分割偶尔会把阴影/地毯的一个角判成家具，
    # 这些 3~10 像素的小块一旦写进栅格，就会在空地上凭空长出一堵墙。
    # 开运算：去掉只有 1~2 像素宽的细线（阴影边界、墙缝），
    # 椅子这种 0.2 m 半径的圆盘（约 32 像素）会完整留下。
    mask = ndimage.binary_opening(mask, structure=np.ones((3, 3)))
    lab, n_comp = ndimage.label(mask)
    if n_comp:
        sizes = np.bincount(lab.ravel(), minlength=1)
        keep = sizes >= min_area
        keep[0] = False
        mask = keep[lab]
    rows, cols = np.nonzero(mask)
    if rows.size == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    xs, ys = bev_to_world_grid(pose, rows, cols)
    ok = (xs >= 0) & (ys >= 0) & (xs < map_size) & (ys < map_size)
    x0, y0 = float(pose[0]), float(pose[1])
    d2 = (xs - x0) ** 2 + (ys - y0) ** 2
    ok &= (d2 <= max_range**2) & (d2 >= MIN_DETECT_RANGE**2)
    ix = np.floor(xs[ok] / res).astype(np.int64)
    iy = np.floor(ys[ok] / res).astype(np.int64)
    return iy, ix


def bev_to_world_grid(
    pose: tuple[float, float, float], rows: np.ndarray, cols: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """向量化的 :func:`bev_to_world`（``rows``/``cols`` 可以任意形状）。"""
    x0, y0, th = float(pose[0]), float(pose[1]), float(pose[2])
    c, s = np.cos(th), np.sin(th)
    fwd = (BEV_PX / 2.0 - (rows + 0.5)) * BEV_RES
    right = ((cols + 0.5) - BEV_PX / 2.0) * BEV_RES
    return x0 + c * fwd + s * right, y0 + s * fwd - c * right


def describe_detections(dets: list[Detection]) -> str:
    """一行摘要，报告里用。"""
    if not dets:
        return "没看到障碍"
    parts = " ".join(f"({d.x:.2f},{d.y:.2f}) r={d.r:.2f} d={d.dist:.2f}" for d in dets[:4])
    more = "" if len(dets) <= 4 else f" …共 {len(dets)} 个"
    return parts + more


__all__ = [
    "DETECT_RANGE",
    "MIN_DETECT_RANGE",
    "Detection",
    "MIN_AREA_PX",
    "OBSTACLE_CLASSES",
    "bev_to_world",
    "bev_to_world_grid",
    "describe_detections",
    "detect_obstacles",
    "detections_array",
    "free_ratio",
    "pedestrian_ratio",
    "sem_to_cells",
    "world_to_bev",
    "ROBOT_RADIUS",
]
