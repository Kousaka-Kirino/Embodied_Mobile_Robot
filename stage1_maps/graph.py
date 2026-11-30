"""
阶段 1 · 地图上的图搜索：连通性与最短路径。

为什么地图生成器里必须有搜索？
    「随机撒墙」很容易生成一座**看起来像迷宫、实际上起点被围死**的地图。
    如果训练时前 1000 个回合里有 30% 是「根本走不到终点」的，
    你的成功率上限就是 70%，而你会以为是策略不行。
    所以生成器必须对每张候选地图做一次连通性检查 —— 不过关就重抽。

本模块提供两个层次
------------------
- :func:`connected` / :func:`component_labels`：**连通性**，用
  ``scipy.ndimage.label`` 做 8 连通标记，C 实现，400×400 实测 0.5 毫秒
  （``distance_transform_edt`` 同一尺寸实测 5 毫秒，两者不是一个量级）。
- :func:`dijkstra`：**最短路径长度**，8 邻接、对角代价 sqrt(2)，
  用 heapq 实现。它是阶段 4 里 A* 的「标准答案」：A* 必须与它算出同一个数。

为什么对角走要检查两个正交邻居？
    两个障碍物在角上「蹭」在一起时，格子是 8 连通的，但一个半径 0.22 米的
    圆过不去。距离场已经把这种格子排除了；这里再做一次防止**斜穿墙角**，
    是双保险 —— 便宜，而且能避免「规划出一条物理上不可能的路径」这种事故。
"""
from __future__ import annotations

import heapq
import math

import numpy as np
from scipy.ndimage import label as nd_label

#: 8 邻接偏移：(dx, dy, 代价)。直走 1，斜走 sqrt(2)。
OFFSETS: tuple[tuple[int, int, float], ...] = (
    (1, 0, 1.0),
    (0, 1, 1.0),
    (-1, 0, 1.0),
    (0, -1, 1.0),
    (1, 1, math.sqrt(2.0)),
    (1, -1, math.sqrt(2.0)),
    (-1, 1, math.sqrt(2.0)),
    (-1, -1, math.sqrt(2.0)),
)


def component_labels(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """8 连通分量标记。返回 ``(labels, n)``，背景是 0。"""
    structure = np.ones((3, 3), dtype=bool)
    labels, n = nd_label(np.asarray(mask, dtype=bool), structure=structure)
    return labels.astype(np.int32, copy=False), int(n)


def connected(mask: np.ndarray, start: tuple[int, int], goal: tuple[int, int]) -> bool:
    """``start`` 与 ``goal`` 是否在同一个 8 连通分量里（且两格都可通行）。"""
    m = np.asarray(mask, dtype=bool)
    sx, sy = start
    gx, gy = goal
    if not (0 <= sy < m.shape[0] and 0 <= sx < m.shape[1]):
        return False
    if not (0 <= gy < m.shape[0] and 0 <= gx < m.shape[1]):
        return False
    if not m[sy, sx] or not m[gy, gx]:
        return False
    labels, _ = component_labels(m)
    return bool(labels[sy, sx] == labels[gy, gx])


def _can_move(mask: np.ndarray, ix: int, iy: int, dx: int, dy: int) -> bool:
    """判断从 (ix, iy) 走 (dx, dy) 是否合法（含防斜穿墙角）。"""
    ny, nx = mask.shape
    jx, jy = ix + dx, iy + dy
    if not (0 <= jx < nx and 0 <= jy < ny):
        return False
    if not mask[jy, jx]:
        return False
    if dx != 0 and dy != 0:
        # 斜走：两个正交邻居必须都可通行，否则就是「穿过墙角」。
        if not mask[iy, jx] or not mask[jy, ix]:
            return False
    return True


def dijkstra(
    mask: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
    res: float,
    *,
    max_cost: float = math.inf,
) -> tuple[float, list[tuple[int, int]]]:
    """8 邻接 Dijkstra：返回 ``(最短路径长度[米], 路径格子列表)``。

    不可达时返回 ``(inf, [])``。

    实现细节（这些细节决定了它是 50 毫秒还是 5 秒）
    -----------------------------------------------
    - 用**展平**的 index 做堆元素，避免元组比较的开销。
    - 距离数组用 ``float64``，无穷大用 ``math.inf``。
    - 一旦弹出 goal 就停 —— 不需要算完整张图。
    """
    m = np.asarray(mask, dtype=bool)
    ny, nx = m.shape
    sx, sy = start
    gx, gy = goal
    if not (0 <= sy < ny and 0 <= sx < nx and m[sy, sx]):
        return math.inf, []
    if not (0 <= gy < ny and 0 <= gx < nx and m[gy, gx]):
        return math.inf, []

    size = ny * nx
    dist = np.full(size, math.inf, dtype=np.float64)
    parent = np.full(size, -1, dtype=np.int64)
    s_idx = sy * nx + sx
    g_idx = gy * nx + gx
    dist[s_idx] = 0.0
    heap: list[tuple[float, int]] = [(0.0, s_idx)]

    while heap:
        d, idx = heapq.heappop(heap)
        if d > dist[idx] + 1e-15:
            continue
        if idx == g_idx:
            break
        iy, ix = divmod(idx, nx)
        for dx, dy, w in OFFSETS:
            if not _can_move(m, ix, iy, dx, dy):
                continue
            j = (iy + dy) * nx + (ix + dx)
            nd = d + w * res
            if nd < dist[j] - 1e-15:
                dist[j] = nd
                parent[j] = idx
                heapq.heappush(heap, (nd, j))
        if d > max_cost:
            break

    if not math.isfinite(dist[g_idx]):
        return math.inf, []

    # 回溯
    path: list[tuple[int, int]] = []
    cur = g_idx
    while cur != -1:
        iy, ix = divmod(cur, nx)
        path.append((ix, iy))
        if cur == s_idx:
            break
        cur = int(parent[cur])
    path.reverse()
    return float(dist[g_idx]), path


def path_length(path: list[tuple[int, int]], res: float) -> float:
    """折线长度（米）。用来独立校验 Dijkstra 返回的代价。"""
    if len(path) < 2:
        return 0.0
    total = 0.0
    for (x0, y0), (x1, y1) in zip(path[:-1], path[1:]):
        total += math.hypot(x1 - x0, y1 - y0) * res
    return total


def free_space_components(mask: np.ndarray, min_cells: int = 1) -> int:
    """返回面积不小于 ``min_cells`` 的连通分量个数（用来判断地图是不是碎成几块）。"""
    _, n = component_labels(mask)
    if n == 0:
        return 0
    labels, _ = component_labels(mask)
    counts = np.bincount(labels.ravel())[1:]
    return int(np.sum(counts >= min_cells))
