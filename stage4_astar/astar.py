"""
阶段 4 · A* 全局规划：在栅格图上找一条「走得过去」的最短路。

这一阶段要回答的问题
--------------------
阶段 1 已经有了地图和 Dijkstra；为什么不直接用 Dijkstra？
    Dijkstra 把「离起点近」的格子**全部**展开一遍，400×400 的硬地图要 350–420 ms。
    A* 用「离终点还有多远」的估计值给队列排序，同样最优解只要几毫秒到几十毫秒。
    两者算出的代价必须**完全一致** —— 这是本阶段最重要的一条验收。

三条必须理解的设计决定
----------------------
1. **先在膨胀图上规划**。障碍物按「车半径 + 5 cm 余量」向外膨胀，机器人当成质点。
   膨胀是「把车缩成一个点」的标准技巧：规划器只需要回答「点能不能过」，
   避障的几何变成地图的属性，而不是搜索算法里的特例。
2. **八邻接 + 对角 sqrt(2)**。只用四邻接会算出「阶梯状」路径，
   长度比真实最短路径长 8%（对角走要两段直走拼）。
3. **启发式必须是可采纳的**。八邻接网格上可采纳且一致的启发式只有 octile：
   ``h = (dx+dy) + (sqrt(2)-2)·min(dx,dy)``（以格为单位，再乘分辨率）。

对角走为什么要查两个正交邻居
----------------------------
两个障碍物在角上「蹭」在一起时，格子是八连通的，但一个半径 0.22 m 的圆过不去。
膨胀已经把这种角填掉了；这里再查一次是双保险，代价很低，
却能避免「规划出一条物理上过不去、仿真里撞角」的路径。
"""
from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, field

import numpy as np

from stage0_env.config import GRID_RES, ROBOT_RADIUS
from stage1_maps.graph import OFFSETS
from stage1_maps.grid import GridMap

#: 规划时在车半径之外额外留的余量（米）。与地图生成器保持同一个数。
PLANNING_MARGIN = 0.05

#: 搜索展开上限。超过就返回失败，避免一张坏地图把评测卡死。
MAX_EXPAND = 400_000

SQRT2 = math.sqrt(2.0)

#: 八邻接的 (dx, dy, 格子步长)，顺序与 :data:`stage1_maps.graph.OFFSETS` 一致。
_STEPS: tuple[tuple[int, int, float], ...] = (
    (1, 0, 1.0),
    (0, 1, 1.0),
    (-1, 0, 1.0),
    (0, -1, 1.0),
    (1, 1, SQRT2),
    (1, -1, SQRT2),
    (-1, 1, SQRT2),
    (-1, -1, SQRT2),
)


def _padded_deltas(width: int) -> tuple[tuple[int, float, int, int], ...]:
    """把八邻接换算成「带一圈虚拟边界的展平下标」上的增量。

    展平下标 ``p = (iy+1)*width + (ix+1)`` 之后，邻居就是固定的整数加法：

    - ``+1`` / ``-1`` / ``+width`` / ``-width``：四邻接
    - ``+width+1`` / ``+width-1`` / ``-width+1`` / ``-width-1``：四对角

    对角项还带两个「正交邻居」的增量（防止斜穿墙角）。边界按「整圈都是墙」
    填充，于是循环里**不需要任何越界判断**，也不需要 divmod —— 这是把
    A* 从 30 ms 压到 10 ms 的关键。
    """
    w = width
    return (
        (1, 1.0, 0, 0),
        (-1, 1.0, 0, 0),
        (w, 1.0, 0, 0),
        (-w, 1.0, 0, 0),
        (w + 1, SQRT2, 1, w),
        (w - 1, SQRT2, -1, w),
        (-w + 1, SQRT2, 1, -w),
        (-w - 1, SQRT2, -1, -w),
    )


@dataclass
class AStarResult:
    """一次规划的完整结果。"""

    success: bool
    path: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    cost: float = math.inf
    expanded: int = 0
    elapsed_ms: float = 0.0
    reason: str = ""
    start_xy: tuple[float, float] = (0.0, 0.0)
    goal_xy: tuple[float, float] = (0.0, 0.0)

    def describe(self) -> str:
        if not self.success:
            return f"A* 失败（{self.reason}）：展开 {self.expanded} 格，{self.elapsed_ms:.1f} ms"
        return (
            f"A* 成功：{len(self.path)} 个路径点、{self.cost:.3f} m、"
            f"展开 {self.expanded} 格、{self.elapsed_ms:.1f} ms"
        )


def inflation_mask(
    grid: GridMap,
    radius: float = ROBOT_RADIUS,
    margin: float = PLANNING_MARGIN,
) -> np.ndarray:
    """障碍物向外膨胀后的可通行掩码（``[iy, ix]``）。

    判据是距离场：格子到最近障碍的距离 ``>= radius + margin``。
    这等价于「把车当作一个半径 radius 的圆，圆心放在这个格子中心时不会碰」。
    """
    return grid.dist >= (radius + margin)


def octile(ix: int, iy: int, gx: int, gy: int) -> float:
    """八邻接网格上的 octile 距离（单位：格）。可采纳且一致。"""
    dx = abs(ix - gx)
    dy = abs(iy - gy)
    return (dx + dy) + (SQRT2 - 2.0) * min(dx, dy)


def _nearest_open(mask: np.ndarray, ix: int, iy: int, *, max_radius: int = 80) -> tuple[int, int] | None:
    """找离 ``(ix, iy)`` 最近的可行格。找不到返回 ``None``。

    只在失败时用一次，所以用「逐圈扫描」的朴素写法就够；不需要建 KD 树。
    """
    ny, nx = mask.shape
    if 0 <= ix < nx and 0 <= iy < ny and mask[iy, ix]:
        return ix, iy
    for r in range(1, max_radius + 1):
        best: tuple[int, int] | None = None
        best_d2 = math.inf
        x0, x1 = max(0, ix - r), min(nx - 1, ix + r)
        y0, y1 = max(0, iy - r), min(ny - 1, iy + r)
        for yy in range(y0, y1 + 1):
            for xx in range(x0, x1 + 1):
                if not mask[yy, xx]:
                    continue
                d2 = (xx - ix) ** 2 + (yy - iy) ** 2
                if d2 < best_d2:
                    best_d2, best = d2, (xx, yy)
        if best is not None:
            return best
    return None


def cell_of_xy(x: float, y: float, res: float = GRID_RES) -> tuple[int, int]:
    """世界坐标 → 格子坐标（向下取整）。"""
    return int(math.floor(x / res)), int(math.floor(y / res))


def xy_of_cell(ix: int, iy: int, res: float = GRID_RES) -> tuple[float, float]:
    """格子坐标 → 格心世界坐标。"""
    return (ix + 0.5) * res, (iy + 0.5) * res


def astar_cells(
    mask: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
    res: float = GRID_RES,
    *,
    weight: float = 1.0,
    max_expand: int = MAX_EXPAND,
) -> tuple[float, list[tuple[int, int]], int, str]:
    """在布尔掩码上跑 A*。返回 ``(代价[米], 路径格子, 展开数, 失败原因)``。

    Args:
        mask: ``[iy, ix]`` 的可通行掩码。
        start/goal: 格子坐标 ``(ix, iy)``。
        res: 米/格。
        weight: 启发式权重。1.0 是最优，>1.0 是加权 A*（更快、可能次优）。
        max_expand: 展开上限。

    Returns:
        ``(cost, path, expanded, reason)``。不可达时 ``cost=inf, path=[], reason="unreachable"``。
    """
    mask = np.asarray(mask, dtype=bool)
    ny, nx = mask.shape
    sx, sy = start
    gx, gy = goal
    if not (0 <= sx < nx and 0 <= sy < ny and 0 <= gx < nx and 0 <= gy < ny):
        return math.inf, [], 0, "out_of_bounds"
    if not mask[sy, sx] or not mask[gy, gx]:
        return math.inf, [], 0, "blocked_endpoint"

    # 展平成一维，并且**在四周补一圈墙**：邻居从此只是固定的整数加法，
    # 循环里既不用判断越界，也不用 divmod 求 (ix, iy)。
    width = nx + 2
    padded = np.zeros((ny + 2, width), dtype=bool)
    padded[1:-1, 1:-1] = mask
    n_cells = width * (ny + 2)
    # 这里刻意不用 numpy 数组做表：``np_array[k]`` 每次都要构造一个 numpy 标量
    # （约 150 ns），7 000 个节点 × 8 个邻居 × 5 次访问就是 40 ms 量级。
    # bytes / list / bytearray 的标量访问是 30 ns 级别。
    flat = padded.ravel().tobytes()
    g: list[float] = [math.inf] * n_cells
    parent: list[int] = [-1] * n_cells
    closed = bytearray(n_cells)
    deltas = _padded_deltas(width)

    start_k = (sy + 1) * width + (sx + 1)
    goal_k = (gy + 1) * width + (gx + 1)
    g[start_k] = 0.0
    h0 = octile(sx, sy, gx, gy) * res * weight
    # 第二个字段是「先入先出」的序号：f 相同时按插入顺序出队，结果才可复现。
    heap: list[tuple[float, int, int]] = [(h0, 0, start_k)]
    tie = 1
    expanded = 0
    inf = math.inf
    sqrt2 = SQRT2

    while heap:
        f, _, k = heapq.heappop(heap)
        if closed[k]:
            continue
        closed[k] = 1
        expanded += 1
        if k == goal_k:
            break
        if expanded > max_expand:
            return inf, [], expanded, "expand_limit"

        gk = g[k]
        for delta, step, corner_a, corner_b in deltas:
            jk = k + delta
            if not flat[jk] or closed[jk]:
                continue
            if corner_a and (not flat[k + corner_a] or not flat[k + corner_b]):
                # 斜走：两个正交邻居也必须可通行，否则就是「穿过墙角」。
                continue
            tentative = gk + step * res
            if tentative < g[jk]:
                g[jk] = tentative
                parent[jk] = k
                jx = jk % width - 1
                jy = jk // width - 1
                ax_ = jx - gx if jx >= gx else gx - jx
                ay_ = jy - gy if jy >= gy else gy - jy
                h = ((ax_ + ay_) + (sqrt2 - 2.0) * (ax_ if ax_ < ay_ else ay_)) * res * weight
                heapq.heappush(heap, (tentative + h, tie, jk))
                tie += 1

    if not math.isfinite(g[goal_k]):
        return inf, [], expanded, "unreachable"

    # 回溯（记得把补边界的 +1 减回去）
    path: list[tuple[int, int]] = []
    k = goal_k
    while k != -1:
        path.append((k % width - 1, k // width - 1))
        k = parent[k]
    path.reverse()
    return float(g[goal_k]), path, expanded, ""


def plan(
    grid: GridMap,
    start_xy: tuple[float, float],
    goal_xy: tuple[float, float],
    *,
    radius: float = ROBOT_RADIUS,
    margin: float = PLANNING_MARGIN,
    weight: float = 1.0,
    max_expand: int = MAX_EXPAND,
) -> AStarResult:
    """从世界坐标到世界坐标的完整规划（含端点吸附与计时）。

    端点若落在膨胀后的不可通行格（比如贴着墙），会自动吸附到最近的可行格，
    并在 ``reason`` 里记一条 ``snapped:`` 说明 —— 静默吸附会让评测失真。
    """
    t0 = time.perf_counter()
    mask = inflation_mask(grid, radius, margin)
    sx, sy = cell_of_xy(start_xy[0], start_xy[1], grid.res)
    gx, gy = cell_of_xy(goal_xy[0], goal_xy[1], grid.res)
    notes: list[str] = []

    s = _nearest_open(mask, sx, sy)
    if s is None:
        return AStarResult(
            False, reason="no_free_cell_near_start", elapsed_ms=(time.perf_counter() - t0) * 1e3
        )
    if s != (sx, sy):
        notes.append(f"snapped_start({sx},{sy})->{s}")
        sx, sy = s
    gcell = _nearest_open(mask, gx, gy)
    if gcell is None:
        return AStarResult(
            False, reason="no_free_cell_near_goal", elapsed_ms=(time.perf_counter() - t0) * 1e3
        )
    if gcell != (gx, gy):
        notes.append(f"snapped_goal({gx},{gy})->{gcell}")
        gx, gy = gcell

    cost, cells, expanded, reason = astar_cells(
        mask, (sx, sy), (gx, gy), grid.res, weight=weight, max_expand=max_expand
    )
    elapsed = (time.perf_counter() - t0) * 1e3
    if cells:
        path = np.array([xy_of_cell(ix, iy, grid.res) for ix, iy in cells], dtype=np.float64)
    else:
        path = np.zeros((0, 2))
    return AStarResult(
        success=bool(cells),
        path=path,
        cost=cost,
        expanded=expanded,
        elapsed_ms=elapsed,
        reason="; ".join([reason, *notes]) if notes else reason,
        start_xy=(path[0, 0], path[0, 1]) if cells else start_xy,
        goal_xy=(path[-1, 0], path[-1, 1]) if cells else goal_xy,
    )


def line_of_sight(
    mask: np.ndarray,
    a: tuple[float, float],
    b: tuple[float, float],
    res: float = GRID_RES,
) -> bool:
    """``a`` 到 ``b`` 的直线段是否全程落在可通行格里。

    按 0.5 格步长采样（超覆盖采样）。膨胀已经给了 5 cm 余量，
    采样的漏检风险远小于余量本身。
    """
    ax, ay = a
    bx, by = b
    dist = math.hypot(bx - ax, by - ay)
    n = max(2, int(math.ceil(dist / (0.5 * res))) + 1)
    ts = np.linspace(0.0, 1.0, n)
    xs = ax + ts * (bx - ax)
    ys = ay + ts * (by - ay)
    ix = np.floor(xs / res).astype(np.int64)
    iy = np.floor(ys / res).astype(np.int64)
    ny, nx = mask.shape
    ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    if not ok.all():
        return False
    return bool(mask[iy, ix].all())


def smooth_path(
    path: np.ndarray,
    grid: GridMap,
    *,
    radius: float = ROBOT_RADIUS,
    margin: float = PLANNING_MARGIN,
) -> np.ndarray:
    """拉直路径（string pulling）：能一步看到更远就跳过中间的格子。

    产出仍然是一条折线（不是曲线），但点数从几百个降到几个到十几个。
    对纯跟踪来说这很重要：几百个格点会让「最近点投影」抖，电机也跟着抖。
    """
    if len(path) <= 2:
        return path.copy()
    mask = inflation_mask(grid, radius, margin)
    pts = [path[0]]
    i = 0
    n = len(path)
    while i < n - 1:
        # 从最远处往回找第一个「看得见」的点
        j = n - 1
        while j > i + 1 and not line_of_sight(mask, tuple(path[i]), tuple(path[j]), grid.res):
            j -= 1
        pts.append(path[j])
        i = j
    return np.asarray(pts, dtype=np.float64)


def path_length(path: np.ndarray) -> float:
    """折线长度（米）。点数 < 2 返回 0。"""
    if len(path) < 2:
        return 0.0
    return float(np.sum(np.hypot(*np.diff(path, axis=0).T)))


def turning_angles(path: np.ndarray) -> np.ndarray:
    """折线在每个中间点的转角（弧度，带符号）。"""
    if len(path) < 3:
        return np.zeros(0, dtype=np.float64)
    d1 = np.diff(path, axis=0)[:-1]
    d2 = np.diff(path, axis=0)[1:]
    a1 = np.arctan2(d1[:, 1], d1[:, 0])
    a2 = np.arctan2(d2[:, 1], d2[:, 0])
    return np.arctan2(np.sin(a2 - a1), np.cos(a2 - a1))


def path_metrics(path: np.ndarray) -> dict[str, float]:
    """路径的四个常用指标：长度、点数、转角总和、最大单次转角。"""
    ang = turning_angles(path)
    return {
        "length": path_length(path),
        "n_points": float(len(path)),
        "total_turn_deg": float(np.degrees(np.abs(ang).sum())) if len(ang) else 0.0,
        "max_turn_deg": float(np.degrees(np.abs(ang).max())) if len(ang) else 0.0,
    }
