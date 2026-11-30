"""
阶段 1 · 地图生成器：造 200 张「一定走得通」的地图。

为什么地图生成值得单独一个阶段？
    强化学习最贵的错误是「训练集是坏的」。如果 30% 的随机地图里起点被围死，
    策略的成功率上限就是 70%，而你会去调 PPO 的超参数、换网络结构、
    怀疑奖励函数 —— 浪费两周，最后发现是环境的问题。
    所以生成器必须**自证**：五条约束，全部可判定，不过关就重抽。

五条约束（``spec_checks`` 里逐条记录）
--------------------------------------
1. 起点/终点可站：两点的净空 >= :data:`MAPGEN_FREE_RADIUS`（0.6 米）
2. 走得通：在「半径 0.27 米的圆能通过」的掩码上，起点终点 8 连通
3. 够远：起终点欧氏距离 >= :data:`MAPGEN_MIN_START_GOAL_DIST`（6 米）
4. 路径不平凡：最短路径长度 >= :data:`MAPGEN_MIN_PATH_LEN`（4 米）
5. 通道够宽：约束 2 用的掩码已经把「宽度 < 2r + 0.1」的地方排除了

> 注意约束 3 与 4 的关系：连通时路径长度一定 >= 欧氏距离，
> 所以只要约束 3 成立、4 就自动成立。保留 4 是为了**在文档里可读**，
> 以及防止将来有人把 3 的阈值调小。这是一个「冗余但便宜」的检查。

三种风格
--------
- ``rooms``：办公室式布局 —— 房间 + 门洞。走廊宽度 = 门宽。
- ``warehouse``：仓库式布局 —— 货架长排 + 横向通道，考的是长直走廊里的速度。
- ``clutter``：开放场地 + 散落家具，考的是局部绕行。

风格由 ``seed % 3`` 决定（可以用 ``style`` 参数强制），难度只调参数。
"""
from __future__ import annotations

import dataclasses
import math
import pathlib

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt

from stage0_env.config import (
    DIFFICULTY,
    DIFFICULTIES,
    GRID_RES,
    MAP_SIZE,
    MAPGEN_FREE_RADIUS,
    MAPGEN_MAX_TRIES,
    MAPGEN_MIN_PATH_LEN,
    MAPGEN_MIN_START_GOAL_DIST,
    ROBOT_RADIUS,
    WALL_THICKNESS,
)
from stage1_maps import graph
from stage1_maps.grid import KIND_FREE, KIND_FURNITURE, KIND_WALL, GridMap

#: 约束检查用的「余量」：半径 0.22 + 0.05 = 0.27 米的圆必须能通过。
#: 也就是说，任何比 0.54 米窄的地方都被视为不可通行。
CLEARANCE_MARGIN = 0.05
#: 起点/终点采样时最多试多少对。
_MAX_PAIR_TRIES = 400
#: 地图缓存格式版本。改了生成逻辑就加一，旧的缓存自动作废。
CACHE_VERSION = 1


@dataclasses.dataclass
class MapSpec:
    """一张地图 + 一次任务的起终点。

    这是阶段 1 之后**所有阶段共享的数据结构**：环境、规划器、评测器
    都只认它。想加字段？可以，但必须给默认值，否则旧缓存读不出来。
    """

    seed: int
    difficulty: str
    style: str
    grid: GridMap
    start: tuple[float, float]
    goal: tuple[float, float]
    start_yaw: float = 0.0
    path_len: float = -1.0
    n_furniture: int = 0
    checks: dict[str, bool] = dataclasses.field(default_factory=dict)

    # ---------------------------------------------------------------- 便捷属性
    @property
    def start_goal_dist(self) -> float:
        return float(math.hypot(self.goal[0] - self.start[0], self.goal[1] - self.start[1]))

    @property
    def all_checks_pass(self) -> bool:
        return all(self.checks.values()) if self.checks else False

    def ensure_path_len(self) -> float:
        """按需计算最短路径长度（Dijkstra，硬地图 340–430 毫秒），算过就缓存。"""
        if self.path_len < 0:
            mask = self.grid.traversable(ROBOT_RADIUS + CLEARANCE_MARGIN)
            length, _ = graph.dijkstra(
                mask, self.grid.cell_of(*self.start), self.grid.cell_of(*self.goal), self.grid.res
            )
            self.path_len = float(length)
        return self.path_len

    def describe(self) -> str:
        path = (
            f"{self.path_len:5.2f} m"
            if self.path_len >= 0
            else "未计算（留给 S4 的 A*）"
        )
        return (
            f"seed={self.seed:4d} {self.difficulty:<8s} {self.style:<9s} "
            f"起终点 {self.start_goal_dist:5.2f} m / 最优路径 {path} / "
            f"家具 {self.n_furniture:2d} / {self.grid.describe()}"
        )

    # ---------------------------------------------------------------- 序列化
    def to_arrays(self, index: int) -> dict[str, np.ndarray]:
        """把一张图塞进「批量 npz」的第 index 行。"""
        return {
            f"kind_{index}": self.grid.kind,
            f"start_{index}": np.asarray(self.start, dtype=np.float64),
            f"goal_{index}": np.asarray(self.goal, dtype=np.float64),
            f"meta_{index}": np.array(
                [
                    self.seed,
                    self.start_yaw,
                    self.path_len,
                    self.n_furniture,
                    float(self.start_goal_dist),
                ],
                dtype=np.float64,
            ),
        }


# ============================================================================
# 1. 画图元
# ============================================================================
def _fill_rect(
    free: np.ndarray,
    kind: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    kind_id: int,
    res: float,
) -> None:
    """把世界坐标矩形 ``[x0,x1) × [y0,y1)`` 涂成 ``kind_id``。"""
    ix0 = int(round(x0 / res))
    ix1 = int(round(x1 / res))
    iy0 = int(round(y0 / res))
    iy1 = int(round(y1 / res))
    if ix1 <= ix0 or iy1 <= iy0:
        return
    kind[iy0:iy1, ix0:ix1] = np.uint8(kind_id)
    free[iy0:iy1, ix0:ix1] = kind_id == KIND_FREE


def _punch_rect(free: np.ndarray, kind: np.ndarray, x0: float, y0: float, x1: float, y1: float, res: float) -> None:
    """在墙上开一个洞（门/通道）。"""
    _fill_rect(free, kind, x0, y0, x1, y1, KIND_FREE, res)


def _new_canvas(size: float, res: float) -> tuple[np.ndarray, np.ndarray]:
    """空白画布 + 外墙。"""
    n = int(round(size / res))
    free = np.ones((n, n), dtype=bool)
    kind = np.full((n, n), KIND_FREE, dtype=np.uint8)
    t = WALL_THICKNESS
    _fill_rect(free, kind, 0.0, 0.0, size, t, KIND_WALL, res)
    _fill_rect(free, kind, 0.0, size - t, size, size, KIND_WALL, res)
    _fill_rect(free, kind, 0.0, 0.0, t, size, KIND_WALL, res)
    _fill_rect(free, kind, size - t, 0.0, size, size, KIND_WALL, res)
    return free, kind


def _overlaps(free: np.ndarray, x0: float, y0: float, x1: float, y1: float, res: float, pad: float) -> bool:
    """矩形（外扩 pad 米）里有没有不可通行的格子。"""
    ix0 = max(0, int(round((x0 - pad) / res)))
    ix1 = min(free.shape[1], int(round((x1 + pad) / res)))
    iy0 = max(0, int(round((y0 - pad) / res)))
    iy1 = min(free.shape[0], int(round((y1 + pad) / res)))
    if ix1 <= ix0 or iy1 <= iy0:
        return True
    return bool(np.any(~free[iy0:iy1, ix0:ix1]))


# ============================================================================
# 2. 三种风格
# ============================================================================
def _build_rooms(rng: np.random.Generator, params: dict, res: float) -> tuple[np.ndarray, np.ndarray, int]:
    """办公室式：nx×ny 个房间，每段内墙开一扇门。"""
    size = MAP_SIZE
    free, kind = _new_canvas(size, res)
    nx, ny = params["rooms"]
    door = params["corridor_w"]
    t = WALL_THICKNESS

    # 竖向内墙
    for i in range(1, nx):
        x = size * i / nx
        _fill_rect(free, kind, x - t / 2, t, x + t / 2, size - t, KIND_WALL, res)
        for j in range(ny):
            y_lo = size * j / ny
            y_hi = size * (j + 1) / ny
            # 门洞中心：房间内随机，离房间边界至少 door 宽
            lo = y_lo + door / 2 + 0.35
            hi = y_hi - door / 2 - 0.35
            if hi <= lo:
                lo = hi = (y_lo + y_hi) / 2
            yc = float(rng.uniform(lo, hi))
            _punch_rect(free, kind, x - t / 2, yc - door / 2, x + t / 2, yc + door / 2, res)

    # 横向内墙
    for j in range(1, ny):
        y = size * j / ny
        _fill_rect(free, kind, t, y - t / 2, size - t, y + t / 2, KIND_WALL, res)
        for i in range(nx):
            x_lo = size * i / nx
            x_hi = size * (i + 1) / nx
            lo = x_lo + door / 2 + 0.35
            hi = x_hi - door / 2 - 0.35
            if hi <= lo:
                lo = hi = (x_lo + x_hi) / 2
            xc = float(rng.uniform(lo, hi))
            _punch_rect(free, kind, xc - door / 2, y - t / 2, xc + door / 2, y + t / 2, res)

    # 家具：每间房撒几件，只允许落在自由格上，且与已有障碍留 0.25 米缝
    n_furn = int(params["clutter"])
    placed = 0
    for _ in range(n_furn * 8):
        if placed >= n_furn:
            break
        w = float(rng.uniform(0.35, 1.10))
        h = float(rng.uniform(0.35, 1.10))
        x0 = float(rng.uniform(t + 0.3, size - t - 0.3 - w))
        y0 = float(rng.uniform(t + 0.3, size - t - 0.3 - h))
        if _overlaps(free, x0, y0, x0 + w, y0 + h, res, pad=0.25):
            continue
        _fill_rect(free, kind, x0, y0, x0 + w, y0 + h, KIND_FURNITURE, res)
        placed += 1
    return free, kind, placed


def _build_warehouse(rng: np.random.Generator, params: dict, res: float) -> tuple[np.ndarray, np.ndarray, int]:
    """仓库式：几排长货架 + 中间横切通道。"""
    size = MAP_SIZE
    free, kind = _new_canvas(size, res)
    aisle = params["corridor_w"]
    t = WALL_THICKNESS

    shelf_w = 1.2          # 货架厚度（沿 x）
    shelf_len = size - 2 * t - 2.0
    n_rows = 4
    total_w = n_rows * shelf_w + (n_rows - 1) * aisle
    x_start = (size - total_w) / 2.0
    for k in range(n_rows):
        x0 = x_start + k * (shelf_w + aisle)
        y0 = t + 1.0
        _fill_rect(free, kind, x0, y0, x0 + shelf_w, y0 + shelf_len, KIND_FURNITURE, res)
        # 每排货架打断两处，形成横穿通道（宽度 = aisle）
        for frac in (0.35, 0.68):
            yc = y0 + shelf_len * frac + float(rng.uniform(-0.4, 0.4))
            _punch_rect(free, kind, x0, yc - aisle / 2, x0 + shelf_w, yc + aisle / 2, res)

    # 散落几件小家具
    n_extra = max(4, int(params["clutter"]) // 4)
    placed = 0
    for _ in range(n_extra * 10):
        if placed >= n_extra:
            break
        w = float(rng.uniform(0.3, 0.8))
        h = float(rng.uniform(0.3, 0.8))
        x0 = float(rng.uniform(t + 0.3, size - t - 0.3 - w))
        y0 = float(rng.uniform(t + 0.3, size - t - 0.3 - h))
        if _overlaps(free, x0, y0, x0 + w, y0 + h, res, pad=0.3):
            continue
        _fill_rect(free, kind, x0, y0, x0 + w, y0 + h, KIND_FURNITURE, res)
        placed += 1
    return free, kind, n_rows + placed


def _build_clutter(rng: np.random.Generator, params: dict, res: float) -> tuple[np.ndarray, np.ndarray, int]:
    """开放场地：随机矩形家具 + 少量墙垛。"""
    size = MAP_SIZE
    free, kind = _new_canvas(size, res)
    t = WALL_THICKNESS
    n_furn = int(params["clutter"])
    placed = 0
    for _ in range(n_furn * 10):
        if placed >= n_furn:
            break
        w = float(rng.uniform(0.4, 1.30))
        h = float(rng.uniform(0.4, 1.30))
        x0 = float(rng.uniform(t + 0.3, size - t - 0.3 - w))
        y0 = float(rng.uniform(t + 0.3, size - t - 0.3 - h))
        if _overlaps(free, x0, y0, x0 + w, y0 + h, res, pad=params["corridor_w"] * 0.75):
            continue
        _fill_rect(free, kind, x0, y0, x0 + w, y0 + h, KIND_FURNITURE, res)
        placed += 1
    # 随机墙垛：制造一些「必须绕过」的结构
    n_pillar = 3
    for _ in range(n_pillar):
        w = float(rng.uniform(1.0, 2.0))
        h = float(rng.uniform(0.25, 0.45))
        x0 = float(rng.uniform(t + 1.0, size - t - 1.0 - w))
        y0 = float(rng.uniform(t + 1.0, size - t - 1.0 - h))
        if _overlaps(free, x0, y0, x0 + w, y0 + h, res, pad=params["corridor_w"] * 0.75):
            continue
        _fill_rect(free, kind, x0, y0, x0 + w, y0 + h, KIND_WALL, res)
    return free, kind, placed


# ============================================================================
# 3. 采样起终点
# ============================================================================
def _pick_start_goal(
    grid: GridMap, rng: np.random.Generator, params: dict
) -> tuple[tuple[float, float], tuple[float, float], float, dict[str, bool]] | None:
    """在与机器人可通行区域最大的连通块里，挑一对足够远的起终点。"""
    mask = grid.traversable(ROBOT_RADIUS + CLEARANCE_MARGIN)
    reach = grid.dist >= MAPGEN_FREE_RADIUS
    labels, n = graph.component_labels(mask)
    if n == 0:
        return None
    counts = np.bincount(labels.ravel())
    counts[0] = 0  # 背景不算
    main_label = int(np.argmax(counts))
    cand = reach & (labels == main_label)
    ys, xs = np.nonzero(cand)
    if xs.size < 20:
        return None

    min_d = MAPGEN_MIN_START_GOAL_DIST
    best = None
    for _ in range(_MAX_PAIR_TRIES):
        i = int(rng.integers(0, xs.size))
        sx, sy = grid.world_of(int(xs[i]), int(ys[i]))
        # 目标点距离向量化：一次算完，比 Python 循环快两个数量级
        dx = (xs + 0.5) * grid.res - sx
        dy = (ys + 0.5) * grid.res - sy
        d2 = dx * dx + dy * dy
        ok = d2 >= min_d * min_d
        if not ok.any():
            continue
        idx = np.nonzero(ok)[0]
        # 在够远的候选里随机挑一个（不总是最远点，否则地图多样性会下降）
        pick = int(rng.choice(idx))
        gx = float((xs[pick] + 0.5) * grid.res)
        gy = float((ys[pick] + 0.5) * grid.res)
        # 中间可能隔着墙：确认两点在最宽的连通块里（都来自 main_label，必然连通）
        checks = {
            "start_clearance": bool(grid.clearance(sx, sy) >= MAPGEN_FREE_RADIUS - 1e-9),
            "goal_clearance": bool(grid.clearance(gx, gy) >= MAPGEN_FREE_RADIUS - 1e-9),
            "distance": bool(math.hypot(gx - sx, gy - sy) >= min_d - 1e-9),
        }
        if checks["distance"]:
            best = ((sx, sy), (gx, gy), checks)
            break

    if best is None:
        return None
    (sx, sy), (gx, gy), checks = best
    yaw_goal = math.atan2(gy - sy, gx - sx)
    yaw = float(rng.uniform(-math.pi / 3, math.pi / 3)) + yaw_goal
    return (sx, sy), (gx, gy), yaw, checks


# ============================================================================
# 4. 主入口
# ============================================================================
_STYLES = {
    "rooms": _build_rooms,
    "warehouse": _build_warehouse,
    "clutter": _build_clutter,
}
_STYLE_ORDER = ("rooms", "warehouse", "clutter")


def make_map(seed: int, difficulty: str = "easy", style: str | None = None) -> MapSpec:
    """按种子造一张地图。同一个 ``(seed, difficulty, style)`` 永远得到同一张图。

    参数
    ----
    seed:
        非负整数。同一个种子必须生成同一张地图 —— 否则实验无法复现。
    difficulty:
        ``easy / medium / hard / dynamic`` 之一。
    style:
        可选，强制某一风格；默认按 ``seed % 3`` 轮换。

    异常
    ----
    RuntimeError: 试了 :data:`MAPGEN_MAX_TRIES` 次仍不满足五条约束。
        这不是「降级」的时候 —— 说明生成器或阈值有问题，必须让人看见。
    """
    if difficulty not in DIFFICULTY:
        raise ValueError(f"未知难度 {difficulty!r}，可选 {DIFFICULTIES}")
    params = DIFFICULTY[difficulty]
    base_style = style or _STYLE_ORDER[int(seed) % len(_STYLE_ORDER)]
    # 注意：不能用 Python 内置的 hash(str) —— 它受 PYTHONHASHSEED 影响，
    # 换个进程就变，同一种子会画出不同的地图，复现性直接崩掉。
    # 这里用难度在列表里的下标，稳定且可读。
    diff_code = DIFFICULTIES.index(difficulty)
    last_checks: dict[str, bool] = {}

    for attempt in range(MAPGEN_MAX_TRIES):
        # 每次重试换一个派生种子：同一个 base seed 的失败不会固定复现，
        # 但整体结果仍然只由 seed 决定（attempt 是确定性的）。
        rng = np.random.default_rng([int(seed), attempt, diff_code])
        free, kind, n_furn = _STYLES[base_style](rng, params, GRID_RES)
        grid = GridMap(free=free, kind=kind, res=GRID_RES)
        picked = _pick_start_goal(grid, rng, params)
        if picked is None:
            last_checks = {"pick_pair": False}
            continue
        start, goal, yaw, checks = picked

        # 约束 2：带 5cm 余量的可通行掩码上，起终点必须连通
        mask = grid.traversable(ROBOT_RADIUS + CLEARANCE_MARGIN)
        checks["connected"] = graph.connected(mask, grid.cell_of(*start), grid.cell_of(*goal))

        spec = MapSpec(
            seed=int(seed),
            difficulty=difficulty,
            style=base_style,
            grid=grid,
            start=start,
            goal=goal,
            start_yaw=yaw,
            n_furniture=n_furn,
            checks=checks,
        )
        # 约束 4（最短路径 >= 4 米）：**不跑 Dijkstra**，用下界代替测量。
        #   路径长度 >= 起终点直线距离（三角不等式），
        #   所以「直线距离 >= 6 米」已经证明了「路径 >= 6 米 >= 4 米」。
        #   在 400x400 的栅格上跑一次 Dijkstra 实测 340–430 毫秒，200 张图就是 70–86 秒，
        #   而这条约束的下界证明是免费的 —— 这是「用数学换算力」。
        spec.path_len = -1.0  # 真值留给需要它的阶段（S4 的 A* 会顺便给出）
        checks["euclid"] = bool(spec.start_goal_dist >= MAPGEN_MIN_START_GOAL_DIST)
        checks["path_len"] = bool(spec.start_goal_dist >= MAPGEN_MIN_PATH_LEN)
        last_checks = checks
        if spec.all_checks_pass:
            return spec

    raise RuntimeError(
        f"seed={seed} difficulty={difficulty} 试了 {MAPGEN_MAX_TRIES} 次仍不满足约束；"
        f"最后一次的检查结果：{last_checks}"
    )


# ============================================================================
# 5. 批量生成与缓存
# ============================================================================
def cache_path(difficulty: str, n: int, root: pathlib.Path, *, start_seed: int = 0) -> pathlib.Path:
    """缓存文件名里必须带起始种子 —— 否则 train(0..199) 和 benchmark(2000..2049)
    会撞到同一个文件名，评测时悄悄拿训练图当测试图，而且不会报错。
    这类 bug 只能靠命名纪律避免，测试抓不到。"""
    return (
        root / "outputs" / "_cache"
        / f"maps_{difficulty}_s{start_seed}_n{n}_v{CACHE_VERSION}.npz"
    )


def build_cache(
    difficulty: str,
    n: int,
    root: pathlib.Path,
    *,
    start_seed: int = 0,
    verbose: bool = True,
) -> pathlib.Path:
    """生成 ``n`` 张地图并写成一个 npz。种子是 ``start_seed .. start_seed+n-1``。"""
    path = cache_path(difficulty, n, root, start_seed=start_seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    kinds, starts, goals, metas, styles = [], [], [], [], []
    for k in range(n):
        spec = make_map(start_seed + k, difficulty)
        kinds.append(spec.grid.kind)
        starts.append(np.asarray(spec.start))
        goals.append(np.asarray(spec.goal))
        metas.append(
            np.array([spec.seed, spec.start_yaw, spec.path_len, spec.n_furniture, spec.start_goal_dist])
        )
        styles.append(spec.style)
        if verbose and (k + 1) % 25 == 0:
            print(f"    {difficulty}: {k + 1}/{n}")
    np.savez_compressed(
        path,
        kind=np.stack(kinds),
        start=np.stack(starts),
        goal=np.stack(goals),
        meta=np.stack(metas),
        style=np.asarray(styles, dtype="U9"),
        difficulty=np.asarray(difficulty),
        version=np.int32(CACHE_VERSION),
    )
    return path


def load_cache(path: pathlib.Path) -> list[MapSpec]:
    """读缓存，还原成 :class:`MapSpec` 列表。"""
    with np.load(path) as f:
        kind = f["kind"]
        starts = f["start"]
        goals = f["goal"]
        metas = f["meta"]
        styles = f["style"]
        difficulty = str(f["difficulty"])
    specs: list[MapSpec] = []
    for i in range(kind.shape[0]):
        seed = int(metas[i, 0])
        grid = GridMap(
            free=kind[i] == KIND_FREE,
            kind=kind[i],
            res=GRID_RES,
        )
        spec = MapSpec(
            seed=seed,
            difficulty=difficulty,
            style=str(styles[i]),
            grid=grid,
            start=(float(starts[i, 0]), float(starts[i, 1])),
            goal=(float(goals[i, 0]), float(goals[i, 1])),
            start_yaw=float(metas[i, 1]),
            path_len=float(metas[i, 2]),
            n_furniture=int(metas[i, 3]),
        )
        spec.checks = {"cached": True}
        specs.append(spec)
    return specs


def get_maps(
    difficulty: str,
    n: int,
    root: pathlib.Path,
    *,
    start_seed: int = 0,
    force: bool = False,
) -> list[MapSpec]:
    """优先读缓存，没有就生成。``force=True`` 强制重建。"""
    path = cache_path(difficulty, n, root, start_seed=start_seed)
    if path.exists() and not force:
        return load_cache(path)
    build_cache(difficulty, n, root, start_seed=start_seed)
    return load_cache(path)
