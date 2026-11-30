"""
阶段 9 · 视觉关键场景：一排椅子，两种策略，一个必须不同的数字。

场景长什么样
------------
- 地图和 A* 路径来自阶段 1/4，和前面所有阶段一致；
- 路径中段摆 3 把椅子（半径 0.20 m），**只画进相机，不写进栅格**；
- 车用同一个 DWA（阶段 5）沿路径走，区别只在「栅格里有没有椅子」：

===========================  ==========================================
策略                          它看见了什么
===========================  ==========================================
``BlindPolicy``               只有 LiDAR 栅格 → 椅子是不存在的
``VisionPolicy``              RGB → CNN → 语义图 → 障碍像素 → 栅格更新 → 重规划
``OraclePolicy``              真值椅子（上限，用来看「视觉差在哪」）
===========================  ==========================================

关键设计：**看到就要重新规划**
------------------------------
只把障碍喂给 DWA 是不够的。DWA 是局部规划器：当椅子正好压在局部目标
（前视 1.2 m）后面时，所有朝目标的前向轨迹都会撞进椅子圆里被否决，
车只会原地打转 —— 实测「只喂障碍不重规划」的 Oracle：撞椅子 0%，但超时 100%。

真实系统的做法是：视觉障碍写进局部代价地图 → 全局规划器绕开 → DWA 跟踪新路。
所以这里的三个策略共享同一套「占据栅格 + A* + DWA」的循环，差别只在
**栅格从哪来**。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from stage0_env.config import CONTROL_DT, GOAL_RADIUS, GRID_RES, ROBOT_RADIUS, SIM_DT
from stage0_env.kinematics import limit_twist, rk4_step
from stage4_astar.astar import plan, smooth_path
from stage5_dwa.dwa import DwaController
from stage9_vision.chairs import (
    Chair,
    chairs_array,
    collides,
    grid_with_cells,
    grid_with_chairs,
    overlay_chairs,
    place_chairs,
)
from stage9_vision.dataset import paint, style_for
from stage9_vision.fusion import detect_obstacles, sem_to_cells
from stage2_perception.camera import render_semantic

#: 视觉每拍多花的时间预算：渲染 + 分割 + 融合。超过它就不是「10 Hz 能跑」的方案。
VISION_BUDGET_MS = 25.0


@dataclass(frozen=True)
class Scenario:
    """一个「椅子场景」的全部素材。"""

    map_seed: int
    difficulty: str
    grid: object
    start: tuple[float, float, float]
    goal: tuple[float, float]
    path: np.ndarray
    chairs: list[Chair]

    def describe(self) -> str:
        return f"seed={self.map_seed} 路径 {self.path_len:.2f} m 椅子 {len(self.chairs)} 把"

    @property
    def path_len(self) -> float:
        return float(np.sum(np.linalg.norm(np.diff(self.path, axis=0), axis=1)))


@dataclass
class TrapResult:
    """一回合的结果。"""

    map_seed: int
    policy: str
    success: bool
    outcome: str
    t: float
    steps: int
    travelled: float
    min_chair_gap: float
    n_detected: int = 0
    n_replan: int = 0
    extra: dict = field(default_factory=dict)

    def as_row(self) -> dict:
        return {
            "seed": self.map_seed,
            "policy": self.policy,
            "success": self.success,
            "outcome": self.outcome,
            "t": round(self.t, 2),
            "travelled": round(self.travelled, 2),
            "min_chair_gap": round(self.min_chair_gap, 3),
            "n_detected": self.n_detected,
            "n_replan": self.n_replan,
        }


def build_scenario(
    map_seed: int,
    *,
    difficulty: str = "easy",
    n_chairs: int = 3,
    seed: int = 0,
) -> Scenario:
    """生成一个椅子场景：地图 → A* → 拉直 → 沿路径摆椅子。"""
    from stage1_maps.mapgen import make_map

    spec = make_map(int(map_seed), difficulty)
    res = plan(spec.grid, spec.start, spec.goal)
    if not res.success:
        raise RuntimeError(f"种子 {map_seed} 的 A* 失败：{res.reason}")
    path = smooth_path(res.path, spec.grid)
    rng = np.random.default_rng([int(map_seed), seed])
    chairs = place_chairs(
        spec.grid,
        path,
        rng,
        n_chairs,
        start_xy=spec.start,
        goal_xy=spec.goal,
    )
    return Scenario(
        map_seed=int(map_seed),
        difficulty=difficulty,
        grid=spec.grid,
        start=(float(spec.start[0]), float(spec.start[1]), float(spec.start_yaw)),
        goal=(float(spec.goal[0]), float(spec.goal[1])),
        path=np.asarray(path, dtype=np.float64),
        chairs=chairs,
    )


# ==== 三种策略 ====


class _BaseDwa:
    """共享的闭环：belief grid → A* → DWA。子类只决定 belief grid 怎么来。"""

    name = "base"
    # 早期试过 NEED_HITS / persist 两个字段（格级时序确认 + 只保留当帧），
    # 实测都会让检测晚半拍、vision 成功率从 100% 掉到 80%，已删除。

    def __init__(
        self, *, detect_every: int = 2, replan_period: float = 1.0, min_fresh: int = 12
    ) -> None:
        self.dwa = DwaController()
        self.detect_every = max(1, int(detect_every))
        self.replan_period = float(replan_period)
        self.min_fresh = int(min_fresh)
        self.carve_after = 5  # 连续 5 拍「没有一条候选可行」→ 擦掉脚底下的幻影
        self._blocked_streak = 0
        self.n_carve = 0
        self._k = 0
        self._clock = 0.0
        self._cells: set[tuple[int, int]] = set()
        self._grid = None  # belief grid（含视觉障碍）
        self._path: np.ndarray | None = None
        self._last_plan = -1e9
        self.n_detected = 0
        self.n_replan = 0
        self._hits: dict[tuple[int, int], int] = {}
        self.stage_ms: list[float] = []

    # ---- 子类实现：这一拍看到了哪些障碍像素（返回栅格坐标）----
    def scan(self, sc: Scenario, state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)

    def reset(self) -> None:
        self.dwa.reset()
        self._k = 0
        self._clock = 0.0
        self._cells = set()
        self._grid = None
        self._path = None
        self._last_plan = -1e9
        self.n_detected = 0
        self.n_replan = 0
        self.n_carve = 0
        self._blocked_streak = 0
        self._hits = {}
        self.stage_ms = []

    def _belief_grid(self, sc: Scenario):
        if self._grid is None:
            if not self._cells:
                self._grid = sc.grid
            else:
                iy = np.array([c[0] for c in self._cells], dtype=np.int64)
                ix = np.array([c[1] for c in self._cells], dtype=np.int64)
                self._grid = grid_with_cells(sc.grid, iy, ix)
        return self._grid

    def _replan(self, sc: Scenario, state: np.ndarray) -> None:
        grid = self._belief_grid(sc)
        res = plan(grid, (float(state[0]), float(state[1])), sc.goal)
        if res.success:
            self._path = np.asarray(smooth_path(res.path, grid), dtype=np.float64)
            self.n_replan += 1

    def _carve_around(self, xy: np.ndarray, radius: float = 1.20) -> int:
        """把机器人周围 ``radius`` 内的视觉格子擦掉，返回擦掉的个数。

        这是「相机和激光吵架时先听激光」的具体实现：车已经站在这里、激光
        也没说前面有东西，那么还挡在脚底下的格子只能是分割幻影。
        """
        if not self._cells:
            return 0
        keep = set()
        removed = 0
        for iy, ix in self._cells:
            x = (ix + 0.5) * GRID_RES
            y = (iy + 0.5) * GRID_RES
            if (x - xy[0]) ** 2 + (y - xy[1]) ** 2 <= radius**2:
                removed += 1
            else:
                keep.add((iy, ix))
        if removed:
            self._cells = keep
            self._hits = {k: v for k, v in self._hits.items() if k in keep}
            self._grid = None
            self.n_carve += removed
        return removed

    def step(self, sc: Scenario, state: np.ndarray):
        self._clock += CONTROL_DT
        if self._k % self.detect_every == 0:
            t0 = time.perf_counter()
            iy, ix = self.scan(sc, state)
            if len(iy):
                # 这里**不**做「同一格连续两帧才确认」的时序过滤。
                # 试过：格子会随视角移动，同一个物理椅子在不同帧落到不同格，
                # 计数永远攒不到 2，检测晚 0.2 s 就足以让 vision 从 100% 掉到 80%。
                # 真要抑制单帧误检，应该在**世界坐标的连通块**上做跨帧确认，
                # 而不是在像素格上——这一阶段用 carve（见下）兜底。
                before = len(self._cells)
                self._cells.update(zip(iy.tolist(), ix.tolist()))
                fresh = len(self._cells) - before
                self.n_detected = len(self._cells)
                if fresh >= self.min_fresh and self._clock - self._last_plan >= self.replan_period:
                    self._grid = None  # 有新增 → 重建 belief grid
                    self._replan(sc, state)
                    self._last_plan = self._clock
            if self.name == "vision":
                self.stage_ms.append((time.perf_counter() - t0) * 1000.0)
        self._k += 1
        if self._path is None:
            self._replan(sc, state)
            self._last_plan = self._clock
        grid = self._belief_grid(sc)
        res = self.dwa.step(state, self._path, grid, sc.goal, obstacle_margin=0.06)
        # 被自己的视觉障碍围死时：擦掉脚底下的幻影，重新规划。
        if res.reason == "blocked":
            self._blocked_streak += 1
        else:
            self._blocked_streak = 0
        if self._blocked_streak >= self.carve_after:
            if self._carve_around(np.asarray(state[:2], dtype=np.float64)):
                self._replan(sc, state)
                self._last_plan = self._clock
            self._blocked_streak = 0
        return float(res.v), float(res.w)


class BlindPolicy(_BaseDwa):
    """只看栅格 —— 椅子在它眼里不存在。"""

    name = "blind"


class OraclePolicy(_BaseDwa):
    """看真值椅子（上限）：开局就把椅子写进 belief grid。"""

    name = "oracle"
    # 真值策略不需要任何确认延迟，看到即写。

    def __init__(self, **kw) -> None:
        super().__init__(**kw)
        self._prepared = False

    def reset(self) -> None:
        super().reset()
        self._prepared = False

    def scan(self, sc: Scenario, state: np.ndarray):
        if self._prepared:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
        self._prepared = True
        # 用「椅子圆盘」直接写栅格（等价于完美的视觉，只是没有分割误差）
        grid = grid_with_chairs(sc.grid, sc.chairs)
        rows, cols = np.nonzero(sc.grid.free & ~grid.free)
        return rows.astype(np.int64), cols.astype(np.int64)


class VisionPolicy(_BaseDwa):
    """看相机：RGB → 分割 → 障碍像素 → belief grid。"""

    name = "vision"

    def __init__(self, model, *, detect_every: int = 2, seed: int = 0, **kw) -> None:
        super().__init__(detect_every=detect_every, **kw)
        self.model = model
        self.rng = np.random.default_rng(seed)

    def scan(self, sc: Scenario, state: np.ndarray):
        from stage9_vision.model import predict

        pose = (float(state[0]), float(state[1]), float(state[2]))
        sem = render_semantic(sc.grid, pose, goal=sc.goal, goal_zone=True)
        if sc.chairs:  # 椅子只出现在相机里，栅格里没有它们
            sem = overlay_chairs(sem, pose, sc.chairs)
        rgb = paint(sem, style_for(self.rng), self.rng)
        pred = predict(self.model, rgb[None])[0]
        return sem_to_cells(pred, pose)


# ==== 跑一回合 ====


def run_episode(
    sc: Scenario,
    policy: _BaseDwa,
    *,
    max_t: float = 60.0,
    stop_at: float = GOAL_RADIUS,
    trace: list | None = None,
) -> TrapResult:
    """用固定步长闭环跑到终点 / 撞上 / 超时。

    ``trace`` 传入一个列表时，每拍把 ``(x, y)`` 追加进去（画图、审计用）。
    """
    policy.reset()
    state = np.array([sc.start[0], sc.start[1], sc.start[2], 0.0, 0.0], dtype=np.float64)
    t = 0.0
    travelled = 0.0
    min_gap = float("inf")
    prev = state[:2].copy()
    outcome = "timeout"
    n_sub = max(1, int(round(CONTROL_DT / SIM_DT)))
    steps = 0
    while t < max_t - 1e-9:
        v_cmd, w_cmd = policy.step(sc, state)
        v, w = limit_twist(state[3], state[4], v_cmd, w_cmd, CONTROL_DT)
        for _ in range(n_sub):
            state = rk4_step(state, v, w, SIM_DT)
        steps += 1
        t += CONTROL_DT
        travelled += float(np.linalg.norm(state[:2] - prev))
        prev = state[:2].copy()
        if trace is not None:
            trace.append((float(state[0]), float(state[1])))
        if sc.chairs:
            min_gap = min(min_gap, min(c.distance_to(state[:2]) for c in sc.chairs))
        # 先判撞椅子（椅子不在栅格里，必须单独判）
        if collides((state[0], state[1]), sc.chairs):
            outcome = "hit_chair"
            break
        if sc.grid.clearance(float(state[0]), float(state[1])) < ROBOT_RADIUS:
            outcome = "hit_wall"
            break
        if np.hypot(state[0] - sc.goal[0], state[1] - sc.goal[1]) <= stop_at:
            outcome = "reached"
            break

    return TrapResult(
        map_seed=sc.map_seed,
        policy=policy.name,
        success=outcome == "reached",
        outcome=outcome,
        t=t,
        steps=steps,
        travelled=travelled,
        min_chair_gap=float(min_gap if np.isfinite(min_gap) else np.nan),
        n_detected=int(policy.n_detected),
        n_replan=int(policy.n_replan),
        extra={
            "stage_ms_mean": float(np.mean(policy.stage_ms)) if policy.stage_ms else None
        },
    )


def run_suite(
    seeds,
    *,
    model=None,
    n_chairs: int = 3,
    difficulty: str = "easy",
    max_t: float = 60.0,
) -> dict[str, list[TrapResult]]:
    """同一批种子跑三种策略，返回 ``{policy: [结果...]}``。"""
    out: dict[str, list[TrapResult]] = {"blind": [], "vision": [], "oracle": []}
    for s in seeds:
        sc = build_scenario(int(s), difficulty=difficulty, n_chairs=n_chairs)
        out["blind"].append(run_episode(sc, BlindPolicy(), max_t=max_t))
        out["oracle"].append(run_episode(sc, OraclePolicy(), max_t=max_t))
        if model is not None:
            out["vision"].append(run_episode(sc, VisionPolicy(model, seed=int(s)), max_t=max_t))
    return out


def summarize(results: list[TrapResult]) -> dict:
    """一个策略的汇总：成功率、撞椅子率、平均用时。"""
    n = max(1, len(results))
    return {
        "n": len(results),
        "success": sum(r.success for r in results) / n,
        "hit_chair": sum(r.outcome == "hit_chair" for r in results) / n,
        "hit_wall": sum(r.outcome == "hit_wall" for r in results) / n,
        "timeout": sum(r.outcome == "timeout" for r in results) / n,
        "mean_t": float(np.mean([r.t for r in results])),
        "mean_gap": float(np.nanmean([r.min_chair_gap for r in results])),
        "mean_ms": float(
            np.nanmean([r.extra["stage_ms_mean"] for r in results if r.extra["stage_ms_mean"]])
        )
        if any(r.extra["stage_ms_mean"] for r in results)
        else float("nan"),
    }


def table(suite: dict[str, list[TrapResult]]) -> str:
    """把 :func:`summarize` 排成一张能贴进 README 的表。"""
    head = (
        f"{'策略':<8}{'成功':>7}{'撞椅子':>8}{'撞墙':>7}{'超时':>7}"
        f"{'平均用时':>10}{'最近椅子':>10}{'视觉耗时':>10}"
    )
    lines = [head, "-" * 70]
    for name, res in suite.items():
        s = summarize(res)
        ms = "—" if not np.isfinite(s["mean_ms"]) else f"{s['mean_ms']:.1f} ms"
        lines.append(
            f"{name:<8}{s['success']:>6.0%}{s['hit_chair']:>8.0%}{s['hit_wall']:>7.0%}"
            f"{s['timeout']:>7.0%}{s['mean_t']:>9.1f}s{s['mean_gap']:>9.2f}m{ms:>11}"
        )
    return "\n".join(lines)


__all__ = [
    "BlindPolicy",
    "OraclePolicy",
    "Scenario",
    "TrapResult",
    "VISION_BUDGET_MS",
    "VisionPolicy",
    "build_scenario",
    "chairs_array",
    "detect_obstacles",
    "run_episode",
    "run_suite",
    "summarize",
    "table",
]
