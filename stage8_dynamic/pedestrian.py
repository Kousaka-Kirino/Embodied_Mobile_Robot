"""
阶段 8 · 行人：让地图里出现「会动的障碍」。

为什么单独一个阶段
------------------
静态地图里，A* / DWA / PPO 都能把「绕开障碍」当成一个几何问题：障碍不动，
环境是 Markov 的，规划一次就能用一整回合。行人一动，地图每 0.1 s 就变一次，
同样的算法面临三个新问题：

1. **预测**：对方下一秒会在哪？看不见未来的规划只能事后刹车；
2. **交互**：两个都会避让的个体可能同时往同一侧躲（互相"让"到一起）；
3. **责任**：撞上行人不是「路径不优」，是安全事故 —— 不能只靠成功率衡量。

这个阶段只做最小可信的两件事：一个**可解释的行人模型**（够真、够快、确定），
以及一套**能指出失败原因**的诊断工具。更复杂的（社会力全模型、人群流、
意图预测）不在范围内，理由见 ``README``。

行人模型：三条规则
------------------
::

    v_des = 朝目标                     （1）目标驱动
    v_avoid = Σ 排斥力(机器人, 其他行人) （2）社会避让，1.5 m 内生效
    v_blocked = 切向绕行（前方 0.6 m 被墙挡住时）（3）墙体约束

三种 ``policy``：

- ``static``：站着不动。用来做「静态 vs 动态」的对照。
- ``linear``：在两点之间往返走（走廊里的通勤者）。
- ``social``：朝随机目标走，遇机器人/其他行人侧向让开（默认，最接近真实）。
- ``crossing``：横穿机器人到目标的连线（最危险的那一类）。

为什么不用 social force 原文
---------------------------
Helbing 的社会力模型有 6 个以上耦合参数，论文里的取值针对特定场景；
在 20 m × 20 m、行人数 ≤ 6 的仓库里，调参的时间会超过它带来的真实性。
本项目要的是**可复现、可解释、能压出失败**的行人，不是人群仿真器。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from stage0_env.config import (
    GRID_RES, PED_JITTER, PED_MAX, PED_RADIUS, PED_TURN_GAIN, ROBOT_RADIUS,
)

#: 行人朝目标走的期望速度（米/秒）；实际速度还会被 ``speed_range`` 限制。
PED_AVOID_RANGE = 1.50
#: 排斥力强度：离得越近，侧向修正越大。
PED_REPULSE_GAIN = 0.85
#: 个人空间：行人不会贴着机器人走，留出的额外间隙（米）。
PED_PERSONAL_SPACE = 0.10
#: 前方多少米被墙挡住就改走切向。
PED_WALL_LOOKAHEAD = 0.60
#: 行人离目标多近算「到过」，换下一个目标点（米）。
PED_GOAL_TOL = 0.35
#: 换目标时至少离现在多远（米）。
PED_RETARGET_MIN = 3.0
#: 行人之间不重叠的判定距离（米）。
PED_SEPARATION = 2.0 * PED_RADIUS
#: 沿路径看的距离（米）：太短会贴墙拐硬弯，太长会切墙角。
PED_LOOKAHEAD = 0.60
#: ``with_pos`` 的哨兵：不传 path 就沿用旧的，传 None 才清空。
_KEEP = object()


def _plan_for(grid, start_xy: np.ndarray, goal_xy: np.ndarray) -> np.ndarray | None:
    """给行人规划一条绕开墙的折线（A* + 拉直），可通行半径用行人半径。"""
    from stage4_astar.astar import plan

    res = plan(grid, start_xy, goal_xy, radius=PED_RADIUS, margin=0.02)
    if not res.success or res.path is None or len(res.path) < 2:
        return None
    return np.asarray(res.path, dtype=np.float64)


def _path_target(path: np.ndarray, xy: np.ndarray, lookahead: float) -> tuple[np.ndarray, int]:
    """沿 ``path`` 找「从 ``xy`` 的投影点再往前走 lookahead 米」的点。"""
    pts = np.asarray(path, dtype=np.float64)
    if len(pts) == 1:
        return pts[0], 0
    a, ab = pts[:-1], np.diff(pts, axis=0)
    seg_len2 = np.maximum(np.sum(ab * ab, axis=1), 1e-12)
    t = np.clip(np.sum((xy - a) * ab, axis=1) / seg_len2, 0.0, 1.0)
    proj = a + t[:, None] * ab
    j = int(np.argmin(np.hypot(*(proj - xy).T)))
    seg_len = np.hypot(*(ab.T))
    s = float(np.sum(seg_len[:j]) + t[j] * seg_len[j])
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    target_s = min(s + lookahead, float(cum[-1]))
    k = int(np.clip(np.searchsorted(cum, target_s, side="right") - 1, 0, len(pts) - 2))
    frac = 0.0 if seg_len[k] <= 1e-12 else (target_s - cum[k]) / seg_len[k]
    return pts[k] + frac * (pts[k + 1] - pts[k]), k


@dataclass
class Pedestrian:
    """一个行人。

    Attributes:
        index: 编号（画图与日志用）。
        pos: 当前位置 ``(x, y)``。
        heading: 朝向（弧度，世界系）。
        speed: 这一步的标量速度（米/秒）。
        goal: 当前目标点。
        waypoints: ``linear`` 策略的往返端点；空表示用 ``goal``。
        policy: ``static`` / ``linear`` / ``social`` / ``crossing``。
        radius: 半径（米）。
        path: 到当前目标的折线路径（``(M, 2)``，换目标后置 ``None`` 再重算）。
        path_i: 上次投影到的段号（只做加速，路径变了就归零）。
    """

    index: int
    pos: np.ndarray
    heading: float
    speed: float
    goal: np.ndarray
    waypoints: list[np.ndarray] = field(default_factory=list)
    policy: str = "social"
    radius: float = PED_RADIUS
    path: np.ndarray | None = None
    path_i: int = 0

    def with_pos(self, xy: np.ndarray, heading: float, speed: float,
                 *, goal: np.ndarray | None = None,
                 path: np.ndarray | None = _KEEP,
                 path_i: int | None = None) -> "Pedestrian":
        """返回移动后的副本（数据类不就地改，方便回放）。"""
        return Pedestrian(
            index=self.index,
            pos=np.asarray(xy, dtype=np.float64),
            heading=float(heading),
            speed=float(speed),
            goal=self.goal if goal is None else np.asarray(goal, dtype=np.float64),
            waypoints=self.waypoints,
            policy=self.policy,
            radius=self.radius,
            path=self.path if path is _KEEP else path,
            path_i=self.path_i if path_i is None else int(path_i),
        )


def ped_positions(peds) -> np.ndarray:
    """把行人列表压成 ``(N, 2)`` 数组（阶段 2 的相机与观测要这个形状）。"""
    if not peds:
        return np.zeros((0, 2), dtype=np.float64)
    return np.stack([np.asarray(p.pos, dtype=np.float64)[:2] for p in peds])


def _free_point(grid, rng: np.random.Generator, *, avoid: np.ndarray, min_clear: float) -> np.ndarray:
    """在可通行区域里随机取一个点，且离 ``avoid`` 至少 ``min_clear`` 米。"""
    for _ in range(200):
        ix = int(rng.integers(0, grid.nx))
        iy = int(rng.integers(0, grid.ny))
        if not grid.free[iy, ix]:
            continue
        x, y = grid.world_of(ix, iy)
        if grid.clearance(x, y) < PED_RADIUS + 0.05:
            continue
        if np.hypot(x - avoid[0], y - avoid[1]) < min_clear:
            continue
        return np.array([x, y], dtype=np.float64)
    raise RuntimeError("找不到合适的行人目标点：地图可通行区域太小")


def spawn_pedestrians(
    grid,
    rng: np.random.Generator,
    n: int,
    *,
    avoid_xy: np.ndarray,
    speed_range: tuple[float, float],
    policy: str = "social",
    min_clear_of_robot: float = 1.5,
    goal_xy: np.ndarray | None = None,
) -> list[Pedestrian]:
    """在 ``grid`` 上撒 ``n`` 个行人。

    Args:
        grid: 地图（要用 ``free`` / ``clearance``）。
        rng: 随机数发生器（同一 seed 必须给出同一批行人）。
        n: 数量（会被 ``PED_MAX`` 截断）。
        avoid_xy: 机器人起点/终点，撒点时要避开。
        speed_range: 每个行人的速度在 ``[lo, hi]`` 里均匀抽。
        policy: 行为策略，见模块 docstring。
        min_clear_of_robot: 离 ``avoid_xy`` 至少多远。
        goal_xy: 若有，``crossing`` 策略会横穿「起点 → goal_xy」的连线。
    """
    n = int(min(n, PED_MAX))
    if n <= 0:
        return []
    lo, hi = float(speed_range[0]), float(speed_range[1])
    out: list[Pedestrian] = []
    for i in range(n):
        start = _free_point(grid, rng, avoid=avoid_xy, min_clear=min_clear_of_robot)
        speed = float(rng.uniform(lo, hi))
        heading = float(rng.uniform(-np.pi, np.pi))
        waypoints: list[np.ndarray] = []
        goal = _free_point(grid, rng, avoid=avoid_xy, min_clear=1.0)
        if policy == "linear":
            a = start
            b = _free_point(grid, rng, avoid=avoid_xy, min_clear=PED_RETARGET_MIN)
            waypoints = [a, b]
            goal = b
        elif policy == "crossing" and goal_xy is not None:
            # 横穿：在「起点—目标」连线的垂直方向上找两个点，来回走
            line = np.asarray(goal_xy, dtype=np.float64) - np.asarray(avoid_xy, dtype=np.float64)
            n_len = float(np.hypot(line[0], line[1]))
            if n_len > 1e-6:
                nrm = np.array([-line[1], line[0]]) / n_len
                mid = 0.5 * (np.asarray(goal_xy, dtype=np.float64) + np.asarray(avoid_xy, dtype=np.float64))
                a = mid + nrm * 3.0
                b = mid - nrm * 3.0
                if grid.in_bounds_xy(a[0], a[1]) and grid.clearance(a[0], a[1]) > 0.5:
                    if grid.in_bounds_xy(b[0], b[1]) and grid.clearance(b[0], b[1]) > 0.5:
                        waypoints = [a, b]
                        goal = b
        out.append(
            Pedestrian(index=i, pos=start, heading=heading, speed=speed,
                       goal=goal, waypoints=waypoints, policy=policy)
        )
    return out


def _blocked(grid, xy: np.ndarray, *, radius: float = PED_RADIUS) -> bool:
    return (not grid.in_bounds_xy(float(xy[0]), float(xy[1]))) or grid.clearance(
        float(xy[0]), float(xy[1])) < radius + 0.02


def _steer_around(grid, xy: np.ndarray, heading: float, *, radius: float) -> float:
    """前方被墙挡住时，左右各试 30°、60°、90°，取第一个能走的方向。"""
    for delta in (0.5, -0.5, 1.0, -1.0, 1.6, -1.6):
        cand = heading + delta
        step = xy + PED_WALL_LOOKAHEAD * np.array([np.cos(cand), np.sin(cand)])
        if not _blocked(grid, step, radius=radius):
            return cand
    return heading + np.pi


def _best_direction(grid, xy: np.ndarray, heading: float, *, radius: float,
                    probe: float = PED_WALL_LOOKAHEAD) -> float:
    """在 16 个方向里挑「探针处净空最大、且尽量接近 ``heading``」的方向。

    比 ``_steer_around`` 多三件事：**会往后走**（死角里唯一的出路）、
    按净空大小排序而不是「第一个能走就算」、探针长度可调
    （窄走廊 1.1 m 时 0.6 m 的探针会扫到墙、误以为处处不通；只差
    0.05 m 就能挪出去时要用一步的长度去探）。
    """
    for p in (probe, 0.15, 0.05):
        best, best_score = heading, -np.inf
        for delta in np.linspace(-math.pi, math.pi, 16, endpoint=False):
            cand = heading + float(delta)
            step = xy + p * np.array([math.cos(cand), math.sin(cand)])
            if not grid.in_bounds_xy(float(step[0]), float(step[1])):
                continue
            clear = float(grid.clearance(float(step[0]), float(step[1])))
            if clear < radius + 0.02:
                continue
            score = min(clear, 1.0) + 0.6 * math.cos(float(delta))
            if score > best_score:
                best, best_score = cand, score
        if best_score > -np.inf:
            return best
    return heading + math.pi


def _repulsion(xy: np.ndarray, others: np.ndarray, *, gain: float) -> np.ndarray:
    """其他行人 + 机器人（``others`` 的第一行约定是机器人）的侧向排斥。"""
    if len(others) == 0:
        return np.zeros(2, dtype=np.float64)
    d = others[:, :2] - xy
    dist = np.hypot(d[:, 0], d[:, 1])
    close = (dist < PED_AVOID_RANGE) & (dist > 1e-6)
    if not np.any(close):
        return np.zeros(2, dtype=np.float64)
    weight = gain * (1.0 - dist[close] / PED_AVOID_RANGE) ** 2
    push = -(d[close] / dist[close, None]) * weight[:, None]
    return push.sum(axis=0)


def step_pedestrian(
    ped: Pedestrian,
    grid,
    *,
    robot_xy: np.ndarray,
    others: np.ndarray,
    dt: float,
    rng: np.random.Generator | None = None,
) -> Pedestrian:
    """推进一步一个行人，返回新状态。

    Args:
        ped: 当前状态。
        grid: 地图（墙体约束）。
        robot_xy: 机器人位置（社会避让要它）。
        others: 其他行人的位置 ``(N, 2)``（不含自己）。
        dt: 时间步（秒）。
        rng: 若给，加一点朝向抖动；``None`` 则完全确定。
    """
    if ped.policy == "static" or ped.speed <= 1e-6:
        return ped

    xy = np.asarray(ped.pos, dtype=np.float64)
    tgt = np.asarray(ped.goal, dtype=np.float64)
    delta = tgt - xy
    dist_goal = float(np.hypot(delta[0], delta[1]))
    new_goal: np.ndarray | None = None

    # （1）目标驱动：到过就换下一个点（linear 往返，social 重抽）
    if dist_goal <= PED_GOAL_TOL:
        if ped.policy == "linear" and len(ped.waypoints) == 2:
            # 到了其中一个端点就往回走（这里写反过一次：到 b 后又选了 b，等于原地踏步）
            other = ped.waypoints[0] if np.allclose(tgt, ped.waypoints[1]) else ped.waypoints[1]
            tgt = np.asarray(other, dtype=np.float64)
            new_goal = tgt
        elif rng is not None:
            tgt = _free_point(grid, rng, avoid=xy, min_clear=PED_RETARGET_MIN)
            new_goal = tgt
        delta = tgt - xy
        dist_goal = float(np.hypot(delta[0], delta[1]))

    # 沿路径走：行人不是粒子，他知道墙在哪（用同一套 A*），但不知道机器人会怎么走。
    # 换目标后 path=None，下一步会重算一条。
    if ped.path is None:
        ped = ped.with_pos(xy, ped.heading, ped.speed, path=_plan_for(grid, xy, tgt), path_i=0)
    if ped.path is not None:
        target_pt, _ = _path_target(ped.path, xy, PED_LOOKAHEAD)
        to_target = np.asarray(target_pt, dtype=np.float64) - xy
        n_len = float(np.hypot(to_target[0], to_target[1]))
        des = to_target / n_len if n_len > 1e-9 else delta / max(dist_goal, 1e-6)
    else:
        des = delta / max(dist_goal, 1e-6)

    # （3）墙体约束：沿路径从近到远试三个前视点（门口/墙根处 0.6 m 会说到墙里），
    #      仍然走不通就换一个「净空最大且尽量朝着目标」的方向。
    heading = 0.0
    moved = False
    for look in (PED_LOOKAHEAD, 0.35, 0.20):
        if ped.path is not None:
            target_pt, _ = _path_target(ped.path, xy, look)
            to_target = np.asarray(target_pt, dtype=np.float64) - xy
            n_len = float(np.hypot(to_target[0], to_target[1]))
            base = to_target / n_len if n_len > 1e-9 else des
        else:
            base = delta / max(dist_goal, 1e-6)
        # 社会避让：机器人挡在前方时侧向绕过去
        to_robot = np.asarray(robot_xy, dtype=np.float64) - xy
        d_robot = float(np.hypot(to_robot[0], to_robot[1]))
        cand_dir = base
        # 社会避让：只有 ``social`` 会主动躲机器人；``crossing`` / ``linear`` 是
        # 「不看路的通勤者」，沿着自己的路线直走 —— 这正是压测要逼出来的场景。
        if (ped.policy == "social" and 1e-6 < d_robot < PED_AVOID_RANGE
                and float(np.dot(base, to_robot / d_robot)) > 0.2):
            u = to_robot / d_robot
            side = 1.0 if (base[0] * u[1] - base[1] * u[0]) >= 0.0 else -1.0
            tang = np.array([-u[1] * side, u[0] * side])
            blend = float(np.clip((PED_AVOID_RANGE - d_robot) / 0.80, 0.0, 1.0))
            cand_dir = (1.0 - blend) * base + blend * (tang + 0.30 * base)
        if len(others):
            cand_dir = cand_dir + _repulsion(xy, others, gain=PED_REPULSE_GAIN)
        n_norm = float(np.hypot(cand_dir[0], cand_dir[1]))
        if n_norm > 1e-9:
            cand_dir = cand_dir / n_norm
        cand = float(np.arctan2(cand_dir[1], cand_dir[0]))
        step = ped.speed * dt
        cand_xy = xy + step * np.array([math.cos(cand), math.sin(cand)])
        if not _blocked(grid, cand_xy, radius=ped.radius):
            heading, new_xy, moved = cand, cand_xy, True
            break
    step = ped.speed * dt
    if not moved:
        # 卡在墙根/门口：按「这一步真的走得过去」的方向原地转向并迈一步（不掺惯性）
        heading = _best_direction(grid, xy, float(np.arctan2(des[1], des[0])),
                                  radius=ped.radius, probe=step)
        new_heading = heading
        cand_xy = xy + step * np.array([math.cos(heading), math.sin(heading)])
        new_xy = xy if _blocked(grid, cand_xy, radius=ped.radius) else cand_xy
    else:
        # 转向有惯性（PED_TURN_GAIN 越大转得越快），并加一点抖动
        err = float(np.arctan2(np.sin(heading - ped.heading), np.cos(heading - ped.heading)))
        turn = float(np.clip(err * PED_TURN_GAIN, -np.pi, np.pi))
        new_heading = ped.heading + turn * min(1.0, dt * 5.0)
        if rng is not None and PED_JITTER > 0.0:
            new_heading += float(rng.normal(0.0, PED_JITTER * 0.2))
        new_heading = float(np.arctan2(math.sin(new_heading), math.cos(new_heading)))
        # 按「转向后的朝向」重新落点；撞墙就原地不动（至少比穿墙好）
        new_xy = xy + step * np.array([math.cos(new_heading), math.sin(new_heading)])
        if _blocked(grid, new_xy, radius=ped.radius):
            new_xy = xy
    # 个人空间：只有会看路的 ``social`` 行人才会主动保持距离。
    # 注意这里**不能只沿径向推开**：机器人在前面慢慢挪时，行人会被顶在原地，
    # 机器人又因为「离人太近」不敢动 —— 两边一起卡死（阶段 8 实测 crowded 成功率 40%）。
    # 所以推开的同时沿切向滑一步，挑「更接近自己目标」的那一侧。
    if ped.policy == "social":
        away = new_xy - np.asarray(robot_xy, dtype=np.float64)
        d_new = float(np.hypot(away[0], away[1]))
        personal = ROBOT_RADIUS + ped.radius + PED_PERSONAL_SPACE
        if d_new < personal:
            u = away / d_new if d_new > 1e-9 else np.array([1.0, 0.0])
            t1 = np.array([-u[1], u[0]])
            t2 = -t1
            tang = t1 if float(np.dot(t1, base)) >= float(np.dot(t2, base)) else t2
            for a in (np.deg2rad(50.0), np.deg2rad(30.0), 0.0):
                ring = personal * (math.cos(a) * u + math.sin(a) * tang)
                cand = np.asarray(robot_xy, dtype=np.float64) + ring
                if not _blocked(grid, cand, radius=ped.radius):
                    new_xy = cand
                    break
    # 朝向统一到 (-pi, pi]，否则会累加成 -1330° 这种数、图和日志都没法看
    heading_wrapped = float((new_heading + math.pi) % (2.0 * math.pi) - math.pi)
    return ped.with_pos(
        new_xy, heading_wrapped, ped.speed,
        goal=new_goal, path=(None if new_goal is not None else ped.path),
    )


def _separate(peds: list[Pedestrian], grid, *, target: float) -> list[Pedestrian]:
    """硬分离：两行人靠得比 ``target`` 还近就各退一步（软排斥管不住对撞）。"""
    n = len(peds)
    if n < 2:
        return peds
    pos = np.stack([np.asarray(p.pos, dtype=np.float64) for p in peds])
    moved = False
    for _ in range(4):
        d = pos[:, None, :] - pos[None, :, :]
        dist = np.hypot(d[:, :, 0], d[:, :, 1])
        np.fill_diagonal(dist, np.inf)
        i, j = np.unravel_index(int(np.argmin(dist)), dist.shape)
        if dist[i, j] >= target:
            break
        u = (pos[i] - pos[j]) / max(float(dist[i, j]), 1e-6)
        push = 0.5 * (target - float(dist[i, j])) * u
        cand = [pos[i] + push, pos[j] - push]
        for k, c in ((i, cand[0]), (j, cand[1])):
            if grid.in_bounds_xy(float(c[0]), float(c[1])) and grid.clearance(
                float(c[0]), float(c[1])
            ) >= peds[k].radius:
                pos[k] = c
                moved = True
    if not moved:
        return peds
    return [p.with_pos(pos[k], p.heading, p.speed) for k, p in enumerate(peds)]


def step_all(
    peds: list[Pedestrian],
    grid,
    robot_xy: np.ndarray,
    *,
    dt: float,
    rng: np.random.Generator | None = None,
) -> list[Pedestrian]:
    """同时推进所有行人（互相当作「别人」，不互相遮挡顺序），最后做一次硬分离。"""
    out: list[Pedestrian] = []
    for p in peds:
        others = np.stack([q.pos for q in peds if q.index != p.index]) if len(peds) > 1 else np.zeros((0, 2))
        out.append(step_pedestrian(p, grid, robot_xy=robot_xy, others=others, dt=dt, rng=rng))
    return _separate(out, grid, target=2.0 * PED_RADIUS + 0.02)


def nearest_pedestrian_distance(peds, xy: np.ndarray) -> float:
    """机器人到最近行人中心的距离（米）；没有行人返回 ``inf``。"""
    if not peds:
        return float("inf")
    p = np.stack([np.asarray(q.pos, dtype=np.float64) for q in peds])
    return float(np.min(np.hypot(p[:, 0] - xy[0], p[:, 1] - xy[1])))


def hits_pedestrian(peds, xy: np.ndarray, *, robot_radius: float) -> bool:
    """机器人与行人是否重叠（圆心距 < 半径和）。"""
    if not peds:
        return False
    return nearest_pedestrian_distance(peds, xy) < robot_radius + PED_RADIUS


__all__ = [
    "PED_AVOID_RANGE",
    "PED_GOAL_TOL",
    "PED_REPULSE_GAIN",
    "PED_WALL_LOOKAHEAD",
    "Pedestrian",
    "hits_pedestrian",
    "nearest_pedestrian_distance",
    "ped_positions",
    "spawn_pedestrians",
    "step_all",
    "step_pedestrian",
]
