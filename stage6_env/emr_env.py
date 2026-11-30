"""
阶段 6 · Gymnasium 环境：把前五个阶段拼成一个能训练的东西。

一次 ``step`` 做了什么
----------------------
::

    a ∈ [-1,1]²  ──action_to_twist──▶  (v_cmd, ω_cmd)
                          │
                          ├─ limit_twist（电机惯性 + 加速度上限）
                          ├─ 5 × rk4_step(0.02 s)  ⇒ 0.1 s 后的车姿
                          ├─ 碰撞/到达/超时/卡死 判定
                          ├─ 激光扫描（10 Hz）+ BEV 语义（5 Hz，保持上一帧）
                          └─ 123 维观测 + 奖励

为什么要包成 Gymnasium
----------------------
不是为了"看起来标准"，而是为了拿到三件现成的东西：

1. ``gymnasium.utils.env_checker.check_env`` —— 一个第三方写的、不会惯着你的
   一致性检查（dtype、边界、seed 可复现、reset 必须有 info……）。阶段 0–5
   的验收都是我自己写的判据，这里第一次引入外部标准。
2. ``stable_baselines3`` 的 ``PPO`` 直接吃 ``gym.Env``，不用手写 rollout。
3. ``Monitor`` / ``VecEnv`` 能自动记录每回合的回报与长度，省掉一堆记账代码。

三个契约（写在 ``stage0_env/config.py`` 里，别在这里改）
-------------------------------------------------------
- 频率：控制 10 Hz、仿真 50 Hz、一拍 = 5 个子步；
- 观测：123 维 float32，全部在 ``[-1, 1]``；激光历史 3 帧 × 36 扇区；
- 终止：``terminated`` 只给「到达」和「碰撞」；超时与卡死是 ``truncated``。
  这个区分不是学术洁癖：SB3 在 ``truncated`` 的转移上仍然做 bootstrap，
  混用会让价值函数学到「时间到了就该死」的怪结论。

动态障碍放在阶段 8
------------------
现在 ``dynamic`` 难度只是「更密的静态地图」，行人是阶段 8 的内容。这样安排是
有意的：先证明静止环境里 PPO 能学到东西，再引入非平稳性，否则你分不清
「学不动」是算法问题还是环境太难。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from stage0_env.config import (
    ACTION_DIM,
    CAMERA_HZ,
    CONTROL_DT,
    DIFFICULTY,
    FAILURE_MODES,
    GOAL_RADIUS,
    LIDAR_R_MAX,
    OBS_DIM,
    ROBOT_RADIUS,
    SPLITS,
)
from stage0_env.kinematics import wrap_angle
from stage1_maps.grid import GridMap
from stage1_maps.mapgen import MapSpec, make_map
from stage2_perception.camera import render_semantic, sem_ratio
from stage2_perception.lidar import scan, to_bins, wedge_clearance
from stage2_perception.observation import ObservationBuilder
from stage4_astar.astar import plan as astar_plan
from stage4_astar.astar import smooth_path
from stage6_env.dynamics import clip_action, execute, twist_of
from stage6_env.episode import EpisodeTracker, collides
from stage6_env.potential import PathPotential
from stage6_env.reward import RewardTerms, reward_terms
from stage8_dynamic.pedestrian import (
    Pedestrian,
    hits_pedestrian,
    nearest_pedestrian_distance,
    ped_positions,
    spawn_pedestrians,
    step_all,
)

#: 一次控制步够不够切一帧新语义图（10 Hz 控制 / 5 Hz 相机 = 每 2 拍换一帧）。
SEM_EVERY = max(1, int(round((1.0 / CONTROL_DT) / CAMERA_HZ)))


@dataclass
class EpisodeResult:
    """一回合的最终账本，评测脚本（阶段 10）直接收这个。"""

    outcome: str
    success: bool
    t: float
    steps: int
    travelled: float
    min_clearance: float
    distance: float
    map_seed: int
    difficulty: str

    @property
    def failure(self) -> str | None:
        return None if self.success else self.outcome

    def as_row(self) -> dict[str, Any]:
        return {
            "outcome": self.outcome,
            "success": self.success,
            "t": self.t,
            "steps": self.steps,
            "travelled": self.travelled,
            "min_clearance": self.min_clearance,
            "distance": self.distance,
            "map_seed": self.map_seed,
            "difficulty": self.difficulty,
        }


class EMREnv(gym.Env):
    """差速小车在 2D 栅格地图里找路的 Gymnasium 环境。

    Args:
        difficulty: ``easy`` / ``medium`` / ``hard`` / ``dynamic`` / ``mixed``
            （``mixed`` 每回合在 easy/medium/hard 里均匀抽一个）。
        split: 种子分区 ``train`` / ``val`` / ``test`` / ``demo``（见 ``SPLITS``）。
        map_seed: 固定地图种子（评测专用）；给了就不再按 split 抽。
        noise: 激光是否加噪声；训练关掉可以更快收敛，评测必须打开。
        max_episode_steps: 覆盖 ``EPISODE_T_MAX``（调试用，评测不要动）。
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        difficulty: str = "easy",
        split: str = "train",
        map_seed: int | None = None,
        noise: bool = True,
        max_episode_steps: int | None = None,
    ) -> None:
        super().__init__()
        if difficulty not in DIFFICULTY and difficulty != "mixed":
            raise ValueError(f"未知难度 {difficulty!r}，可选 {list(DIFFICULTY)} 或 'mixed'")
        if split not in SPLITS:
            raise ValueError(f"未知分区 {split!r}，可选 {list(SPLITS)}")
        self.difficulty = difficulty
        self.split = split
        self.map_seed = map_seed
        # 构造时/ set_map 指定的地图是「钉住的」，reset 不能再随机换；
        # 只靠 reset(seed=...) 抽出来的那张不算钉住，否则第二次 reset
        # 会绕过随机数生成器、把噪声序列错开（同 seed 不再逐位复现）。
        self._map_pinned = map_seed is not None
        self.noise = noise
        self.max_episode_steps = max_episode_steps

        self.action_space = spaces.Box(-1.0, 1.0, shape=(ACTION_DIM,), dtype=np.float32)
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(OBS_DIM,), dtype=np.float32)

        self._rng = np.random.default_rng(0)
        self._builder = ObservationBuilder()
        self._spec: MapSpec | None = None
        #: 本回合的行人（只有 n_ped > 0 的难度才有）。
        self.peds: list[Pedestrian] = []
        self._ped_rng = np.random.default_rng(0)
        self._state = np.zeros(5, dtype=float)
        self._prev_action = np.zeros(2, dtype=float)
        self._ranges = np.full(360, LIDAR_R_MAX, dtype=float)
        self._sem: np.ndarray | None = None
        self._tracker: EpisodeTracker | None = None
        self._last_terms: RewardTerms | None = None
        self._route: np.ndarray | None = None
        self._n_sem_ticks = 0
        self.render_mode = None

    # ------------------------------------------------------------------ 属性
    @property
    def grid(self) -> GridMap:
        assert self._spec is not None, "还没 reset"
        return self._spec.grid

    @property
    def goal(self) -> tuple[float, float]:
        assert self._spec is not None, "还没 reset"
        return self._spec.goal

    @property
    def state(self) -> np.ndarray:
        return self._state.copy()

    @property
    def tracker(self) -> EpisodeTracker:
        assert self._tracker is not None, "还没 reset"
        return self._tracker

    @property
    def last_reward_terms(self) -> RewardTerms | None:
        return self._last_terms

    # ------------------------------------------------------------------ 地图
    def _pick_map(self, options: dict[str, Any] | None) -> tuple[int, str]:
        opts = options or {}
        diff = str(opts.get("difficulty", self.difficulty))
        if diff == "mixed":
            diff = str(self._rng.choice(["easy", "medium", "hard"]))
        seed = opts.get("map_seed", self.map_seed)
        if seed is None:
            lo, hi = SPLITS[self.split]
            seed = int(self._rng.integers(lo, hi + 1))
        return int(seed), diff

    def set_map(self, map_seed: int, difficulty: str | None = None) -> None:
        """直接指定地图（阶段 10 的批量评测用）。"""
        diff = difficulty or (self.difficulty if self.difficulty != "mixed" else "medium")
        self._spec = make_map(int(map_seed), diff)
        self.map_seed = int(map_seed)
        self._map_pinned = True

    # ------------------------------------------------------------------ 观测
    def _scan(self) -> np.ndarray:
        return scan(self.grid, self.state, rng=self._rng, noise=self.noise)

    def _min_range(self, ranges: np.ndarray) -> float:
        valid = ranges[~np.isnan(ranges)]
        return float(valid.min()) if len(valid) else LIDAR_R_MAX

    def _build_obs(self) -> np.ndarray:
        assert self._spec is not None
        if self._sem is None:
            self._sem = render_semantic(
                self.grid, self.state, goal=self._spec.goal, goal_zone=True
            )
        return self._builder.build(
            self.state,
            self._spec.goal,
            self._prev_action,
            self._ranges,
            sem=self._sem,
            peds=ped_positions(self.peds),
        )

    # ------------------------------------------------------------------ 重置
    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(int(seed))
            if not self._map_pinned:
                # 让 _pick_map 重新抽一次：随机数序列与上一次 reset 对齐，
                # 扫描噪声才能逐位复现。
                self.map_seed = None
        map_seed, diff = self._pick_map(options)
        if options and options.get("map_seed") is not None:
            self.set_map(map_seed, diff)
        elif self._spec is None or self._spec.seed != map_seed or self._spec.difficulty != diff:
            self._spec = make_map(map_seed, diff)
            self.map_seed = map_seed
        spec = self._spec
        assert spec is not None

        self._state = np.array(
            [spec.start[0], spec.start[1], wrap_angle(float(spec.start_yaw)), 0.0, 0.0],
            dtype=float,
        )
        self._prev_action = np.zeros(2, dtype=float)
        self._ranges = self._scan()
        self._builder.reset(self._ranges)

        # 行人：只由地图种子决定（同一 seed + 同一帧数 → 逐位复现）。
        ped_cfg = DIFFICULTY[spec.difficulty]
        opts = options or {}
        n_ped = int(opts.get("n_ped", ped_cfg["n_ped"]))
        ped_speed = tuple(opts.get("ped_speed", ped_cfg["ped_speed"]))
        ped_policy = str(opts.get("ped_policy", ped_cfg["ped_policy"]))
        self._ped_rng = np.random.default_rng([int(spec.seed), int(n_ped), 0x5EED])
        self.peds = spawn_pedestrians(
            self.grid,
            self._ped_rng,
            n_ped,
            avoid_xy=np.asarray(spec.start, dtype=float),
            speed_range=ped_speed,
            policy=ped_policy,
            goal_xy=np.asarray(spec.goal, dtype=float),
        )
        self._sem = render_semantic(
            self.grid,
            self._state,
            pedestrians=ped_positions(self.peds),
            goal=spec.goal,
            goal_zone=True,
        )
        self._n_sem_ticks = 0

        goal = spec.goal
        self._tracker = EpisodeTracker(grid=self.grid, goal=goal, start_xy=spec.start)
        self._tracker.reset(self._state)
        self._last_terms = None

        # 路径势：A* + 拉直，只用于奖励塑形，不进观测（见 potential.py 的说明）。
        self._potential: PathPotential | None = None
        plan = astar_plan(self.grid, spec.start, goal)
        if plan.success:
            self._potential = PathPotential.from_path(smooth_path(plan.path, self.grid))
        self._phi = (
            float(self._potential.value(self._state[:2])) if self._potential is not None else 0.0
        )

        obs = self._build_obs()
        info = {
            "map_seed": int(spec.seed),
            "difficulty": spec.difficulty,
            "start": (float(spec.start[0]), float(spec.start[1])),
            "goal": (float(goal[0]), float(goal[1])),
            "distance": self._tracker.start_distance,
        }
        return obs, info

    # ------------------------------------------------------------------ 执行
    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        assert self._spec is not None and self._tracker is not None, "先 reset"
        a = clip_action(action)
        prev_distance = math.hypot(
            self._state[0] - self._spec.goal[0], self._state[1] - self._spec.goal[1]
        )
        prev_state = self._state
        new_state = execute(prev_state, a, dt=CONTROL_DT)

        collided = collides(self.grid, new_state[0], new_state[1])
        self._state = new_state
        hit_pedestrian = False

        # 行人先动，再看有没有撞上：撞行人与撞墙是同一类事故，一次都不许有。
        if self.peds:
            self.peds = step_all(
                self.peds, self.grid, new_state[:2], dt=CONTROL_DT, rng=self._ped_rng
            )
            if hits_pedestrian(self.peds, new_state[:2], robot_radius=ROBOT_RADIUS):
                collided = True
                hit_pedestrian = True
        new_distance = math.hypot(
            new_state[0] - self._spec.goal[0], new_state[1] - self._spec.goal[1]
        )
        reached = new_distance <= GOAL_RADIUS

        self._ranges = self._scan()
        min_range = self._min_range(self._ranges)
        self._tracker.observe(new_state, min_range, CONTROL_DT)

        # 先分类再算奖励：超时/卡死要把终局惩罚算进这一拍的 terms 里。
        outcome, terminated = self._tracker.classify(collided=collided, reached=reached)
        truncated = outcome in ("timeout", "stuck")
        if truncated:
            terminated = False

        terms = reward_terms(
            prev_distance,
            new_distance,
            self._prev_action,
            a,
            min_range,
            reached_goal=reached,
            collided=collided,
            truncated_fail=truncated,
            phi_prev=self._phi if self._potential is not None else None,
            phi_new=(
                float(self._potential.value(new_state[:2]))
                if self._potential is not None
                else None
            ),
        )
        if self._potential is not None:
            self._phi = float(self._potential.value(new_state[:2]))
        self._last_terms = terms
        self._prev_action = a

        self._n_sem_ticks += 1
        if self._n_sem_ticks % SEM_EVERY == 0:
            self._sem = render_semantic(
                self.grid,
                self._state,
                pedestrians=ped_positions(self.peds),
                goal=self._spec.goal,
                goal_zone=True,
            )
        obs = self._build_obs()

        info = {
            "outcome": outcome,
            "success": outcome == "reached",
            "failure": outcome if outcome in FAILURE_MODES else None,
            "t": self._tracker.t,
            "distance": new_distance,
            "travelled": self._tracker.travelled,
            "min_clearance": self._tracker.min_clearance,
            "min_range": min_range,
            "v": float(self._state[3]),
            "w": float(self._state[4]),
            "map_seed": int(self._spec.seed),
            "difficulty": self._spec.difficulty,
            "reward_terms": terms,
            "sem_ratio": sem_ratio(self._sem),
            "clearance": wedge_clearance(self._ranges),
            "bins": to_bins(self._ranges),
            "n_peds": len(self.peds),
            "min_ped_dist": nearest_pedestrian_distance(self.peds, new_state[:2]),
            "hit_pedestrian": hit_pedestrian,
        }
        if outcome != "running":
            info["result"] = self.result()
        return obs, float(terms.total), bool(terminated), bool(truncated), info

    # ------------------------------------------------------------------ 收尾
    def result(self) -> EpisodeResult:
        assert self._tracker is not None and self._spec is not None
        info = self._tracker.summary()
        outcome = self._last_outcome()
        return EpisodeResult(
            outcome=outcome,
            success=outcome == "reached",
            t=float(info["t"]),
            steps=int(info["steps"]),
            travelled=float(info["travelled"]),
            min_clearance=float(info["min_clearance"]),
            distance=float(
                math.hypot(
                    self._tracker.prev_xy[0] - self._spec.goal[0],
                    self._tracker.prev_xy[1] - self._spec.goal[1],
                )
            ),
            map_seed=int(self._spec.seed),
            difficulty=self._spec.difficulty,
        )

    def _last_outcome(self) -> str:
        if self._tracker is None:
            return "error"
        if self._tracker.reached():
            return "reached"
        if self._tracker.collided():
            return "collision"
        if self._tracker.out_of_bounds():
            return "out_of_bounds"
        if self._tracker.timeout():
            return "timeout"
        if self._tracker.stuck():
            return "stuck"
        return "running"

    # ------------------------------------------------------------------ 杂项
    def close(self) -> None:  # pragma: no cover - 没有窗口可关
        return None

    def render(self) -> None:  # pragma: no cover
        raise NotImplementedError("本环境不画实时窗口；要图请用阶段 10 的评测脚本")

    def describe(self) -> str:
        if self._spec is None:
            return "EMREnv（还没 reset）"
        return (
            f"EMREnv[{self._spec.difficulty} seed={self._spec.seed}] "
            f"t={self.tracker.t:.1f}s 目标 ({self.goal[0]:.1f},{self.goal[1]:.1f})"
        )


#: 给脚本策略用的便捷函数：把 (v, ω) 换成动作再走一步。
def act_twist(v: float, w: float) -> np.ndarray:
    """(v, ω) → 归一化动作（脚本策略与 RL 策略的接口统一在这）。"""
    from stage0_env.config import V_MAX, W_MAX

    v = float(np.clip(v, 0.0, V_MAX))
    w = float(np.clip(w, -W_MAX, W_MAX))
    return np.array([2.0 * v / V_MAX - 1.0, w / W_MAX], dtype=np.float32)


def act_action(a: np.ndarray) -> tuple[float, float]:
    return twist_of(a)


__all__ = ["EMREnv", "EpisodeResult", "act_action", "act_twist"]
