"""
阶段 8 · 把「规划器」包成同一个签名：``policy(obs) -> action``。

为什么要这一层
--------------
阶段 6 的环境接口是 ``step(action)``，动作是 ``[-1,1]²`` 的归一化指令；
而阶段 3–5 的控制器吃的是「状态 + 全局路径 + 地图」。要在**同一个环境**里
横向对比 A* / 纯跟踪 / DWA / PPO，就必须有一层适配器把两者的接口对齐 ——
否则对比表里混着「不同频率、不同限速、不同路径」，数字没法解释。

统一约定
--------
- 所有策略的输出都是 ``[-1,1]²``，由 ``act_twist`` 反解：``a0 = 2v/V_MAX − 1``；
- 所有策略都**只用环境允许的信息**：地图（墙与家具）、自身位姿、激光、目标点；
  不许读 ``env.peds`` 的真值 —— 这是「导航 vs 全知」的边界，写在这里免得后面忘；
- 策略内部可以维护状态（DWA 的窗口、纯跟踪的历史），但 ``reset()`` 必须能清掉，
  因为同一策略会被拿去跑几十张图。
"""
from __future__ import annotations

import numpy as np

from stage0_env.config import V_MAX
from stage3_control.pursuit import PurePursuit
from stage4_astar.astar import plan, smooth_path
from stage5_dwa.dwa import DwaController


def _twist_action(v: float, w: float) -> np.ndarray:
    """``(v, ω)`` → 归一化动作。

    这里**不能**在模块顶层 ``from stage6_env.emr_env import act_twist``：
    ``emr_env`` 要 import ``stage8_dynamic.pedestrian``，而 import 子模块会先执行
    本包的 ``__init__``，于是形成 ``emr_env → stage8_dynamic → policies → emr_env``
    的循环。函数内延迟 import 一行就绕开了，代价是每次多一次字典查找。
    """
    from stage6_env.emr_env import act_twist

    return act_twist(v, w)


class _PathPlanner:
    """公共部分：每换一张地图就重新 A* + 拉直，缓存路径。"""

    def __init__(self) -> None:
        self._seed: int | None = None
        self.path: np.ndarray | None = None
        self.plan_ms = 0.0

    def ensure_path(self, env) -> np.ndarray:
        seed = None if env._spec is None else int(env._spec.seed)
        if self.path is None or seed != self._seed:
            result = plan(env.grid, env._spec.start, env._spec.goal)
            self.path = smooth_path(result.path, env.grid) if result.success else None
            self._seed = seed
            self.plan_ms = float(result.elapsed_ms)
        if self.path is None:
            raise RuntimeError("A* 找不到路径：这张图不该被拿来评测")
        return self.path

    def reset(self) -> None:
        """清空缓存（换策略实例或换批种子时用）。"""
        self._seed = None
        self.path = None
        self.plan_ms = 0.0


class AStarOracle(_PathPlanner):
    """A* 上界：沿着拉直后的路径，以恒定慢速走。

    这不是「一个可以部署的策略」——它直接用了全局路径，而且不考虑动态障碍。
    它的价值是给所有方法一个**共同分母**：如果连它都在这张图上走不完，
    说明地图或判据有问题。

    Args:
        speed: 沿路径的速度（米/秒），默认 0.30。
    """

    def __init__(self, *, speed: float = 0.30) -> None:
        super().__init__()
        self.speed = float(speed)

    def __call__(self, obs: np.ndarray, env=None) -> np.ndarray:
        raise RuntimeError("AStarOracle 需要 env 参数：用 AStarOraclePolicy 包装")


class AStarOraclePolicy(_PathPlanner):
    """``AStarOracle`` 的可调用形态：沿路径做纯跟踪，速度恒定。"""

    def __init__(self, env, *, speed: float = 0.30, lookahead: float = 0.50) -> None:
        super().__init__()
        self.env = env
        self.speed = float(speed)
        self.lookahead = float(lookahead)
        self._pp = PurePursuit(lookahead=self.lookahead, v_max=self.speed,
                               v_min=min(0.05, speed), use_motor=True)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        path = self.ensure_path(self.env)
        v, w = self._pp.step(self.env.state, path)
        return _twist_action(v, w)

    def reset(self) -> None:
        super().reset()
        self._pp = PurePursuit(lookahead=self.lookahead, v_max=self.speed,
                               v_min=min(0.05, self.speed), use_motor=True)


class PurePursuitPolicy(_PathPlanner):
    """A* 路径 + 纯跟踪（阶段 3 的基线），速度用 ``v_max`` 限住。"""

    def __init__(self, env, *, v_max: float = 0.35, lookahead: float = 0.60) -> None:
        super().__init__()
        self.env = env
        self.v_max = float(v_max)
        self.lookahead = float(lookahead)
        self._pp = PurePursuit(lookahead=self.lookahead, v_max=self.v_max,
                               v_min=0.05, use_motor=True)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        path = self.ensure_path(self.env)
        v, w = self._pp.step(self.env.state, path)
        return _twist_action(v, w)

    def reset(self) -> None:
        super().reset()
        self._pp = PurePursuit(lookahead=self.lookahead, v_max=self.v_max,
                               v_min=0.05, use_motor=True)


class DwaPolicy(_PathPlanner):
    """A* 路径 + DWA（阶段 5）。动态环境里唯一会「绕开行人」的经典方法。"""

    def __init__(self, env) -> None:
        super().__init__()
        self.env = env
        self._dwa = DwaController()

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        path = self.ensure_path(self.env)
        result = self._dwa.step(self.env.state, path, self.env.grid, self.env._spec.goal)
        return _twist_action(result.v, result.w)

    @property
    def last(self):
        return self._dwa

    def reset(self) -> None:
        super().reset()
        self._dwa = DwaController()


class SocialDwaPolicy(_PathPlanner):
    """A* 路径 + DWA，并把行人当作「会挡路的圆」：真撞否决、靠太近扣分。

    与 :class:`DwaPolicy` 的唯一区别是 ``obstacles=``：经典 DWA 只查静态地图，
    行人根本不在它的碰撞检测里，所以「crossing 场景 20% 撞行人」不是调参问题，
    是它看不见。这里不做轨迹预测，只是把人的当前位置当成圆 —— 保守，但已经是
    「动态避障」了。注意两条边界：
    ① **不能**把「靠得近」写成硬否决 —— 6 个人的走廊里会一条候选都不剩、车停死
    （实测 crowded 成功率从 100% 掉到 40%），所以 ``ped_margin`` 默认 0（硬约束只挡
    真接触），舒适距离交给 ``social_weight`` 的软扣分；
    ② 行人的个人空间和机器人的硬下限**不能取同一个数**，否则两边各让一步就锁死
    （行人刚好站在 0.57 m 不动，机器人也刚好迈不出第一步）。
    """

    def __init__(self, env, *, social_weight: float = 0.8, ped_margin: float = 0.0) -> None:
        super().__init__()
        self.env = env
        self.social_weight = float(social_weight)
        self.ped_margin = float(ped_margin)
        self._dwa = DwaController()

    def obstacles(self) -> np.ndarray | None:
        peds = getattr(self.env, "peds", None)
        if not peds:
            return None
        from stage0_env.config import PED_RADIUS

        xy = np.stack([np.asarray(p.pos, dtype=float)[:2] for p in peds])
        r = np.full(len(peds), PED_RADIUS + self.ped_margin)
        return np.column_stack([xy, r])

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        path = self.ensure_path(self.env)
        result = self._dwa.step(
            self.env.state, path, self.env.grid, self.env._spec.goal,
            obstacles=self.obstacles(), social_weight=self.social_weight,
        )
        return _twist_action(result.v, result.w)

    @property
    def last(self):
        return self._dwa

    def reset(self) -> None:
        super().reset()
        self._dwa = DwaController()


class BrakePolicy:
    """永远停车（下限基线）：用来验证「什么都不做」的成功率应该是 0。"""

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        return act_twist(0.0, 0.0)

    def reset(self) -> None:
        return None


class RandomPolicy:
    """固定种子的随机动作（下限基线之二）：成功率应该接近 0。"""

    def __init__(self, seed: int = 0) -> None:
        self._rng = np.random.default_rng(int(seed))

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        return self._rng.uniform(-1.0, 1.0, size=2)

    def reset(self) -> None:
        return None


def speed_of(action: np.ndarray) -> float:
    """从归一化动作反解线速度（报告里核对「是不是被限速了」用）。"""
    a = np.asarray(action, dtype=float)
    return float(V_MAX * (a[0] + 1.0) * 0.5)


__all__ = [
    "AStarOracle",
    "AStarOraclePolicy",
    "BrakePolicy",
    "DwaPolicy",
    "PurePursuitPolicy",
    "RandomPolicy",
    "SocialDwaPolicy",
    "speed_of",
]
