"""
安全层包装：给任意策略加一道「物理上刹得住」的兜底
==================================================

阶段 3 的 ``SafetyShield`` 是纯函数：给它当前速度、前向激光、命令速度，
它返回一个「不会撞」的速度。训练里的 PPO 没有这道保险，评测时也不该有
——但如果要回答「部署到真机上敢不敢用」，就需要一个 ``ppo + shield`` 的
组合，说明「策略负责选方向、安全层负责最后一道闸」。

这里只做一层薄包装，不改策略、不改环境：

- 策略输出 ``(v, ω)``；
- shield 用 ``env`` 里的当前激光读数与前向楔形判断；
- 如果净空不够，shield 会把 ``v`` 压到刹得住的水平，甚至直接给 0；
- ``ω`` 原样保留（除了停车时归零），因为「原地转」本身不危险。

一个必须记住的边界：shield 只看**前向 60° 楔形**，侧面/倒车不管。所以
它能防「正对着墙冲」，防不了「贴着墙蹭」。

**stop_margin 为什么默认 0.02 而不是阶段 3 的 0.10**：阶段 3 的验收是「车心到墙
≥ 0.35 m」，因为那是要演示「刹得住」。评测里的 PPO 本来就在 0.32–0.40 m 之间
蹭着走，用 0.10 的余量会把「正常通行」也判成危险、直接刹停（实测 easy 上
成功率从 33% 掉到 17%）。这里留 2 cm，只在「再走一步就接触」时介入。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from stage0_env.config import CONTROL_DT
from stage3_control.shield import SafetyShield

DEFAULT_STOP_MARGIN = 0.02


class ShieldedPolicy:
    """把 ``inner`` 的动作过一遍 ``SafetyShield``。"""

    def __init__(
        self,
        inner: Any,
        env: Any,
        *,
        wedge_deg: float = 60.0,
        stop_margin: float = DEFAULT_STOP_MARGIN,
        slow_dist: float = 1.80,
    ) -> None:
        self.inner = inner
        self.env = env
        self.shield = SafetyShield(
            wedge_deg=wedge_deg, stop_margin=stop_margin, slow_dist=slow_dist
        )
        self.last = None

    def reset(self) -> None:
        self.shield.reset()
        if hasattr(self.inner, "reset"):
            self.inner.reset()

    def predict(self, obs: np.ndarray, *, deterministic: bool = True):
        from stage6_env.dynamics import twist_of
        from stage6_env.emr_env import act_twist

        action, state = self._inner_predict(obs, deterministic=deterministic)
        v, w = twist_of(np.asarray(action, dtype=np.float64))
        ranges = getattr(self.env, "_ranges", None)
        if ranges is None:
            return action, state
        v_cur = float(self.env.state[3])
        decision = self.shield.filter(v, w, ranges, v_cur=v_cur, dt=CONTROL_DT)
        self.last = decision
        return act_twist(decision.v_out, decision.w_out), state

    def _inner_predict(self, obs: np.ndarray, *, deterministic: bool):
        if hasattr(self.inner, "predict"):
            return self.inner.predict(obs, deterministic=deterministic)
        return self.inner(obs), None


__all__ = ["DEFAULT_STOP_MARGIN", "ShieldedPolicy"]
