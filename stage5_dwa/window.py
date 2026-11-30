"""
阶段 5 · 动态窗口：把「所有可能的 (v, ω)」裁成这一拍真正做得到的那些。

为什么需要它
------------
DWA（Dynamic Window Approach, Fox 1997）的全部想法可以浓缩成一句话：

    不去问「哪个速度最好」，先问「这一拍我**来得及**变成哪些速度」。

车不是瞬移的：当前 0.30 m/s、加速度上限 1.5 m/s²、控制周期 0.1 s，
那么下一拍能用到的线速度只有 0.30 ± 0.15 = [0.15, 0.45]。
把这条约束同时套在 v 和 ω 上，得到一个以当前速度为心的矩形 —— 这就是「动态窗口」。
窗口内的每一点都**物理可达**，窗口外的每一点都不是「不好」，而是「做不到」。

这个模块只做两件事：算窗口、在窗口里撒采样点。它不看地图、不看目标，
因此可以脱离整个 DWA 单独验收（见 ``verify_stage5.py`` 的前 3 项）。

两个容易踩的点
--------------
- **窗口会因为饱和而偏心**。当前速度已经是 V_MAX 时，窗口是 [V_MAX-a·dt, V_MAX]，
  当前速度贴在右边界上，``linspace`` 的中点不是它。想让「保持当前动作」永远是一个
  候选，就得显式把它塞进采样集（``include`` 参数就是干这个的）。
- **不倒车**。本项目约定 v >= 0（只有前进和原地转）。所以下界要夹到 0，
  否则窗口会开出一个「负速度」区间，采样出一堆开倒车的候选。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from stage0_env.config import (
    A_MAX,
    ALPHA_MAX,
    DWA_N_V,
    DWA_N_W,
    V_MAX,
    W_MAX,
)


@dataclass(frozen=True)
class Window:
    """一个速度窗口：``[v_lo, v_hi] × [w_lo, w_hi]``。"""

    v_lo: float
    v_hi: float
    w_lo: float
    w_hi: float

    @property
    def width_v(self) -> float:
        return self.v_hi - self.v_lo

    @property
    def width_w(self) -> float:
        return self.w_hi - self.w_lo

    def empty(self) -> bool:
        """窗口退化成一个点（或更糟）时返回 True。"""
        return self.v_hi <= self.v_lo + 1e-12 and self.w_hi <= self.w_lo + 1e-12

    def describe(self) -> str:
        return (
            f"v∈[{self.v_lo:.3f}, {self.v_hi:.3f}] m/s，"
            f"ω∈[{self.w_lo:.3f}, {self.w_hi:.3f}] rad/s"
        )


def dynamic_window(
    v: float,
    w: float,
    dt: float,
    *,
    v_max: float = V_MAX,
    w_max: float = W_MAX,
    a_max: float = A_MAX,
    alpha_max: float = ALPHA_MAX,
) -> Window:
    """给定当前 (v, ω)，算出这一拍（``dt`` 秒后）能到达的速度范围。

    参数
    ----
    v, w:
        机器人**当前**的线速度与角速度（状态里的 SV / SW）。
    dt:
        控制周期。本项目是 ``CONTROL_DT = 0.1 s``。

    返回
    ----
    Window
        下界被夹到 0（不倒车）与 ``-w_max``，上界被夹到 ``v_max`` 与 ``w_max``。
    """
    if dt <= 0.0:
        raise ValueError(f"dt 必须为正，收到 {dt!r}")
    v_lo = max(0.0, v - a_max * dt)
    v_hi = min(v_max, v + a_max * dt)
    w_lo = max(-w_max, w - alpha_max * dt)
    w_hi = min(w_max, w + alpha_max * dt)
    # 数值上可能出现 v_hi < v_lo（比如当前 v 已经超过 v_max 的脏数据），这时候夹成一点
    if v_hi < v_lo:
        v_lo = v_hi = float(np.clip(v, 0.0, v_max))
    if w_hi < w_lo:
        w_lo = w_hi = float(np.clip(w, -w_max, w_max))
    return Window(v_lo, v_hi, w_lo, w_hi)


def sample_controls(
    win: Window,
    *,
    n_v: int = DWA_N_V,
    n_w: int = DWA_N_W,
    include: tuple[float, float] | None = None,
) -> np.ndarray:
    """在窗口里撒一个 ``n_v × n_w`` 的网格，返回 ``(n_v*n_w, 2)`` 的 (v, ω)。

    ``include`` 用来把当前动作用显式塞进候选集 —— 窗口被饱和挤到边界时，
    网格中点已经不是当前动作了，而「什么都不改」往往是个合理的候选。
    有重复项会被去掉（比如当前动作刚好落在网格点上）。
    """
    if n_v < 1 or n_w < 1:
        raise ValueError(f"采样数必须 >= 1，收到 n_v={n_v}, n_w={n_w}")
    vs = np.linspace(win.v_lo, win.v_hi, n_v)
    ws = np.linspace(win.w_lo, win.w_hi, n_w)
    # indexing="ij" 让第一维是 v、第二维是 ω，展开顺序才可预测
    vv, ww = np.meshgrid(vs, ws, indexing="ij")
    ctrl = np.stack([vv.ravel(), ww.ravel()], axis=1)
    if include is not None:
        extra = np.asarray([include], dtype=float)
        # 窗口外的「当前动作」不该被塞进去（比如 v 已经超过 v_max）
        if win.v_lo - 1e-9 <= include[0] <= win.v_hi + 1e-9 and \
                win.w_lo - 1e-9 <= include[1] <= win.w_hi + 1e-9:
            stack = np.vstack([ctrl, extra])
            # np.unique 会排序，破坏「网格顺序」；这里用 round 去重但保序
            key = np.round(stack, 9)
            _, first = np.unique(key, axis=0, return_index=True)
            ctrl = stack[np.sort(first)]
    return ctrl
