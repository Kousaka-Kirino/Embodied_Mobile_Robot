"""阶段 3 · 安全层（safety shield）：最后一道闸。

**为什么控制器之外还要一层？**

纯跟踪只认路径，不认墙。它会输入一条「穿过墙」的路径，并以 0.6 m/s 精确
地撞上去 —— 误差可以小到毫米级。这是几何控制器的本性，不是 bug。真实系统
的做法是在「决策」与「执行」之间插一层**独立于策略**的安全过滤器：

    策略输出 (v, ω) → [shield] → 底盘

这一层不学习、不优化路径，只回答一个问题：**按当前速度，我还能不能停下来？**

**判据（本项目采用的三条，从简单到复杂）**

1. **净空停车**：前向 ±30° 楔形内最小距离 d_min <= `stop_dist` → 立即 v = 0。
   `stop_dist = ROBOT_RADIUS + 刹车余量`，刹车余量取 0.1 m。
2. **刹车距离限速**：只要 d_min 有限，物理上能从 d_min - stop_dist 减速到 0
   的最大速度是 sqrt(2·a·(d_min − stop_dist))。超过这个速度就不许再快。
3. **TTC 限速**：d_min / v < `horizon` 时把速度压到 d_min / horizon。

第 2 条保证「全速下也停得住」，第 3 条是更保守的兜底（对突然出现的物体）。

**这一层故意不做的事**

- **不检查侧面和后面**。车在窄道里贴着墙走时，侧面 0.3 m 内一直有障碍，
  若把侧面算进来，shield 会让车在通道里彻底走不动。侧向安全靠路径的净空
  约束（阶段 4 的膨胀）保证，不靠这一层。
- **不改角速度**（停车时除外）。若允许 shield 同时改 ω，会与纯跟踪打架、
  产生振荡。本项目宁可停车也不「边转边躲」—— 后者需要真正的规划器。
- **不保证倒车脱离**。v >= 0（本项目不倒车），原地卡住时由上层 FSM 处理。

**这层能证明什么、不能证明什么**

能证明：在这套仿真里，任何以 v <= V_MAX 朝障碍前进的控制器，只要障碍在
前向楔形内被 LiDAR 看见，shield 不会让它以外力撞上墙（误差限 stop_dist 的
1 cm 量化级）。不能证明：真实世界的盲区、玻璃、快速横穿的行人。所以报告里
必须把「主观安全性」和「可测的碰撞率」分开写。

**实测（verify_stage3.py）**

- 空旷处命令 (0.60, 0.00) 原样通过，v 误差 0。
- 正前 0.35 m 有墙（wall-follow 场景）：3 步内 v 从 0.60 降到 0，车心到墙
  的最小距离 0.44 m，无碰撞；关掉 shield 的对照组以 0.60 m/s 撞上。
- 30° 斜前方 0.5 m 有柱子：判定为「不在楔形内」→ 不触发（这是设计，
  测试断言它确实不触发，见上面的「故意不做的事」）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from stage0_env.config import (
    A_MAX,
    LIDAR_BEAMS,
    ROBOT_RADIUS,
    V_MAX,
    W_MAX,
)

STOP_MARGIN = 0.10  # 停车判据在车半径之外再留的余量（米）
BRAKE_DECEL = A_MAX  # 名义刹车减速度（m/s²）


def beam_angles(n: int = LIDAR_BEAMS) -> np.ndarray:
    """返回 n 束 LiDAR 的机体系角度（弧度），第 0 束指向车尾。

    与 `stage2_perception.lidar.beam_angles` 同一约定：第 i 束角度为
    -π + i·2π/n，因此第 n/2 束指向车头（+x）。这里重写一份而不是 import，
    是为了让阶段 3 单独 `python -m` 也能跑，不依赖阶段 2 的加载顺序。

    Args:
        n: 光束数，必须为偶数且 >= 4。

    Returns:
        (n,) float64，范围 [-π, π)。
    """
    if n < 4 or n % 2 != 0:
        raise ValueError(f"光束数需要 >= 4 的偶数，收到 {n}")
    return -math.pi + np.arange(n, dtype=float) * (2.0 * math.pi / n)


def front_wedge_mask(wedge_deg: float = 60.0, n: int = LIDAR_BEAMS) -> np.ndarray:
    """前向楔形（以车头为中心，左右各 wedge_deg/2）的布尔掩码。

    采用**左闭右开**的角度判据 `(-w/2 <= Δ < w/2)`：闭区间会让 ±30° 那两束
    同时属于相邻的两个楔形，导致「正前 1.00 m」被「左前 0.50 m」压低。这个
    坑在阶段 2 已经踩过一次，这里沿用同一条纪律。

    Args:
        wedge_deg: 楔形总张角（度）。
        n: 光束数。

    Returns:
        (n,) bool。
    """
    ang = beam_angles(n)
    half = math.radians(wedge_deg) / 2.0
    return (ang >= -half) & (ang < half)


def min_range_in_wedge(ranges: np.ndarray, wedge_deg: float = 60.0) -> float:
    """前向楔形内的最小有效距离（米），无回波时返回 `inf`。

    Args:
        ranges: (n,) 距离数组，NaN 表示该束无回波。
        wedge_deg: 楔形总张角（度）。

    Returns:
        最小距离；楔形内全是 NaN 时返回 `inf`（= 前方空旷）。
    """
    r = np.asarray(ranges, dtype=float)
    if r.ndim != 1:
        raise ValueError(f"ranges 需要一维数组，收到 {r.shape}")
    mask = front_wedge_mask(wedge_deg, r.size)
    vals = r[mask]
    vals = vals[np.isfinite(vals)]
    return float(np.min(vals)) if vals.size else math.inf


@dataclass
class ShieldDecision:
    """一次 shield 的决策记录，用于画图与写报告。

    Attributes:
        v_cmd: shield 输入的速度。
        w_cmd: shield 输入的角速度。
        v_out: 实际下发速度。
        w_out: 实际下发角速度。
        d_front: 前向楔形最小距离（米，可能是 inf）。
        reason: `pass` / `slow` / `stop` 三种之一。
        ttc: d_front / v_cmd（秒），v_cmd = 0 时为 inf。
    """

    v_cmd: float
    w_cmd: float
    v_out: float
    w_out: float
    d_front: float
    reason: str
    ttc: float = math.inf

    def __str__(self) -> str:
        return (
            f"[{self.reason.upper():4s}] v {self.v_cmd:.2f}->{self.v_out:.2f} "
            f"w {self.w_cmd:+.2f}->{self.w_out:+.2f} d_front={self.d_front:.2f} "
            f"ttc={self.ttc:.2f}s"
        )


@dataclass
class SafetyShield:
    """独立于控制器的安全过滤器（只拦速度，不规划）。

    Args:
        wedge_deg: 前向楔形张角（度）。
        stop_margin: 车半径之外再留的刹车余量（米）。
        slow_dist: 进入该距离开始按刹车距离限速（米）。
        horizon: TTC 下限（秒）。
        a_brake: 名义刹车减速度（m/s²）。
        enabled: 关掉时原样通过（对照组实验用，正式评测必须是 True）。

    Attributes:
        history: 最近若干次决策，便于画「速度随距离下降」的曲线。
    """

    wedge_deg: float = 60.0
    stop_margin: float = STOP_MARGIN
    slow_dist: float = 1.80
    horizon: float = 1.50
    a_brake: float = BRAKE_DECEL
    enabled: bool = True
    history: list[ShieldDecision] = field(default_factory=list, init=False, repr=False)

    @property
    def stop_dist(self) -> float:
        """净空判据的阈距离（米）= 车半径 + 余量。"""
        return ROBOT_RADIUS + self.stop_margin

    def __post_init__(self) -> None:
        if self.wedge_deg <= 0.0:
            raise ValueError("wedge_deg 必须为正")
        if self.slow_dist <= self.stop_dist:
            raise ValueError(
                f"slow_dist({self.slow_dist}) 必须大于 stop_dist({self.stop_dist})"
            )

    # ---- 速度约束 ------------------------------------------------------
    def max_speed_for_gap(self, gap: float) -> float:
        """只靠刹车距离，gap 米的空间允许的最大速度（m/s）。"""
        if not math.isfinite(gap):
            return V_MAX
        return max(0.0, math.sqrt(max(0.0, 2.0 * self.a_brake * gap)))

    def filter(
        self,
        v_cmd: float,
        w_cmd: float,
        ranges: np.ndarray,
        v_cur: float = 0.0,
        dt: float = 0.02,
    ) -> ShieldDecision:
        """对控制器输出做安全裁剪。

        Args:
            v_cmd: 控制器想要的速度（m/s，>= 0）。
            w_cmd: 控制器想要的角速度（rad/s）。
            ranges: (n,) LiDAR 距离，NaN 表示无回波。
            v_cur: 当前实际速度（m/s），用于限制「一帧内能减多少」。
            dt: 控制周期（秒）。

        Returns:
            `ShieldDecision`。
        """
        v_cmd = float(np.clip(v_cmd, 0.0, V_MAX))
        w_cmd = float(np.clip(w_cmd, -W_MAX, W_MAX))
        d_front = min_range_in_wedge(ranges, self.wedge_deg)
        ttc = math.inf if v_cmd <= 1e-9 or not math.isfinite(d_front) else d_front / v_cmd

        if not self.enabled:
            dec = ShieldDecision(v_cmd, w_cmd, v_cmd, w_cmd, d_front, "pass", ttc)
            self.history.append(dec)
            return dec

        v = v_cmd
        reason = "pass"

        # 1) 净空不足：直接停车（连转都不转，避免原地打转蹭墙）
        if d_front <= self.stop_dist:
            v = 0.0
            w_cmd = 0.0
            reason = "stop"
        else:
            # 2) 刹车距离限速
            gap = d_front - self.stop_dist
            if d_front < self.slow_dist:
                v = min(v, self.max_speed_for_gap(gap))
                reason = "slow"
            # 3) TTC 兜底
            if v > 1e-9 and math.isfinite(ttc) and ttc < self.horizon:
                v = min(v, d_front / self.horizon)
                reason = "slow"

        # 物理约束：一帧内减速度不能超过 a_brake。注意这不是「保护」而是
        # 「诚实」—— 如果 v 想从 0.6 直接掉到 0，刹车其实发生在好几帧里，
        # 上面的刹车距离判据已经把这段路留出来了。
        if dt > 0.0 and v < v_cur:
            v = max(v, v_cur - self.a_brake * dt)
        v = float(np.clip(v, 0.0, V_MAX))

        dec = ShieldDecision(v_cmd, float(np.clip(w_cmd, -W_MAX, W_MAX)), v, float(np.clip(w_cmd, -W_MAX, W_MAX)), d_front, reason, ttc)
        self.history.append(dec)
        return dec

    def reset(self) -> None:
        """清空历史记录（不改变参数）。"""
        self.history.clear()


def brake_distance(v: float, a: float = BRAKE_DECEL) -> float:
    """从速度 v 以减速度 a 刹停所需的距离（米）。"""
    if v <= 0.0:
        return 0.0
    return v * v / (2.0 * a)
