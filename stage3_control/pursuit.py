"""阶段 3 · 纯跟踪（pure pursuit）路径跟随器。

**一句话原理**：在路径上取一个离车固定「前视距离」L 的点，把车开向它。
曲率由三点决定（车、前视点、以及车头方向），公式

    kappa = 2 * sin(alpha) / L

其中 alpha 是「车头方向」与「指向车头前方 L 处那点」的夹角（带符号，
左转为正）。得到曲率之后，角速度 omega = v * kappa。

**为什么不用「直接朝路径最近点开」？**
最近点控制器在直线上会抖：车稍微偏左，最近点就在正左方，控制器要求
转向 90°，车转过头又反向打，形成振荡（典型的 bang-bang 极限环）。前视点
把「切向」信息引进来 —— 车看到的不是「我要往哪偏」，而是「我要朝哪儿开」，
于是它自然沿切线收敛，不会振荡。

**为什么前视距离是唯一重要的参数？**
- L 太小：贴着路径走，但一点噪声就把前视点甩到车身侧后，输出饱和、画「蛇形」。
- L 太大：平滑，但会把弯道「抄近路」（cut corner），弯道内侧偏差大。
- 经验起点：L ≈ 0.5–1.0 m，等于 2–4 个车长（`ROBOT_LENGTH = 0.40 m`）。
本阶段验收固定 L = 0.60 m，弯道半径 1.0 m。

**速度规划**：曲率越大越要慢，横向加速度上限 `A_LAT_MAX = 1.0 m/s²`：

    v_curv = sqrt(a_lat / |kappa|)

再加上终点附近的减速：进入 `GOAL_SLOW_RADIUS` 后线性收到 0，到达
`GOAL_RADIUS` 判定停车。

**已知局限**（务必在报告里写清）

1. 纯跟踪只保证「几何收敛」，不理解障碍物。车会沿着一条穿过墙的路径
   精确地开进墙里 —— 安全由 `shield.py` 负责。
2. 前视点用欧氏距离而非沿路径的弧长，在急发卡弯（曲率半径 < L/2）上
   前视点可能落到别的分支上。本项目的四档地图转弯半径都 ≥ 0.8 m，
   不触发该条件；S4 的路径平滑会把曲率压到 1.0 1/m 以下。
3. 它是**运动学**控制器：不补偿轮子打滑与电机滞后。`use_motor=True`
   时接上 `limit_twist` 的一阶惯性，可以看到滞后如何把直线跟踪误差从
   1e-15 m 抬到 1e-3 m 量级 —— 这是为什么还需要 PID 速度环。

**实测（verify_stage3.py）**：直线起始横偏 0.30 m，L = 0.60 m，v = 0.35 m/s
→ 尾段（最后 4 s）横偏 RMSE 0.005 m、最大 0.011 m，起步 2 s 内收敛到
|e| < 0.05 m；整段 RMSE 0.114 m 完全由起步的 0.30 m 初始偏差贡献 —— 报
数字时要用哪个窗口，必须在报告里写清楚。半径 1.0 m 的圆弧（正好相切起步）
RMSE 7e-5 m；振幅 0.6 m 的 S 弯 RMSE 0.047 m、最大 0.108 m。曲率估计在
圆弧上平均值 1.0000 /m、偏差 1e-4（L = 0.4–1.0 m 都一样）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from stage0_env.config import (
    A_MAX,
    GOAL_RADIUS,
    MOTOR_TAU,
    W_MAX,
)
from stage0_env.kinematics import exact_step, limit_twist, wrap_angle

A_LAT_MAX = 1.0  # 横向加速度上限（m/s²），决定弯道限速
GOAL_SLOW_RADIUS = 1.20  # 进入该半径开始线性减速（米）= 4.8 个车长
CURV_EPS = 1e-9


# ----------------------------------------------------------------------
# 路径的弧长与投影
# ----------------------------------------------------------------------
def path_arclength(path: np.ndarray) -> np.ndarray:
    """返回路径每个顶点的累计弧长，长度与顶点数相同，第一个元素为 0。

    Args:
        path: (N, 2) 折线顶点。

    Returns:
        (N,) float64，`s[i]` 是从起点走到第 i 个顶点的路程。
    """
    p = np.asarray(path, dtype=float)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 2:
        raise ValueError(f"path 需要 (N>=2, 2) 的数组，收到 {p.shape}")
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(seg)])


def project_on_path(state: np.ndarray, path: np.ndarray) -> tuple[float, float, int]:
    """把车的位置投影到折线上，返回最近点的弧长坐标、横向偏差与线段下标。

    Args:
        state: (>=2,) 状态向量，用前两个分量 (x, y)。
        path: (N, 2) 折线顶点。

    Returns:
        (s, d, i)：
            `s` 最近点在路径上的弧长坐标（米）；
            `d` 无符号横向偏差（米，永远 >= 0）；
            `i` 最近点落在第 i 段（顶点 i 与 i+1 之间）。
    """
    p = np.asarray(path, dtype=float)
    q = np.asarray(state[:2], dtype=float)
    a = p[:-1]
    ab = p[1:] - a
    ab2 = np.einsum("ij,ij->i", ab, ab)
    t = np.einsum("ij,ij->i", q - a, ab) / np.maximum(ab2, 1e-12)
    t = np.clip(t, 0.0, 1.0)
    foot = a + t[:, None] * ab
    d = np.linalg.norm(foot - q, axis=1)
    i = int(np.argmin(d))
    s = float(path_arclength(p)[i] + t[i] * math.sqrt(ab2[i]))
    return s, float(d[i]), i


def point_at_arclength(path: np.ndarray, s: float) -> np.ndarray:
    """取折线上弧长坐标 s 处的点；s 超出范围时夹到两个端点。

    Args:
        path: (N, 2) 折线顶点。
        s: 弧长坐标（米）。

    Returns:
        (2,) float64。
    """
    p = np.asarray(path, dtype=float)
    cum = path_arclength(p)
    if s <= 0.0:
        return p[0].copy()
    if s >= cum[-1]:
        return p[-1].copy()
    i = int(np.searchsorted(cum, s, side="right") - 1)
    i = min(max(i, 0), len(p) - 2)
    seg = cum[i + 1] - cum[i]
    frac = 0.0 if seg < CURV_EPS else (s - cum[i]) / seg
    return p[i] + frac * (p[i + 1] - p[i])


# ----------------------------------------------------------------------
# 纯跟踪控制器
# ----------------------------------------------------------------------
@dataclass
class PurePursuit:
    """纯跟踪路径跟随器。

    Args:
        lookahead: 前视距离 L（米）。
        v_max: 巡航速度上限（m/s），不应超过 `V_MAX`。
        v_min: 弯道限速的下限（m/s），避免在直角处停死。
        a_lat_max: 横向加速度上限（m/s²），用于弯道限速。
        goal_slow_radius: 进入该半径开始线性减速（米）。
        goal_stop_radius: 到达该半径输出零速（米），应 >= `GOAL_RADIUS`。
        use_motor: True 时用 `limit_twist` 的一阶惯性执行，False 时理想运动学。

    Attributes:
        last: 最近一次的调试信息（dict），含 `alpha`、`kappa`、`s`、
            `d_cross`、`v_cmd`、`w_cmd`。
    """

    lookahead: float = 0.60
    v_max: float = 0.35
    v_min: float = 0.05
    a_lat_max: float = A_LAT_MAX
    goal_slow_radius: float = GOAL_SLOW_RADIUS
    goal_stop_radius: float = GOAL_RADIUS
    use_motor: bool = True
    last: dict = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.lookahead <= 0.0:
            raise ValueError(f"lookahead 必须为正，收到 {self.lookahead!r}")
        if not (0.0 < self.v_max <= 0.60 + 1e-9):
            raise ValueError(f"v_max 应在 (0, V_MAX=0.60] 内，收到 {self.v_max!r}")
        if self.v_min > self.v_max:
            raise ValueError(f"v_min({self.v_min}) 不能大于 v_max({self.v_max})")
        if self.goal_stop_radius < GOAL_RADIUS - 1e-9:
            raise ValueError("goal_stop_radius 不能小于 GOAL_RADIUS，否则永远判不到")

    # ---- 几何 ----------------------------------------------------------
    def target_point(self, state: np.ndarray, path: np.ndarray) -> np.ndarray:
        """取前视点：车在路径上的投影再往前 `lookahead` 米。"""
        s, _, _ = project_on_path(state, path)
        return point_at_arclength(path, s + self.lookahead)

    def curvature(self, state: np.ndarray, path: np.ndarray) -> float:
        """当前的前视曲率 kappa = 2 sin(alpha) / L（左转为正，单位 1/m）。"""
        tgt = self.target_point(state, path)
        dx = float(tgt[0] - state[0])
        dy = float(tgt[1] - state[1])
        dist = math.hypot(dx, dy)
        if dist < 1e-6:
            return 0.0
        alpha = wrap_angle(math.atan2(dy, dx) - float(state[2]))
        return 2.0 * math.sin(alpha) / dist

    def speed_for_curvature(self, kappa: float) -> float:
        """按横向加速度上限给出弯道速度，并夹到 [v_min, v_max]。"""
        k = abs(kappa)
        if k < 1e-6:
            return self.v_max
        v_curv = math.sqrt(self.a_lat_max / k)
        return float(np.clip(v_curv, self.v_min, self.v_max))

    # ---- 主循环 --------------------------------------------------------
    def step(self, state: np.ndarray, path: np.ndarray) -> tuple[float, float]:
        """给一步控制量 (v, omega)。

        Args:
            state: (>=3,) (x, y, theta, ...)。
            path: (N, 2) 折线。

        Returns:
            (v, omega)，单位 m/s 与 rad/s，v >= 0，omega 已被 `W_MAX` 夹住。
        """
        s, d_cross, _ = project_on_path(state, path)
        tgt = point_at_arclength(path, s + self.lookahead)
        dx = float(tgt[0] - state[0])
        dy = float(tgt[1] - state[1])
        dist = math.hypot(dx, dy)
        alpha = wrap_angle(math.atan2(dy, dx) - float(state[2]))
        kappa = 0.0 if dist < 1e-6 else 2.0 * math.sin(alpha) / dist

        v = self.speed_for_curvature(kappa)

        # 终点减速：越近越慢，进 stop_radius 直接停。
        d_goal = float(np.linalg.norm(np.asarray(path[-1], dtype=float) - state[:2]))
        if d_goal <= self.goal_stop_radius:
            v = 0.0
        elif d_goal < self.goal_slow_radius:
            v *= float(np.clip(d_goal / self.goal_slow_radius, 0.0, 1.0))
            v = max(v, 0.0)

        omega = v * kappa
        omega = float(np.clip(omega, -W_MAX, W_MAX))

        self.last = {
            "s": s,
            "d_cross": d_cross,
            "alpha": alpha,
            "kappa": kappa,
            "d_goal": d_goal,
            "v_cmd": v,
            "w_cmd": omega,
        }
        return v, omega

    def follow(self, state: np.ndarray, path: np.ndarray, n_steps: int, dt: float) -> dict[str, np.ndarray]:
        """整段跟随，返回轨迹与逐步误差，供画图与验收使用。

        Args:
            state: 初始状态 (x, y, theta, v, omega)；长度 3 会自动补零。
            path: (N, 2) 折线。
            n_steps: 步数。
            dt: 步长（秒）。

        Returns:
            dict，键：`t`、`x`、`y`、`theta`、`v`、`w`、`v_cmd`、`w_cmd`、
            `d_cross`（每步到路径的距离）、`s`（弧长坐标）、`d_goal`。
        """
        st = np.asarray(state, dtype=float).copy()
        if st.size == 3:
            st = np.concatenate([st, [0.0, 0.0]])
        out = {k: np.zeros(n_steps + 1) for k in ("t", "x", "y", "theta", "v", "w", "v_cmd", "w_cmd", "d_cross", "s", "d_goal")}
        out["x"][0], out["y"][0], out["theta"][0] = st[0], st[1], st[2]
        out["v"][0], out["w"][0] = st[3], st[4]
        out["d_cross"][0], out["s"][0] = project_on_path(st, path)[1], project_on_path(st, path)[0]
        out["d_goal"][0] = float(np.linalg.norm(np.asarray(path[-1], float) - st[:2]))

        for k in range(n_steps):
            v_cmd, w_cmd = self.step(st, path)
            if self.use_motor:
                v, w = limit_twist(st[3], st[4], v_cmd, w_cmd, dt, tau=MOTOR_TAU, a_max=A_MAX)
            else:
                v, w = v_cmd, w_cmd
            st = exact_step(st, v, w, dt)
            st[3], st[4] = v, w
            out["t"][k + 1] = (k + 1) * dt
            out["x"][k + 1], out["y"][k + 1], out["theta"][k + 1] = st[0], st[1], st[2]
            out["v"][k + 1], out["w"][k + 1] = v, w
            out["v_cmd"][k + 1], out["w_cmd"][k + 1] = v_cmd, w_cmd
            s, d, _ = project_on_path(st, path)
            out["s"][k + 1], out["d_cross"][k + 1] = s, d
            out["d_goal"][k + 1] = float(np.linalg.norm(np.asarray(path[-1], float) - st[:2]))
        return out


# ----------------------------------------------------------------------
# 参考路径（阶段 4 之前，先用手造的几条曲线验收）
# ----------------------------------------------------------------------
def make_line(length: float = 6.0, n: int = 120) -> np.ndarray:
    """沿 +x 方向、从原点到 (length, 0) 的直线。"""
    x = np.linspace(0.0, length, n)
    return np.stack([x, np.zeros_like(x)], axis=1)


def make_arc(radius: float = 1.0, sweep_deg: float = 90.0, n: int = 160) -> np.ndarray:
    """圆心在 (0, radius)、从原点出发、逆时针扫 `sweep_deg` 的圆弧。

    起点切向是 +x（车从原点朝 +x 出发，正好与圆弧相切）。
    """
    th = np.radians(np.linspace(0.0, sweep_deg, n))
    return np.stack([radius * np.sin(th), radius * (1.0 - np.cos(th))], axis=1)


def make_s_curve(length: float = 6.0, amp: float = 0.6, n: int = 200) -> np.ndarray:
    """一个完整周期的正弦 S 弯：y = amp * sin(2πx/length)。"""
    x = np.linspace(0.0, length, n)
    return np.stack([x, amp * np.sin(2.0 * math.pi * x / length)], axis=1)


def make_rectangle(w: float = 3.0, h: float = 2.0, corner: int = 12) -> np.ndarray:
    """带圆角的矩形闭环（每个角用 `corner` 个点做 90° 圆弧，半径 0.4 m）。"""
    r = 0.4
    pts: list[list[float]] = []
    # 四个角心与起始角，逆时针
    corners = [((w - r, r), -90.0), ((w - r, h - r), 0.0), ((r, h - r), 90.0), ((r, r), 180.0)]
    for (cx, cy), a0 in corners:
        for k in range(corner):
            a = math.radians(a0 + 90.0 * k / (corner - 1))
            pts.append([cx + r * math.cos(a), cy + r * math.sin(a)])
        # 角与角之间补直边中点，避免折线太稀
        pts.append(pts[-1][:])
    arr = np.asarray(pts, dtype=float)
    # 去掉相邻重复点
    keep = np.concatenate([[True], np.linalg.norm(np.diff(arr, axis=0), axis=1) > 1e-6])
    return arr[keep]


def cross_track_rmse(traj: np.ndarray, path: np.ndarray, *, skip: int = 0) -> float:
    """整段轨迹到路径的平均横向偏差（米）。

    Args:
        traj: (N, >=2) 轨迹点。
        path: (M, 2) 路径。
        skip: 跳过前若干个点（通常用来跳过起步的瞬态）。

    Returns:
        RMSE（米）。单位是米，不是像素。
    """
    t = np.asarray(traj, dtype=float)[skip:, :2]
    p = np.asarray(path, dtype=float)
    a = p[:-1]
    ab = p[1:] - a
    ab2 = np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-12)
    rel = t[:, None, :] - a[None, :, :]  # (N, M-1, 2)
    t_par = np.einsum("njk,jk->nj", rel, ab) / ab2[None, :]
    t_par = np.clip(t_par, 0.0, 1.0)
    diff = rel - t_par[:, :, None] * ab[None, :, :]
    d = np.linalg.norm(diff, axis=2).min(axis=1)
    return float(np.sqrt(np.mean(d**2)))
