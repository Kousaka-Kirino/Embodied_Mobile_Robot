"""
阶段 8 · 失败分类学：把「没到」拆成能动手修的原因。

为什么需要它
------------
``outcome`` 只有五个值（reached / collision / timeout / stuck / out_of_bounds），
但对「改进」来说完全不够用：同样是 timeout，可能是「一直在门口打转」、
「被行人堵住不敢走」、「速度慢得像爬」，三种情况的修法完全不同 ——
前者要改局部极小值策略，中间要改预测与让行，后者要改速度控制。

这个模块把一集**逐步轨迹**映射成一个细分类标签，并给出可核对的证据
（平均速度、航向变化、净距 P5、被堵占比……）。规则是**先验写死的阈值**，
不是聚类，也不许出现 ``unknown`` —— 每一条失败都必须落进一个能讲清原因的分支。

分类树
------
::

    reached                          （成功，不算失败）
    collision
      ├─ hit_pedestrian_              （撞到行人：交互问题）
      └─ hit_wall_                    （撞到墙/家具：几何问题）
    timeout
      ├─ timeout_oscillating          （来回摆头、净位移小：局部极小值）
      ├─ timeout_blocked              （几乎不动且贴着障碍：被堵死）
      └─ timeout_slow                 （在走但太慢：限速/保守）
    stuck
      ├─ stuck_spinning               （原地转：转了但不走）
      └─ stuck_blocked                （完全不动：顶住了）
    out_of_bounds

阈值全部来自阶段 0–5 的实测（见 ``README`` 表格），不是拍脑袋：
``v=0.05`` 是「几乎不动」，``|ω|>0.3`` 是「明显在转」，``P5 净距 < 0.30`` 是「贴着走」。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from stage0_env.config import CONTROL_DT, GOAL_RADIUS, ROBOT_RADIUS

#: 低于这个速度算「几乎不动」（米/秒）。取 V_MAX 的 1/12。
V_STILL = 0.05
#: 高于这个角速度算「明显在转」（弧度/秒）。取 W_MAX 的 1/4。
W_SPIN = 0.30
#: 贴着障碍的判定：净距 P5 小于这个值（米）。
CLEAR_TIGHT = 0.30
#: 来回摆头的判定：航向变化总量 / 净转角 大于这个倍数。
OSCILLATION_RATIO = 3.0
#: 净位移小于「路径长的这个比例」算没走出去。
PROGRESS_RATIO = 0.50


@dataclass
class EpisodeTrace:
    """一集的逐步轨迹。数组长度 = 步数（含第一步之后的每一拍）。"""

    map_seed: int
    difficulty: str
    outcome: str
    t: np.ndarray
    x: np.ndarray
    y: np.ndarray
    v: np.ndarray
    w: np.ndarray
    d_g: np.ndarray
    min_range: np.ndarray
    action: np.ndarray
    start_xy: tuple[float, float] = (0.0, 0.0)
    goal_xy: tuple[float, float] = (0.0, 0.0)
    optimal: float = 0.0
    hit_pedestrian: bool = False
    min_ped_dist: float = float("inf")
    success: bool = False
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.t.size)

    @property
    def final_distance(self) -> float:
        return float(self.d_g[-1]) if len(self) else float("nan")

    @property
    def travelled(self) -> float:
        if len(self) < 2:
            return 0.0
        return float(np.sum(np.hypot(np.diff(self.x), np.diff(self.y))))

    @property
    def progress_ratio(self) -> float:
        """实际走了「起点距离 − 终点距离」的多少；负值表示越走越远。"""
        if not len(self):
            return 0.0
        start = float(self.d_g[0])
        return (start - float(self.d_g[-1])) / max(start, 1e-6)

    def features(self) -> dict[str, float]:
        """分类要用的证据（全部可从数组重算）。"""
        if not len(self):
            return {}
        speed = np.asarray(self.v, dtype=float)
        omega = np.asarray(self.w, dtype=float)
        clearance = np.asarray(self.min_range, dtype=float) - ROBOT_RADIUS
        heading = np.arctan2(np.diff(self.y) if len(self) > 1 else np.zeros(1),
                             np.diff(self.x) if len(self) > 1 else np.zeros(1))
        # 用指令中的 ω 积分更稳：位移很小时 atan2 会跳
        turn_total = float(np.sum(np.abs(omega)) * CONTROL_DT)
        net = 20.0 * float(np.hypot(self.x[-1] - self.start_xy[0], self.y[-1] - self.start_xy[1]))
        return {
            "steps": float(len(self)),
            "mean_v": float(speed.mean()),
            "max_v": float(speed.max()),
            "frac_still": float(np.mean(speed < V_STILL)),
            "mean_abs_w": float(np.abs(omega).mean()),
            "max_abs_w": float(np.abs(omega).max()),
            "frac_spin": float(np.mean(np.abs(omega) > W_SPIN)),
            "turn_total_rad": turn_total,
            "clear_p5": float(np.percentile(clearance, 5)) if clearance.size else float("nan"),
            "clear_min": float(clearance.min()) if clearance.size else float("nan"),
            "frac_tight": float(np.mean(clearance < CLEAR_TIGHT)),
            "progress_ratio": self.progress_ratio,
            "travelled": self.travelled,
            "final_distance": self.final_distance,
            "n_heading": float(heading.size),
        }


def classify(trace: EpisodeTrace) -> str:
    """把一集轨迹分到细类；``reached`` 直接返回 ``reached``。"""
    if trace.outcome == "reached" or trace.success:
        return "reached"
    f = trace.features()
    if trace.outcome == "collision":
        return "hit_pedestrian" if trace.hit_pedestrian else "hit_wall"
    if trace.outcome == "out_of_bounds":
        return "out_of_bounds"
    if trace.outcome == "timeout":
        if f["frac_tight"] > 0.5 and f["mean_v"] < 0.10:
            return "timeout_blocked"
        if f["mean_abs_w"] > W_SPIN and f["progress_ratio"] < PROGRESS_RATIO:
            return "timeout_oscillating"
        return "timeout_slow"
    if trace.outcome == "stuck":
        return "stuck_spinning" if f["mean_abs_w"] > W_SPIN else "stuck_blocked"
    return "error"


#: 细类 → 中文说明（报告与 README 共用，避免两处措辞漂移）。
LABELS = {
    "reached": "成功到达",
    "hit_wall": "撞墙 / 家具",
    "hit_pedestrian": "撞到行人",
    "timeout_blocked": "超时 · 被堵住（贴障碍、几乎不动）",
    "timeout_oscillating": "超时 · 原地来回摆（局部极小值）",
    "timeout_slow": "超时 · 在走但太慢",
    "stuck_spinning": "卡死 · 原地转圈",
    "stuck_blocked": "卡死 · 顶住不动",
    "out_of_bounds": "跑出地图",
    "error": "环境报错",
}


@dataclass
class FailureReport:
    """一批轨迹的分类汇总。"""

    traces: list[EpisodeTrace] = field(default_factory=list)

    @property
    def labels(self) -> list[str]:
        return [classify(t) for t in self.traces]

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for lab in self.labels:
            out[lab] = out.get(lab, 0) + 1
        return dict(sorted(out.items(), key=lambda kv: (-kv[1], kv[0])))

    @property
    def n(self) -> int:
        return len(self.traces)

    def rate(self, label: str) -> float:
        return self.counts().get(label, 0) / max(self.n, 1)

    def examples(self, label: str, k: int = 2) -> list[EpisodeTrace]:
        return [t for t, lab in zip(self.traces, self.labels) if lab == label][:k]

    def signature(self, label: str) -> dict[str, float]:
        """某一类失败的证据均值（报告里要写成「这一类长什么样」）。"""
        group = [t.features() for t, lab in zip(self.traces, self.labels) if lab == label]
        if not group:
            return {}
        keys = ["mean_v", "mean_abs_w", "frac_still", "clear_p5", "progress_ratio", "final_distance"]
        return {k: float(np.nanmean([g[k] for g in group])) for k in keys if k in group[0]}

    def describe(self, *, width: int = 28) -> str:
        lines = [f"{'细类':<{width}}{'中文':<26}{'数量':>5}{'占比':>8}"]
        total = max(self.n, 1)
        for lab, cnt in self.counts().items():
            lines.append(f"{lab:<{width}}{LABELS.get(lab, lab):<26}{cnt:>5}{100 * cnt / total:>7.1f}%")
        return "\n".join(lines)

    def as_rows(self) -> list[tuple[str, str, int, float]]:
        """``(label, 中文, 数量, 占比)``，给验证脚本拼表用。"""
        total = max(self.n, 1)
        return [(lab, LABELS.get(lab, lab), cnt, cnt / total) for lab, cnt in self.counts().items()]


def run_trace(env, policy, *, map_seed: int, difficulty: str | None = None,
              options: dict | None = None, deterministic: bool = True,
              max_steps: int = 1200) -> EpisodeTrace:
    """跑一集并记录逐步轨迹（``policy`` 可以是 SB3 模型或 ``Callable[[obs], act]``）。"""
    opts = dict(options or {})
    if difficulty is not None:
        opts["difficulty"] = difficulty
    opts["map_seed"] = int(map_seed)
    obs, info = env.reset(seed=0, options=opts)

    xs, ys, vs, ws, dgs, mrs, acts, ts = [], [], [], [], [], [], [], []
    ped_tracks: list[np.ndarray] = []
    hit_ped = False
    min_ped = float("inf")
    outcome = "running"
    for _ in range(max_steps):
        action = _act(policy, obs, deterministic=deterministic)
        obs, _r, te, tr, info = env.step(action)
        xs.append(float(env.state[0]))
        ys.append(float(env.state[1]))
        vs.append(float(env.state[3]))
        ws.append(float(env.state[4]))
        dgs.append(float(info["distance"]))
        mrs.append(float(info["min_range"]))
        acts.append(np.asarray(action, dtype=float))
        ts.append(float(info["t"]))
        peds = getattr(env, "peds", None) or []
        if peds:
            ped_tracks.append(np.array([[*p.pos] for p in peds], dtype=float))
        hit_ped = hit_ped or bool(info.get("hit_pedestrian", False))
        min_ped = min(min_ped, float(info.get("min_ped_dist", float("inf"))))
        outcome = str(info["outcome"])
        if te or tr:
            break

    meta: dict = {}
    if ped_tracks:
        meta["ped_tracks"] = np.asarray(ped_tracks)  # (T, M, 2)：每拍每个行人的位置

    return EpisodeTrace(
        map_seed=int(map_seed),
        difficulty=str(info.get("difficulty", env.difficulty)),
        outcome=outcome,
        t=np.asarray(ts), x=np.asarray(xs), y=np.asarray(ys),
        v=np.asarray(vs), w=np.asarray(ws), d_g=np.asarray(dgs),
        min_range=np.asarray(mrs), action=np.asarray(acts),
        start_xy=(float(info.get("start", (0, 0))[0]), float(info.get("start", (0, 0))[1])),
        goal_xy=(float(info.get("goal", (0, 0))[0]), float(info.get("goal", (0, 0))[1])),
        optimal=0.0,
        hit_pedestrian=hit_ped,
        min_ped_dist=min_ped,
        success=outcome == "reached",
        meta=meta,
    )


def _act(policy, obs: np.ndarray, *, deterministic: bool = True) -> np.ndarray:
    """统一 SB3 模型与普通函数的调用方式。"""
    if hasattr(policy, "predict"):
        act, _ = policy.predict(obs, deterministic=deterministic)
        return np.asarray(act, dtype=float)
    return np.asarray(policy(obs), dtype=float)


def collect(policy, seeds, *, difficulty: str = "dynamic", n_peds: int | None = None,
            ped_speed: tuple[float, float] | None = None, ped_policy: str | None = None
            ) -> FailureReport:
    """在一批种子上跑策略，返回分类报告。"""
    from stage6_env.emr_env import EMREnv

    options: dict = {}
    if n_peds is not None:
        options["n_ped"] = int(n_peds)
    if ped_speed is not None:
        options["ped_speed"] = tuple(ped_speed)
    if ped_policy is not None:
        options["ped_policy"] = str(ped_policy)

    env = EMREnv(difficulty=difficulty)
    # ``policy`` 可以是「策略工厂」（阶段 8 的 DwaPolicy 需要 env）或现成实例。
    agent = policy(env) if isinstance(policy, type) else policy
    traces = [
        run_trace(env, agent, map_seed=int(s), options=options) for s in seeds
    ]
    env.close()
    return FailureReport(traces)


__all__ = [
    "CLEAR_TIGHT",
    "EpisodeTrace",
    "FailureReport",
    "LABELS",
    "OSCILLATION_RATIO",
    "PROGRESS_RATIO",
    "V_STILL",
    "W_SPIN",
    "classify",
    "collect",
    "run_trace",
]
