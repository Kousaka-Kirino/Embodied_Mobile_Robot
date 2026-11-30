"""==============================================================================
阶段 8 · 作业 4：一条轨迹，怎么变成一句「它为什么没到」
==============================================================================

目标
----
写一个 ``features()``：从一条 ``EpisodeTrace`` 里算 5 个证据
（``mean_v`` / ``frac_still`` / ``frac_spin`` / ``clear_p5`` / ``progress_ratio``）；
再写一个 ``classify_trace()``：用这 5 个证据 + ``outcome`` 判出**细类**
（9 个失败类之一，或 ``reached``）。

判完要和项目里的 ``stage8_dynamic.failure.classify`` **逐条对上**——
不是「差不多」，是同一条轨迹给出同一个字符串。

原理
----
五个证据的定义（全部是数组上的一个归约）：

    mean_v        = mean(v)                         平均速度
    frac_still    = mean(v < V_STILL)               停在原地的比例
    frac_spin     = mean(|ω| > W_SPIN)              原地打转的比例
    clear_p5      = percentile(min_range - ROBOT_RADIUS, 5)   净空的 5 分位
    progress_ratio = (d_g[0] - d_g[-1]) / max(d_g[0], 1e-6)   走了该走的多少

``clear_p5`` 用 5 分位而不是最小值：最小值由一个瞬间决定（路过一个门框就够了），
5 分位说的是「这一集里它有多少时间是贴着的」。

判定的顺序是**先看结局，再看证据**，因为结局是环境给的硬事实：

    outcome=reached              → reached
    outcome=collision            → hit_pedestrian（hit_pedestrian 为真）或 hit_wall
    outcome=out_of_bounds        → out_of_bounds
    outcome=timeout  + frac_tight>0.5 且 mean_v<0.10  → timeout_blocked
    outcome=timeout  + mean_abs_w>W_SPIN 且 progress_ratio<0.5 → timeout_oscillating
    outcome=timeout              → timeout_slow
    outcome=stuck    + mean_abs_w>W_SPIN  → stuck_spinning
    outcome=stuck                → stuck_blocked
    其余                         → error

注意 ``timeout_blocked`` 要**两个条件同时成立**：只看 ``frac_tight`` 会把
「贴着墙慢慢绕」误判成「被堵住」；只看 ``mean_v`` 会把「原地打转」也算进来。

运行
----
    python stage8_dynamic/homework/hw4_failure_features.py

产出
----
终端：
    1) 9 条合成轨迹的判类表（自算 / 模块 / 是否一致）
    2) 5 个证据的逐条对比（最大误差）
    3) 摆动比：振荡轨迹 > 3、直线 = 1，一条 [PASS] 判据行与三问 SELF CHECK
"""
from __future__ import annotations

import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]      # homework 是两级
sys.path.insert(0, str(ROOT))

import numpy as np

from stage0_env.config import CONTROL_DT, ROBOT_RADIUS
from stage8_dynamic.failure import (
    CLEAR_TIGHT,
    PROGRESS_RATIO,
    V_STILL,
    W_SPIN,
    EpisodeTrace,
    classify,
)

# ==== 1. 常量 ====
#: 每条合成轨迹多少拍。40 拍 = 4 s，够让「平均」有意义。
STEPS = 40
#: 判据：自算的 5 个证据与模块的差。
FEAT_TOL = 1e-9
#: 判据：自算判类与模块判类的一致条数。
N_CASES = 9


# ==== 2. 待实现 ====
def features(trace: EpisodeTrace) -> dict[str, float]:
    """算出 5 个证据。

    要求
    ----
    返回的字典至少含这 5 个键，值都是 ``float``：

    - ``mean_v`` = ``float(np.mean(trace.v))``；
    - ``frac_still`` = ``float(np.mean(trace.v < V_STILL))``；
    - ``frac_spin`` = ``float(np.mean(np.abs(trace.w) > W_SPIN))``；
    - ``clear_p5`` = ``min_range - ROBOT_RADIUS`` 的 5 分位
      （``np.percentile(..., 5)``）；
    - ``progress_ratio`` = ``(d_g[0] - d_g[-1]) / max(d_g[0], 1e-6)``。

    另外顺手返回 ``mean_abs_w``（判「打转/来回摆」要用），以及 ``frac_tight``
    （净空 < CLEAR_TIGHT 的比例）。``steps`` 也返回，方便打印。

    提示：``np.mean(布尔数组)`` 直接就是比例，不用先转 float；``np.percentile``
    的第二个参数是百分位（5 就是 5%），不是 0.05。
    """
    raise NotImplementedError("请先实现 features()")


def classify_trace(trace: EpisodeTrace) -> str:
    """按「先结局、后证据」的顺序判细类，返回 ``LABELS`` 里的键。

    要求
    ----
    - 严格按上面「原理」里的 8 条顺序判，第一条命中就返回；
    - ``timeout_blocked`` 必须 ``frac_tight > 0.5`` **且** ``mean_v < 0.10``；
    - ``timeout_oscillating`` 必须 ``mean_abs_w > W_SPIN`` **且**
      ``progress_ratio < PROGRESS_RATIO``；
    - 兜底返回 ``"error"``（项目规定：不允许 UNKNOWN，见 README §4.3）。

    提示：先写 ``if trace.outcome == "reached" or trace.success``，再 ``if
    trace.outcome == "collision"``；每次都从 ``features(trace)`` 里取数，
    不要就地重算——重算两次就容易写成两套口径。
    """
    raise NotImplementedError("请先实现 classify_trace()")


# ==== 3. 主流程 ====
def make_trace(
    outcome: str,
    *,
    v: float,
    w: float,
    clear: float = 2.0,
    progress: float = 0.1,
    hit_ped: bool = False,
    oscillate: bool = False,
    steps: int = STEPS,
) -> EpisodeTrace:
    """造一条合成轨迹（这个不用你写，判据要用它当输入）。

    ``progress`` 是「从 10 m 外走到还剩多少」：0.1 表示只推进了 10%。
    位置按 ``v·Δt`` 积分，``w`` 只影响 ``frac_spin`` 与摆动比，不改位置。
    ``oscillate=True`` 让 ω 在后半段反号：净转角为 0，摆动比就是 ``inf``
    （这正是 ``OSCILLATION_RATIO`` 想量的那种「来回摆」）。
    """
    t = np.arange(steps, dtype=float) * CONTROL_DT
    speed = np.full(steps, float(v))
    omega = np.full(steps, float(w))
    if oscillate:
        omega[steps // 2:] *= -1.0
    x = np.cumsum(speed * CONTROL_DT)
    x = np.concatenate([[0.0], x])[:steps]
    y = np.zeros(steps)
    d_g = np.linspace(10.0, 10.0 * (1.0 - progress), steps)
    return EpisodeTrace(
        map_seed=2300,
        difficulty="synthetic",
        outcome=outcome,
        t=t,
        x=x,
        y=y,
        v=speed,
        w=omega,
        d_g=d_g,
        min_range=np.full(steps, float(clear) + ROBOT_RADIUS),
        action=np.zeros((steps, 2), dtype=float),
        start_xy=(0.0, 0.0),
        goal_xy=(10.0, 0.0),
        optimal=10.0,
        hit_pedestrian=hit_ped,
        min_ped_dist=float("inf"),
        success=outcome == "reached",
    )


def oscillation_ratio(trace: EpisodeTrace) -> float:
    """摆动比 = 累计转角 / 净转角。

    直线走：累计转角 0，净转角 0 → 记 1.0（没有摆动）。
    来回摆：累计转角 2.4 rad、净转角 0 → ``inf``，远大于阈值 3.0。
    ``OSCILLATION_RATIO = 3.0`` 就是给这个比值定的线（见 README §4.2）。
    """
    total = float(np.sum(np.abs(trace.w)) * CONTROL_DT)
    net = abs(float(np.sum(trace.w) * CONTROL_DT))
    if total < 1e-12:
        return 1.0
    if net < 1e-12:
        return float("inf")
    return total / net


CASES: tuple[tuple[str, dict], ...] = (
    ("reached", dict(outcome="reached", v=0.30, w=0.00, progress=1.00)),
    ("hit_wall", dict(outcome="collision", v=0.40, w=0.00)),
    ("hit_pedestrian", dict(outcome="collision", v=0.40, w=0.00, hit_ped=True)),
    ("out_of_bounds", dict(outcome="out_of_bounds", v=0.40, w=0.00)),
    ("timeout_blocked", dict(outcome="timeout", v=0.02, w=0.05, clear=0.15, progress=0.05)),
    ("timeout_oscillating", dict(outcome="timeout", v=0.20, w=0.60, clear=1.50, progress=0.20,
                                 oscillate=True)),
    ("timeout_slow", dict(outcome="timeout", v=0.15, w=0.00, clear=1.20, progress=0.30)),
    ("stuck_spinning", dict(outcome="stuck", v=0.01, w=0.80, clear=1.00, progress=0.02)),
    ("stuck_blocked", dict(outcome="stuck", v=0.005, w=0.02, clear=1.00, progress=0.02)),
)


def main() -> int:
    print("=" * 78)
    print(" 作业 4：一条轨迹，怎么变成一句「它为什么没到」")
    print("=" * 78)
    print()

    try:
        print(f" 阈值：V_STILL={V_STILL:.2f} m/s，W_SPIN={W_SPIN:.2f} rad/s，"
              f"CLEAR_TIGHT={CLEAR_TIGHT:.2f} m，PROGRESS_RATIO={PROGRESS_RATIO:.2f}")
        print(f" {len(CASES)} 条合成轨迹，每条 {STEPS} 拍（{STEPS * CONTROL_DT:.1f} s）")
        print()
        print(f"   {'轨迹（期望）':<20}{'自算':<20}{'模块':<20}{'一致':>6}")
        print("   " + "-" * 74)

        hits = 0
        max_err = 0.0
        keys = ("mean_v", "frac_still", "frac_spin", "clear_p5", "progress_ratio")
        for want, kw in CASES:
            trace = make_trace(**kw)
            mine = features(trace)
            theirs = trace.features()
            got = classify_trace(trace)
            ref = classify(trace)
            same = got == ref == want
            hits += int(same)
            for k in keys:
                max_err = max(max_err, abs(float(mine[k]) - float(theirs[k])))
            print(f"   {want:<20}{got:<20}{ref:<20}{'是' if same else '否':>4}")

        print()
        print(f"   判类一致 {hits}/{len(CASES)} 条；5 个证据与模块的最大误差 "
              f"{max_err:.1e}（判据 < {FEAT_TOL:.0e}）")

        # ---- 3.1 摆动比：说明为什么 OSCILLATION_RATIO=3.0 是个有意义的线 ----
        osc = make_trace(outcome="timeout", v=0.20, w=0.60, clear=1.50, progress=0.20,
                         oscillate=True)
        straight = make_trace(outcome="timeout", v=0.20, w=0.00, clear=1.50, progress=0.20)
        r_osc = oscillation_ratio(osc)
        r_str = oscillation_ratio(straight)
        print(f"   摆动比：振荡轨迹 {r_osc:.2f}（inf 表示净转角为 0），"
              f"直线 {r_str:.2f}；阈值 3.0")

        # ---- 3.2 一条真实轨迹上的同一套数 ----
        real = make_trace(outcome="timeout", v=0.05, w=0.05, clear=0.20, progress=0.02)
        fr = features(real)
        print(f"   贴墙那一条：mean_v={fr['mean_v']:.3f} m/s、frac_tight={fr['frac_tight']:.2f}、"
              f"clear_p5={fr['clear_p5']:.3f} m → {classify_trace(real)}")

        print()
        ok = (hits == N_CASES
              and max_err < FEAT_TOL
              and r_osc > 3.0
              and r_str == 1.0
              and classify_trace(real) == "timeout_blocked")

        print(" SELF CHECK（答案写在这里，别只写「是」）")
        print(f"  1. 为什么 timeout 要先判「贴近 + 不走」再判「打转」？因为被堵住的人"
              f"常常在原地左右扭着找缝，ω 也不小；先判摆动会把它算成「局部极小值」，"
              f"而这两类的修法完全不同（一个是绕开，一个是打破对称）。"
              f"判据里 frac_tight > 0.5 就是用来抢在摆动前面的"
              f"（实测这条贴墙轨迹 frac_tight={fr['frac_tight']:.2f}）。")
        print(f"  2. 为什么 clear_p5 用 5 分位而不是最小值？最小值由一个瞬间决定"
              f"（路过一个门框就够了），5 分位说的是「有多少时间贴着」；"
              f"实测这条贴墙轨迹的 clear_p5={fr['clear_p5']:.3f} m。")
        print(f"  3. 为什么兜底是 error 而不是 unknown？因为失败分类学的用途是"
              f"「按类修」：unknown 是一个不能修、也不能计数的桶；error 至少指向"
              f"「环境自己报错」，有地方可查（README §4.3）。")
        print()
        print(f" [{'PASS' if ok else 'FAIL'}] 判据：{len(CASES)} 条合成轨迹全部判对"
              f"（{hits}/{N_CASES}），5 个证据最大误差 {max_err:.1e} < {FEAT_TOL:.0e}；"
              f"摆动比 振荡 {r_osc:.2f} > 3.0、直线 {r_str:.2f} = 1.0")
        return 0 if ok else 1

    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        print(" 提示：features 里 5 个键都是「数组 → 一个数」的归约，逐个抄公式即可；"
              "classify 里先把 outcome 的四条写死，再写 timeout 的三条分支。")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
