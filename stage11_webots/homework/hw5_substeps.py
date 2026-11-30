"""
============================================================================
阶段 11 · 作业 5：20 ms 的仿真步，怎么变成 10 Hz 的决策
============================================================================

目标
----
Webots 的仿真步长是 ``basicTimeStep = 20 ms``（50 Hz），而我们的策略是
10 Hz 决策（``CONTROL_DT = 100 ms``）。桥接层用 ``SUBSTEPS = 5`` 把两者
对齐：每 5 帧调一次策略，其余 4 帧发「保持上一条命令」。

这道题要求你**不靠猜**，用一个会计数的假策略把这条时间线跑出来：1 秒内
策略被调了几次、新命令发了几条、hold 了几帧、决策落在哪些帧上。跑完你会
看到两个反直觉的数字：1 秒内是 11 次决策（不是 10 次），首个决策间隔只有
4 帧（80 ms，不是 100 ms）—— 这两件事都能从代码里解释清楚。

原理
----
    传感器：  每 20 ms 一帧         → 50 Hz
    决策：    每 100 ms 一次        → 10 Hz
    SUBSTEPS = CONTROL_DT / SIM_DT = 0.10 / 0.02 = 5

    第 k 帧（k 从 0 起，对应 t = k·20 ms）：
        首帧 k=0              → 必须决策（``_last is None``，还没有上一条命令）
        之后计数先自增再取模   → 决策落在 k = 0, 4, 9, 14, 19, …
                                 首个间隔 4 帧（80 ms），此后每 5 帧（100 ms）
        其余帧                → ``reason="hold"``，轮速沿用上一条命令

    1 s = 50 帧，决策 11 次 = 首帧 1 次 + 之后 10 次；hold 39 帧。
    11 次 ÷ 1.0 s = 11 Hz，这是「含首帧」的平均值，稳态仍是 10 Hz。

运行
----
    python stage11_webots/homework/hw5_substeps.py

产出
----
    终端：substeps = 1 / 5 / 10 三张对照表的「策略次数 / 新命令 / hold」，
          决策帧下标与间隔，以及「首帧不决策」的代价
============================================================================
"""
from __future__ import annotations

import pathlib
import sys
from dataclasses import dataclass

ROOT = pathlib.Path(__file__).resolve().parents[2]   # homework 是两级
sys.path.insert(0, str(ROOT))

import numpy as np

from stage0_env.config import CONTROL_DT, LIDAR_BEAMS, SIM_DT
from stage11_webots.bridge import SUBSTEPS, SensorFrame, WebotsBridge


@dataclass
class Cadence:
    """一秒时间线的统计结果。"""

    substeps: int
    n_frames: int
    policy_calls: int
    new_commands: int
    holds: int
    decision_frames: list[int]

    @property
    def t_sim(self) -> float:
        return self.n_frames * SIM_DT

    @property
    def holds_ratio(self) -> float:
        return self.holds / max(1, self.n_frames)


def run_one_second(*, substeps: int = 5, n_frames: int = 50) -> Cadence:
    """跑 ``n_frames`` 帧，统计策略调用 / 新命令 / hold / 决策帧。

    提示：用一个空列表当计数器（``calls = [0]``），策略写成
    ``def policy(obs): calls[0] += 1; return np.array([1.0, 0.0])``；
    每帧构造 ``SensorFrame(stamp=i*SIM_DT, pose=(0.0, 0.0, 0.0), ranges=...)``，
    调 ``bridge.step(frame)``；命令是不是 hold 看 ``cmd.reason``，
    决策帧就是「不是 hold」的那些 i。
    """
    raise NotImplementedError("请先实现 run_one_second()")


def main() -> int:
    print("=" * 78)
    print(" 作业 5：20 ms 的仿真步，怎么变成 10 Hz 的决策")
    print("=" * 78)

    try:
        c1 = run_one_second(substeps=1)
        c5 = run_one_second(substeps=5)
        c10 = run_one_second(substeps=10)
    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        return 1

    print()
    print(f" SIM_DT = {SIM_DT * 1000:.0f} ms，CONTROL_DT = {CONTROL_DT * 1000:.0f} ms，"
          f"SUBSTEPS = {SUBSTEPS}（库里的常量）")
    print(f" 1 s = {c5.n_frames} 帧，每帧 {SIM_DT * 1000:.0f} ms")
    print()
    print(f" {'substeps':>9}{'策略调用':>10}{'新命令':>8}{'hold':>7}{'hold 占比':>11}")
    print(" " + "-" * 46)
    for c in (c1, c5, c10):
        print(f" {c.substeps:>9}{c.policy_calls:>10}{c.new_commands:>8}"
              f"{c.holds:>7}{c.holds_ratio:>10.0%}")

    gaps = [b - a for a, b in zip(c5.decision_frames, c5.decision_frames[1:])]
    print()
    print(f" substeps=5 的决策帧：{c5.decision_frames}")
    print(f" 帧间隔：{gaps[:6]} …（首个 {gaps[0]} 帧 = {gaps[0] * SIM_DT * 1000:.0f} ms，"
          f"之后 {gaps[1]} 帧 = {gaps[1] * SIM_DT * 1000:.0f} ms）")
    print(f" 1 s 内 {c5.policy_calls} 次决策 ÷ {c5.t_sim:.1f} s = "
          f"{c5.policy_calls / c5.t_sim:.1f} Hz（含首帧；稳态 10 Hz）")

    print()
    print(" 首帧为什么必须立刻决策：")
    late = c5.policy_calls - 1
    print(f"    若等满 5 帧（t=100 ms）才决策，前 4 帧（80 ms）没有命令，"
          f"车原地不动，")
    print(f"    1 s 内只剩 {late} 次决策，比现在少 1 次；而 80 ms 在 10 Hz 的"
          f"闭环里已经是 0.8 个周期")

    print()
    print(" 反过来，如果每帧都决策：")
    print(f"    1 s 内要调 {c5.n_frames} 次策略，是现在 {c5.policy_calls} 次的 "
          f"{c5.n_frames / c5.policy_calls:.1f} 倍；")
    print("    而传感器只有 50 Hz，多出来的调用看到的还是同一帧数据，纯浪费。")

    ok = (
        SUBSTEPS == 5
        and abs(CONTROL_DT - SUBSTEPS * SIM_DT) < 1e-12
        and c1.policy_calls == 50 and c1.new_commands == 50 and c1.holds == 0
        and c5.policy_calls == 11 and c5.new_commands == 11 and c5.holds == 39
        and c5.decision_frames[:3] == [0, 4, 9]
        and c10.policy_calls == 6 and c10.new_commands == 6 and c10.holds == 44
    )
    print()
    print(" SELF CHECK（答案写在这里，别只写「是」）")
    print("  1. 1 s 内为什么是 11 次决策而不是 10 次？多出来的那一次从哪来？")
    print("  2. 首个决策间隔为什么是 4 帧，而不是 5 帧？把计数器改成"
          "「先判断再自增」会怎样？")
    print("  3. hold 期间电机的 setVelocity 应该重复下发还是保持不动？"
          "两种做法在 Webots 里有什么区别？")
    print()
    print(f" [{'PASS' if ok else 'FAIL'}] 判据：substeps=5 时 11 / 11 / 39、决策帧 "
          f"0,4,9、substeps=1 时 50 / 50 / 0")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
