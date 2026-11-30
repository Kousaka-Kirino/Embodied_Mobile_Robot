"""
============================================================================
阶段 6 · 作业 6：1.6 ms 里谁最贵，为什么不能把 360 束改成 180 束
============================================================================
目标
----
``__init__.py`` 说「一步 ≈ 1.6–1.7 ms（激光 1.4 + 观测 0.08 + 语义 0.06/拍
+ 物理 0.05）」，可验收报告里整步是 2.2–2.3 ms。差的 0.6–0.7 ms 去哪了？

这道题把一步拆成五块分别计时，用**实测占比**回答三个问题：
哪一块最贵、那 0.7 ms 的差额是谁、把 360 束减半能快多少。最后一个问题的
答案会让你明白：为什么阶段 6 宁可慢也不动束数，以及阶段 9 真要动的话
必须重新验收哪些东西。

原理
----
    一拍控制（10 Hz）里发生的事，按耗时排：

        scan      360 束一起推进 + 二分细化 ≈ 1.8 ms   ← 占了七成
        observe   3 帧 × 36 扇区 + 3 楔形 + 拼接 ≈ 0.16 ms
        sem       128×128 BEV 语义图重绘（5 Hz，摊到每拍 ≈ 0.08 ms）
        physics   limit_twist + 5 × rk4_step ≈ 0.08 ms
        info      to_bins + wedge_clearance + sem_ratio + reward_terms

    为什么「减束数」几乎不省时间：``scan_static`` 的循环次数由量程与容差
    决定（最多 64 轮推进 + 8 轮二分），每一轮都把全部光束的数组一起算，
    单轮成本里有一大截是固定的 numpy 调度开销。360 → 180 只是把每轮算的
    数组变窄一半，轮数一点没少——所以加速比接近 1，而不是 2。真正能省时间
    的是**降低扫描频率**（10 Hz → 5 Hz 直接省一半）或减少迭代轮数。

    计时为什么要用 ``time.process_time()``：墙钟（``perf_counter``）会把
    这台机器上别的进程（文档构建、编辑器索引）算进来，同一段代码能在
    330–640 步/秒之间跳；CPU 时间只算本进程得到的 CPU，才是「这段代码
    有多快」。每一块跑 200 次、重复 5 轮取中位数，把调度抖动挤出去。

    为什么还要「自动放大次数」：Windows 上 ``time.process_time()`` 的实际
    粒度约 15.6 ms，一轮只跑 10 ms 的话，读数不是 0 就是 15.6 ms，折算成
    单次就是 0 或 0.078 ms——你会看到物理块 0.078 ms、观测块 0.156 ms，
    那不是「观测比物理慢一倍」，那是同一个数跳了两格。所以先探一次单次
    成本，再把这轮要跑的次数放大到「一轮 ≥ 50 ms」，让量化误差降到 1% 以下；
    调用极快的 ``reward_terms`` 因此会被放大到两三万次一轮。

    为什么不能直接改束数：``OBS_DIM = 123`` 的 108 维激光段是按
    「3 帧 × 36 扇区」写死的，而 36 扇区的角度表来自 ``LIDAR_BEAMS = 360``；
    ``wedge_clearance`` 也按 360 束的角度算掩码。改束数不是改一个常量，
    是改一份**对外契约**——所有跑过的实验、保存的模型、报告里的数字全部作废；
    而按上面的道理，改完也快不了几毫秒：收益与代价完全不成比例。

运行
----
    python stage6_env/homework/hw6_step_cost.py

产出
----
    终端：
      1) 五块的单次耗时（ms）与占比
      2) 四块之和对整步的覆盖率（剩下的是 info 与 Python 开销）
      3) 360 束 vs 180 束的扫描耗时（预期「几乎不变」）与 Amdahl 外推的吞吐
============================================================================
"""
from __future__ import annotations

import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]   # homework 是两级
sys.path.insert(0, str(ROOT))

import numpy as np

from stage0_env.config import LIDAR_BEAMS, OBS_SECTORS, PERF_ENV_SPS
from stage2_perception.camera import render_semantic, sem_ratio
from stage2_perception.lidar import beam_angles, scan, scan_static, to_bins, wedge_clearance
from stage6_env.dynamics import execute
from stage6_env.emr_env import EMREnv
from stage6_env.reward import reward_terms

#: 每一块跑多少次、重复几轮（取中位数）。
N_CALLS = 200
ROUNDS = 5
#: 一轮至少要跑这么久（秒），否则 process_time 的 15.6 ms 粒度会把结果量化。
MIN_ROUND_S = 0.05
#: 探针的累计读数至少要到这么久（秒），否则「2 ms 读成 0」会让次数被放大到天上去。
PROBE_MIN_S = 0.02
#: 探针次数上限；再快也就放大到这里。
PROBE_MAX_N = 20_480
#: 一轮的时间上限（秒）：贵的块宁可少跑几次，也不要把一轮拖成几分钟。
ROUND_BUDGET_S = 0.5
#: 自动放大后的次数上限，防止极快的函数把一轮撑到几秒。
N_MAX = 100_000
#: 计时用的动作：原地小幅转圈。不撞、不到，30 拍（3 s）内也不会被判卡死。
PROBE_ACTION = np.array([0.0, 1.0], dtype=np.float32)
#: 每个 episode 采多少拍（要小于卡死窗口 4 s = 40 拍，否则每条都带一次 result()）。
STEPS_PER_EPISODE = 30
#: 判据：束数减半后，扫描耗时的变化不该超过这个倍数（成本跟着迭代轮数走，不跟着束数走）。
SPEEDUP_TOL = 1.3
#: 判据：五块之和最多能超整步多少（各块单独计时、误差叠加，留 15% 余量）。
COVER_TOL = 1.15


# ============================================================================
# 1. 计时工具
# ============================================================================
def time_calls(fn, n: int = N_CALLS, rounds: int = ROUNDS) -> float:
    """跑 ``rounds`` 轮、每轮**至少** ``n`` 次，返回单次毫秒数的中位数。

    要求
    ----
    - 用 ``time.process_time()``，不要用 ``time.perf_counter()``；
    - 每轮重新取时间差再除以这一轮实际跑的次数，不要把所有样本混在一起算
      平均——中位数要按「轮」算，这样一次调度抖动只会污染一轮；
    - 先热身，再把探针次数翻倍到累计读数 ≥ ``PROBE_MIN_S``（一次读不准：
      2 ms 的调用会被 15.6 ms 的粒度读成 0），然后把这轮的次数放大到
      「≥ ``MIN_ROUND_S``」，并用 ``ROUND_BUDGET_S`` 给一轮封顶——
      整步这种 2 ms 的块绝不能被放大成十万次；
    - 返回 ``float``，单位毫秒。

    提示：为什么先跑一轮「热身」再开始计？第一次调用会触发 numpy 的
    惰性导入与内存分配，那一轮的读数通常偏高 20% 以上。
    """
    raise NotImplementedError("请先实现 time_calls()")


def breakdown(env: EMREnv) -> dict[str, float]:
    """把一步拆成五块，返回每块的毫秒数（键：scan/observe/sem/physics/info）。

    要求
    ----
    - ``scan``：``stage2_perception.lidar.scan(grid, state, rng=env._rng, noise=True)``；
    - ``observe``：``env._builder.build(state, goal, prev_action, ranges, sem)``；
    - ``sem``：``render_semantic(grid, state, goal=goal, goal_zone=True)``；
    - ``physics``：``execute(state, action)``（即一拍 0.1 s 的推进）；
    - ``info``：``to_bins(ranges)`` + ``wedge_clearance(ranges)`` + ``sem_ratio(sem)``
      ——这三样是 ``env.step`` 为了填 ``info`` 每拍都要重算的，很容易被忽略。

    提示：把要用的量先取成局部变量（``grid = env.grid`` 之类），
    别在 lambda 里反复走属性查找——那会把属性访问的时间算进被测代码。
    """
    raise NotImplementedError("请先实现 breakdown()")


def step_cost(env: EMREnv, n: int = N_CALLS) -> float:
    """整步 ``env.step`` 的单次毫秒数（中位数）。

    要求
    ----
    - 每 ``STEPS_PER_EPISODE`` 拍 ``reset(seed=0)`` 一次，避免触发卡死
      （4 s = 40 拍）后每条都多算一次 ``result()``；
    - reset 的开销摊到每拍上，所以这个数**略高于**纯 ``step`` 的时间——
      在结论里要说明这一点，不要拿它和报告的 2.19 ms 硬比。

    提示：把「reset + 30 拍」当成一个整体计时，再除以 30，
    比用 ``perf_counter`` 逐拍打点更稳（逐拍打点本身要花 1 μs 以上）。
    """
    raise NotImplementedError("请先实现 step_cost()")


def scan_cost(env: EMREnv, beams: int, n: int = N_CALLS) -> float:
    """指定束数的一次无噪声扫描耗时（毫秒）。

    要求
    ----
    - 用 ``scan_static(grid, pose, angles=beam_angles(beams))``，
      两次测量都不带噪声，只比「光束数」这一个变量；
    - ``pose`` 取 ``env.state``。

    提示：``beam_angles(n)`` 的第 0 束在正后方、第 n/2 束在正前方，
    所以 180 束不是「前 180 束」，而是「每 2° 一束」。
    """
    raise NotImplementedError("请先实现 scan_cost()")


# ============================================================================
# 2. 主流程
# ============================================================================
def main() -> int:
    print("=" * 78)
    print(" 作业 6：1.6 ms 里谁最贵，为什么不能把 360 束改成 180 束")
    print("=" * 78)

    try:
        env = EMREnv(difficulty="easy", map_seed=2000)
        env.reset(seed=0)
        blocks = breakdown(env)
        step_ms = step_cost(env)
        scan360 = scan_cost(env, LIDAR_BEAMS)
        scan180 = scan_cost(env, LIDAR_BEAMS // 2)
        # 顺手确认 reward_terms 不在热点上（一行 ≈ 2 μs）
        r_ms = time_calls(
            lambda: reward_terms(3.0, 2.5, np.zeros(2), PROBE_ACTION.astype(float), 8.0)
        )
    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        return 1

    total = sum(blocks.values())
    print(f" 每块 ≥ {N_CALLS} 次（自动放大到每轮 ≥ {MIN_ROUND_S * 1000:.0f} ms）"
          f" × {ROUNDS} 轮取中位数（进程 CPU 时间）；"
          f"整步按 {STEPS_PER_EPISODE} 拍/episode 计时")
    print()
    print(f"    {'块':<12}{'单次 ms':>10}{'占整步':>9}  说明")
    notes = {
        "scan": f"{LIDAR_BEAMS} 束 × 二分，噪声与丢点都开",
        "observe": f"3 帧 × {OBS_SECTORS} 扇区 + 3 楔形 + 拼接",
        "sem": "BEV 语义图重绘（真实频率 5 Hz）",
        "physics": "limit_twist + 5 × rk4_step(0.02 s)",
        "info": "to_bins + wedge_clearance + sem_ratio",
    }
    for key in ("scan", "observe", "sem", "physics", "info"):
        print(f"    {key:<12}{blocks[key]:>10.3f}{100 * blocks[key] / step_ms:>8.1f}%  "
              f"{notes[key]}")
    print(f"    {'合计':<12}{total:>10.3f}{100 * total / step_ms:>8.1f}%  "
          f"（剩下的：reset 摊销、reward、字典与 Python 调用）")
    print(f"    {'整步':<12}{step_ms:>10.3f}{100.0:>8.1f}%  "
          f"（30 拍/episode，含 reset 摊销）")
    print()
    print(f"    报告里的整步是 2.19 ms（空载参考 1.6–1.7 ms）；"
          f"本机实测 {step_ms:.2f} ms、五块合计 {total:.2f} ms，"
          f"覆盖率 {100 * total / step_ms:.1f}%")
    print(f"    reward_terms 单项 {r_ms * 1000:.1f} μs —— 不在热点上，"
          f"别为它做优化")
    print()
    print(f"    束数实验（都不带噪声，只改光束数）：")
    speedup = scan360 / scan180
    print(f"      {LIDAR_BEAMS} 束 {scan360:.3f} ms、{LIDAR_BEAMS // 2} 束 {scan180:.3f} ms，"
          f"加速 {speedup:.2f}×——束数减半，耗时几乎不动")
    pred = step_ms - scan360 + scan180
    print(f"      为什么不省：scan_static 的成本跟着「迭代轮数」走，不跟着束数走——"
          f"每一轮都是整套数组运算，")
    print(f"        轮数（最多 64 轮推进 + 8 轮二分细化）由 8 m 量程与容差决定，"
          f"与有几束无关；减半只是把每轮变窄")
    print(f"      按 Amdahl 外推整步：{step_ms:.3f} → {pred:.3f} ms，"
          f"吞吐 {1000 / step_ms:.0f} → {1000 / pred:.0f} 步/秒"
          f"（门槛 {PERF_ENV_SPS:.0f}）——省不下几毫秒")
    print(f"      为什么阶段 6 不改：OBS_DIM=123 的 108 维按「3 帧 × 36 扇区」写死，"
          f"36 扇区的角度表来自 LIDAR_BEAMS={LIDAR_BEAMS}，")
    print(f"        wedge_clearance 也按 {LIDAR_BEAMS} 束算掩码；改束数 = 改契约，"
          f"所有历史实验与已保存模型作废")
    print(f"      阶段 9 若真要改：① 改 config 三个常量 → ② 重算 obs 布局并更新 "
          f"OBS_SLICES/文档 → ③ 重跑 check_env →")
    print(f"        ④ 重跑 stage6 verify 的 20 项（尤其 3、7、15 项）→ "
          f"⑤ 用同一 seed 重测吞吐并写进报告")
    print(f"      真要提速，先动这三样：扫描频率（10 Hz → 5 Hz 直接省一半）、"
          f"迭代轮数、扇区数——都不是束数")

    blocks_ok = all(v > 0.0 for v in blocks.values()) and total < COVER_TOL * step_ms
    share_ok = blocks["scan"] / step_ms > 0.4
    beam_ok = 1.0 / SPEEDUP_TOL <= speedup <= SPEEDUP_TOL
    ok = blocks_ok and share_ok and beam_ok
    print()
    print(" SELF CHECK（答案写在这里，别只写「是」）")
    print("  1. 谁最贵？扫描。360 束一起做「推进 + 二分细化」，每一轮都是整套数组运算，"
          "占了整步七成；所以任何「让环境快一点」的想法都要先看这一块")
    print("  2. 「1.6 ms」和「2.2 ms」差在哪？1.6 是四块之和，"
          "2.2 还包含 info 里的 to_bins/wedge_clearance/sem_ratio 与字典构造——"
          "它们每拍都重算，是固定开销")
    print(f"  3. 减到 180 束划算吗？不划算：实测只快 {speedup:.2f}×（几乎没变），"
          f"却要让全部历史实验作废；扫描的成本由迭代轮数决定，"
          f"要提速得减轮数或降频率，不是动束数")
    print()
    print(f" [{'PASS' if ok else 'FAIL'}] 判据：五块都 > 0、五块合计 ≤ 整步的 "
          f"{COVER_TOL * 100:.0f}%、扫描占比 > 40%、{LIDAR_BEAMS // 2} 束耗时变化 ≤ "
          f"{(SPEEDUP_TOL - 1) * 100:.0f}%（成本由迭代轮数决定，不由束数决定）")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
