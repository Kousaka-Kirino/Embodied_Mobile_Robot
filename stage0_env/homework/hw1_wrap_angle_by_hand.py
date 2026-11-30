"""
============================================================================
阶段 0 · 作业 1：三种手写 wrap，与 wrap_angle 对拍 10 万个角
============================================================================

目标
----
`wrap_angle` 是后面 12 个阶段调用次数最多的函数：每一帧观测要算朝向误差、
每一次控制要算最短转角、每一次评测要判「有没有转够」。它只有三行，
但 `-pi` 这一个点的取舍就能让控制器在「目标在正后方」时左右抖。

这道题用三种互不相同的写法实现同一个函数，再和 `kinematics.wrap_angle`
对拍 10 万个随机角 + 9 个边界值，最后回答：**凭什么说三种写法都对？
它们在哪一个点上必然不一样？**

原理
----
    目标区间 (-pi, pi]：左开右闭。取模法的值域是 [-pi, pi)，
    所以「-pi 要搬成 +pi」这一步是必须的：

        wrapped = (a + pi) % (2pi) - pi      # 值域 [-pi, pi)
        if wrapped == -pi: wrapped = +pi     # 搬移后才是 (-pi, pi]

    这道题**先故意不写搬移那一行**，量出漏掉它的代价；main 的 3b 小节
    再用一行补丁把它补回来，看差异是否归零。这比「照着真源抄一遍」
    更能说明：随机测试永远抓不到这个 bug，只有边界值测试能。

    atan2 法的值域同样是 [-pi, pi]，也要搬；while 循环法把条件写成
    `while a <= -pi: a += 2pi`，天然满足左开右闭，不需要搬。

    三种写法的代价完全不同：取模法一次 fmod；atan2 法两次三角 + 一次
    atan2；while 法每圈一次加减 —— 角度越大越慢，而且它是 Python 循环，
    在 10 万个角上会慢一个数量级。

运行
----
    python stage0_env/homework/hw1_wrap_angle_by_hand.py

产出
----
    终端：9 个边界值的四列对照表、10 万随机角的最大误差、-pi 处的差异、
          真源在 -pi 附近的吸附窗口宽度、三种写法的耗时
============================================================================
"""
from __future__ import annotations

import math
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]   # homework 是两级
sys.path.insert(0, str(ROOT))

import numpy as np

from stage0_env.config import SEED_MASTER
from stage0_env.kinematics import wrap_angle

OUT_DIR = pathlib.Path(__file__).resolve().parent / "outputs"
#: 对拍用的随机角个数。10 万个足够把 1e-15 量级的差异逼出来。
N_RANDOM = 100_000
#: 随机角范围（弧度），故意远大于 (-pi, pi]，逼三种实现都做多圈折叠。
ANGLE_RANGE = 100.0
#: 判定「数值一致」的阈值（弧度）。
TOL = 1e-12
#: 计时用的小样本，避免 10 万个角 × 多次重复把这道题跑成 1 分钟。
N_TIME = 10_000
N_REPEAT = 20


def wrap_mod(angle: float | np.ndarray) -> float | np.ndarray:
    """取模法：`(a + pi) % (2pi) - pi`。

    提示：numpy 的 `%` 对负数返回非负余数（和 C 的 `fmod` 相反），
    所以这个写法不需要额外的负数分支。先按最自然的样子写，别急着补
    「把 -pi 搬成 +pi」那一行 —— 这道题就是要量出漏掉它会差多少。

    返回
    ----
    与输入同形状，值域 `[-pi, pi)`；标量输入返回 `float`。
    """
    raise NotImplementedError("请先实现 wrap_mod()")


def wrap_atan2(angle: float | np.ndarray) -> float | np.ndarray:
    """atan2 法：把角映到单位圆上再取回来，`atan2(sin a, cos a)`。

    它在数学上天然落在 `[-pi, pi]`，看起来「不用管边界」—— 先按这个最自然
    的写法实现，边界上的事交给 main 去量。

    返回
    ----
    与输入同形状，值域 `[-pi, pi]`；标量输入返回 `float`。
    """
    raise NotImplementedError("请先实现 wrap_atan2()")


def wrap_while(angle: float | np.ndarray) -> float | np.ndarray:
    """while 循环法：一次加/减一个 `2pi`，直到落进 `(-pi, pi]`。

    提示：循环条件写 `while a <= -pi` 还是 `while a < -pi`，结果只在
    `-pi` 这一个点上不同 —— 这正是本题要对比的第三种写法。

    返回
    ----
    与输入同形状，范围 `(-pi, pi]`；标量输入返回 `float`。
    """
    raise NotImplementedError("请先实现 wrap_while()")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 78)
    print(" 作业 1：三种手写 wrap 与 wrap_angle 对拍")
    print("=" * 78)

    rng = np.random.default_rng(SEED_MASTER)
    angles = rng.uniform(-ANGLE_RANGE, ANGLE_RANGE, N_RANDOM)
    edges = np.array(
        [
            0.0,
            0.5 * math.pi,
            -0.5 * math.pi,
            math.pi,
            -math.pi,
            3.0 * math.pi,
            -3.0 * math.pi,
            2.0 * math.pi,
            -2.0 * math.pi,
        ],
        dtype=np.float64,
    )

    try:
        ref_edges = np.asarray(wrap_angle(edges), dtype=np.float64)
        ref_rand = np.asarray(wrap_angle(angles), dtype=np.float64)
        mod_edges = np.asarray(wrap_mod(edges), dtype=np.float64)
        atan_edges = np.asarray(wrap_atan2(edges), dtype=np.float64)
        while_edges = np.asarray(wrap_while(edges), dtype=np.float64)
        mod_rand = np.asarray(wrap_mod(angles), dtype=np.float64)
        atan_rand = np.asarray(wrap_atan2(angles), dtype=np.float64)
        while_rand = np.asarray(wrap_while(angles), dtype=np.float64)
    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        return 1

    print()
    print(" 1) 9 个边界值：真源 vs 三种手写（单位：弧度）")
    print(f"    {'a/pi':>7} {'真源':>13} {'取模法':>13} {'atan2':>13} {'while':>13}")
    for i, a in enumerate(edges):
        print(
            f"    {a / math.pi:7.2f} {ref_edges[i]:13.9f} {mod_edges[i]:13.9f}"
            f" {atan_edges[i]:13.9f} {while_edges[i]:13.9f}"
        )

    # ---- 10 万随机角：值域、误差、sin/cos 是否守恒 ----
    err_mod = float(np.max(np.abs(mod_rand - ref_rand)))
    err_atan = float(np.max(np.abs(atan_rand - ref_rand)))
    err_while = float(np.max(np.abs(while_rand - ref_rand)))
    n_bad_mod = int(np.sum(np.abs(mod_rand - ref_rand) > TOL))
    n_bad_atan = int(np.sum(np.abs(atan_rand - ref_rand) > TOL))
    n_bad_while = int(np.sum(np.abs(while_rand - ref_rand) > TOL))
    print()
    print(f" 2) {N_RANDOM} 个 [-{ANGLE_RANGE:.0f}, {ANGLE_RANGE:.0f}] 随机角")
    print(f"    最大误差：取模 {err_mod:.1e} / atan2 {err_atan:.1e}"
          f" / while {err_while:.1e}（阈值 {TOL:.0e}）")
    print(f"    超过阈值的样本数：{n_bad_mod} / {n_bad_atan} / {n_bad_while}")
    print(f"    值域：取模 [{mod_rand.min():+.9f}, {mod_rand.max():+.9f}]，"
          f"真源 [{ref_rand.min():+.9f}, {ref_rand.max():+.9f}]")
    d_sin = float(np.max(np.abs(np.sin(mod_rand) - np.sin(angles))))
    d_cos = float(np.max(np.abs(np.cos(mod_rand) - np.cos(angles))))
    print(f"    sin/cos 守恒：取模法与原始角差 {max(d_sin, d_cos):.1e}")

    # ---- ±pi：三种写法的「必然分歧点」----
    i_neg_pi = int(np.flatnonzero(edges == -math.pi)[0])
    i_pos_pi = int(np.flatnonzero(edges == math.pi)[0])
    i_3pi = int(np.flatnonzero(edges == -3.0 * math.pi)[0])
    d_mod_pi = abs(float(mod_edges[i_neg_pi]) - float(ref_edges[i_neg_pi]))
    d_atan_pi = abs(float(atan_edges[i_neg_pi]) - float(ref_edges[i_neg_pi]))
    d_while_pi = abs(float(while_edges[i_neg_pi]) - float(ref_edges[i_neg_pi]))
    print()
    print(" 3) 分歧点：a = -pi（真源给 +pi，这是 (-pi, pi] 的右端点）")
    print(f"    取模法给 {mod_edges[i_neg_pi]:+.9f}，差 {d_mod_pi:.9f} = {d_mod_pi / math.pi:.1f} pi")
    print(
        f"    atan2  给 {atan_edges[i_neg_pi]:+.9f}，差 {d_atan_pi:.9f}"
        f" = {d_atan_pi / math.pi:.1f} pi"
    )
    print(f"    while  给 {while_edges[i_neg_pi]:+.9f}，差 {d_while_pi:.1e}")
    print(f"    a = +pi ：取模差 {abs(mod_edges[i_pos_pi] - ref_edges[i_pos_pi]) / math.pi:.1f} pi、"
          f"atan2 差 {abs(atan_edges[i_pos_pi] - ref_edges[i_pos_pi]) / math.pi:.1f} pi、"
          f"while 差 {abs(while_edges[i_pos_pi] - ref_edges[i_pos_pi]):.1e}")
    print(f"    a = -3pi：取模差 {abs(mod_edges[i_3pi] - ref_edges[i_3pi]) / math.pi:.1f} pi、"
          f"atan2 差 {abs(atan_edges[i_3pi] - ref_edges[i_3pi]) / math.pi:.1f} pi、"
          f"while 差 {abs(while_edges[i_3pi] - ref_edges[i_3pi]):.1e}")

    # ---- 一行补丁：把 -pi 搬成 +pi 之后，三者与真源还剩多少差 ----
    def _patch(w: np.ndarray) -> np.ndarray:
        return np.where(np.isclose(w, -math.pi), math.pi, w)

    patch_mod = float(np.max(np.abs(_patch(mod_edges) - ref_edges)))
    patch_atan = float(np.max(np.abs(_patch(atan_edges) - ref_edges)))
    patch_while = float(np.max(np.abs(_patch(while_edges) - ref_edges)))
    print()
    print(" 3b) 补一行 `w = np.where(np.isclose(w, -pi), pi, w)` 之后，9 个边界值最大误差")
    print(f"    取模 {patch_mod:.1e} / atan2 {patch_atan:.1e} / while {patch_while:.1e}"
          f"（阈值 {TOL:.0e}）")

    # ---- 真源在 -pi 附近的「吸附窗口」：二分找边界 ----
    lo, hi = 0.0, 1e-3
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if float(wrap_angle(-math.pi + mid)) > 0.0:
            lo = mid
        else:
            hi = mid
    snap = hi
    close_tol = 1e-8 + 1e-5 * math.pi
    print()
    print(" 4) 真源的 -pi 吸附窗口（它是用 np.isclose 判的，不是用 ==）")
    print(f"    实测边界 |a + pi| <= {snap:.3e} rad 会被搬到 +pi")
    print(f"    np.isclose 默认容差 1e-8 + 1e-5*pi = {close_tol:.3e} rad，两者一致")
    print(f"    窗口内一次搬移引入的角度跳变 = 2pi = {2 * math.pi:.6f} rad")

    # ---- 耗时：同一个小样本各跑 N_REPEAT 次 ----
    sample = angles[:N_TIME]
    timings: dict[str, float] = {}
    for name, fn in (
        ("取模", wrap_mod),
        ("atan2", wrap_atan2),
        ("while", wrap_while),
    ):
        t0 = time.perf_counter()
        for _ in range(N_REPEAT):
            fn(sample)
        timings[name] = (time.perf_counter() - t0) * 1e3 / N_REPEAT
    print()
    print(f" 5) 耗时（{N_TIME} 个角，重复 {N_REPEAT} 次取平均）")
    for name, ms in timings.items():
        print(f"    {name:<6} {ms:7.3f} ms/次")
    print(f"    atan2 / 取模 = {timings['atan2'] / timings['取模']:.2f} 倍")

    ok = (
        err_mod < TOL
        and err_atan < TOL
        and err_while < TOL
        and abs(d_mod_pi - 2.0 * math.pi) < 1e-9
        and abs(d_atan_pi - 2.0 * math.pi) < 1e-9
        and d_while_pi < TOL
        and max(d_sin, d_cos) < 1e-12
        and patch_mod < TOL
        and patch_atan < TOL
        and patch_while < TOL
    )
    print()
    print(" SELF CHECK（答案写在这里，别只写「是」）")
    print(f"  1. 三种写法在 -pi 上谁对谁错？取模/atan2 差 {d_mod_pi / math.pi:.0f}pi，"
          f"补一行后 {patch_mod:.0e}；while 天生差 {d_while_pi:.0e}")
    print(f"  2. 为什么 atan2 最慢？它比取模多花 {timings['atan2'] / timings['取模']:.1f} 倍时间")
    print(f"  3. 真源为什么用 isclose 而不是 ==？吸附窗口 {snap:.2e} rad，宽度来自浮点误差")
    print()
    print(f" [{'PASS' if ok else 'FAIL'}] 判据：10 万随机角最大误差 < {TOL:.0e}、"
          f"-pi 处差异恰为 2pi、补一行后边界误差 < {TOL:.0e}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
