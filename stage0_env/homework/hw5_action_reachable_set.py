"""
============================================================================
阶段 0 · 作业 5：在 (v, omega) 平面上画出动作的可达集
============================================================================

目标
----
策略网络输出的是 `a in [-1, 1]^2`，可 DWA、A*、PID 都在 `(v, omega)` 上工作。
这两者之间隔着一个映射：`v = V_MAX*(a0+1)/2`、`omega = W_MAX*a1`。
这道题把 200×200 个动作全部映射一遍，画成图，然后回答三个问题：

    1. 可达集在 (v, omega) 平面上是什么形状？面积多大？
    2. 哪些 (v, omega) 永远取不到？是「映射写错了」还是「故意的」？
    3. 为什么 v 用 (a+1)/2，而 omega 直接用 a？

原理
----
    动作 -> 期望 twist::

        v     = V_MAX * (a0 + 1) / 2      值域 [0, V_MAX]
        omega = W_MAX * a1                值域 [-W_MAX, W_MAX]

    两个维度都线性，所以 200×200 的方格映过去还是矩形（不是圆盘）::

        可达集面积 = V_MAX * 2*W_MAX
        动作空间面积 = 2 * 2 = 4
        面积比 = V_MAX * W_MAX / 2

    `v < 0`（倒车）是**整块半平面**都不可达 —— 这不是 bug，是
    `config.py` 里写死的取舍：不设计倒车，评测指标和奖励就不用特判。

运行
----
    python stage0_env/homework/hw5_action_reachable_set.py

产出
----
    stage0_env/homework/outputs/action_reachable.png
    终端：可达集的范围、面积、分辨率、与 action_to_twist 的逐点误差
============================================================================
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]   # homework 是两级
sys.path.insert(0, str(ROOT))

import numpy as np

from stage0_env.config import (
    ACTION_HIGH,
    ACTION_LOW,
    ACTION_V_OFFSET,
    ACTION_V_SCALE,
    SEED_MASTER,
    V_MAX,
    W_MAX,
)
from stage0_env.kinematics import action_to_twist
from stage0_env.plotting import PALETTE, save_figure, setup_matplotlib

OUT_DIR = pathlib.Path(__file__).resolve().parent / "outputs"
#: 每个维度采样多少个动作。200×200 = 4 万个点，画出来已经能看出边界。
GRID_N = 200


def sample_actions(n: int) -> np.ndarray:
    """在 `[-1, 1]^2` 上均匀采样 `n × n` 个动作。

    返回
    ----
    `(n*n, 2)` 数组，行序为「a0 慢、a1 快」（先扫完一行 a1，再换下一行 a0），
    这样第 `i * n + j` 行对应 `a0 = -1 + 2i/(n-1)`、`a1 = -1 + 2j/(n-1)`。
    """
    raise NotImplementedError("请先实现 sample_actions()")


def map_actions(actions: np.ndarray) -> np.ndarray:
    """把 `(N, 2)` 的动作批量映射成 `(N, 2)` 的 `(v, omega)`。

    要求：结果必须与 `kinematics.action_to_twist` 逐点一致（误差 < 1e-15），
    并且是**向量化**的 —— 4 万个点用 Python 循环也能跑，但 DWA 每帧要采样
    上千条，那里再用循环就是 30 Hz 变 3 Hz。

    返回
    ----
    `(N, 2)` 数组，第 0 列是 v（m/s），第 1 列是 omega（rad/s）。
    """
    raise NotImplementedError("请先实现 map_actions()")


def plot_reachable(twists: np.ndarray, path: pathlib.Path) -> pathlib.Path:
    """画可达集散点图并保存，返回图片路径。

    图里至少要有：散点、`v = 0` 的竖线、`v < 0` 的不可达阴影、
    以及一句标注面积与采样数。
    """
    raise NotImplementedError("请先实现 plot_reachable()")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 78)
    print(" 作业 5：动作空间的可达集")
    print("=" * 78)
    print(f" 动作范围 [{ACTION_LOW:.1f}, {ACTION_HIGH:.1f}]^2、采样 {GRID_N}×{GRID_N} = "
          f"{GRID_N * GRID_N} 个点")
    print(f" 映射：v = {V_MAX:.2f}*(a0+{ACTION_V_OFFSET:.0f})*{ACTION_V_SCALE:.1f}、"
          f"omega = {W_MAX:.2f}*a1")

    try:
        actions = sample_actions(GRID_N)
        twists = map_actions(actions)
        fig_path = plot_reachable(twists, OUT_DIR / "action_reachable.png")
    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        return 1

    v, w = twists[:, 0], twists[:, 1]
    dv = (V_MAX - 0.0) / (GRID_N - 1)
    dw = (2.0 * W_MAX) / (GRID_N - 1)
    area = float((v.max() - v.min()) * (w.max() - w.min()))
    print()
    print(f" 1) 可达集范围：v [{v.min():.4f}, {v.max():.4f}] m/s、"
          f"omega [{w.min():.4f}, {w.max():.4f}] rad/s")
    print(f"    采样分辨率：dv = {dv:.6f} m/s、domega = {dw:.6f} rad/s")
    print(f"    可达集面积 {area:.4f} (m/s)*(rad/s)，动作空间面积 4.0000，比值 {area / 4.0:.4f}")

    # 与标量函数逐点对拍：向量化最容易在「行列顺序」上写错。
    rng = np.random.default_rng(SEED_MASTER)
    idx = rng.choice(actions.shape[0], 1000, replace=False)
    worst = 0.0
    for i in idx:
        ref_v, ref_w = action_to_twist(actions[i])
        worst = max(worst, abs(ref_v - v[i]), abs(ref_w - w[i]))
    print(f"    与 action_to_twist 逐点对拍（1000 个点）：最大差 {worst:.1e}（阈值 1e-15）")

    # 边界上的点：这些行的存在说明映射是满射（每个可达 twist 都有动作）。
    n_v0 = int(np.sum(np.isclose(v, 0.0)))
    n_vmax = int(np.sum(np.isclose(v, V_MAX)))
    n_wmax = int(np.sum(np.isclose(np.abs(w), W_MAX)))
    print()
    print(" 2) 边界样本数（200 个一列/一行，正好对上说明网格没串行）")
    print(f"    v = 0（a0 = -1）：{n_v0} 个；v = V_MAX（a0 = +1）：{n_vmax} 个；"
          f"|omega| = W_MAX：{n_wmax} 个")

    print()
    print(" 3) 哪些 (v, omega) 不可达？")
    print(f"    (a) v < 0 的整个半平面：{GRID_N * GRID_N // 2} 个动作样本里没有一个落到 v < 0，")
    print("        因为 (a0+1)/2 把 [-1,1] 映到 [0,1] —— 这是「不设计倒车」的显式取舍")
    print(f"    (b) v > {V_MAX:.2f} m/s：动作最大值 a0 = 1 就对应 {V_MAX:.2f}，再快没有动作")
    print(f"    (c) |omega| > {W_MAX:.2f} rad/s：同上，a1 已经顶到 ±1")
    print("    (d) 结论：可达集是矩形，不是圆盘 —— 说明这个动作空间里 v 与 omega 互不约束，")
    print("        DWA 若需要「高速时限制转角」，必须在采样阶段另加约束，不能指望动作空间")

    print()
    print(f" 图已保存：{fig_path}")
    print(f" 相对路径：outputs/{fig_path.name}")

    ok = (
        abs(float(v.min()) - 0.0) < 1e-12
        and abs(float(v.max()) - V_MAX) < 1e-12
        and abs(float(np.abs(w).max()) - W_MAX) < 1e-12
        and worst < 1e-15
        and n_v0 == GRID_N
        and n_wmax == 2 * GRID_N
    )
    print()
    print(" SELF CHECK（答案写在这里，别只写「是」）")
    print(f"  1. 可达集面积 {area:.3f} 只有动作空间 4.000 的 {area / 4.0 * 100:.0f}%，少掉的是哪一半？")
    print(f"  2. v=0 的样本有 {n_v0} 个而不是 1 个 —— 为什么「停车」在动作空间里是一整条边？")
    print("  3. 若把 omega 也改成 (a1+1)/2，车就只能左转不能右转，代价是多少自由度？")
    print()
    print(f" [{'PASS' if ok else 'FAIL'}] 判据：v 范围恰为 [0, {V_MAX:.2f}]、"
          f"|omega| 上界 {W_MAX:.2f}、逐点误差 < 1e-15、边界样本数 = {GRID_N}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
