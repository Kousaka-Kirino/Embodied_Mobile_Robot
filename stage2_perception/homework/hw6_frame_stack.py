"""
============================================================================
阶段 2 · 作业 6：三帧激光历史 —— deque(maxlen) 与「用当前帧填满」
============================================================================

目标
----
观测的第 7..114 格是 3 帧 × 36 扇区，**旧 -> 新** 拼起来的。这道题要你写一个
只有 30 行的小类把这个历史管起来，然后和 ``ObservationBuilder`` 的 108 维
逐位对拍。第二件更要紧的事：``reset`` 时必须用**当前帧**填满历史，而不是填 0。

原理
----
    帧 k 的 36 扇区：b_k = min(ranges_k.reshape(36, 10), axis=1) / r_max
    历史块：       [b_{t-2}, b_{t-1}, b_t]            （旧 -> 新，长度 108）

    用 deque(maxlen=3)：append 一帧，最旧那帧自己掉出去，不用 bb.pop(0)
    （那是 O(n) 的列表搬移，每步都做一次）。

    填 0 的两条后果，第 1 段会用数字摆出来：
      ① 0 归一化距离 = 0 m，等于告诉策略「三面墙贴脸」，它开机就会原地转向；
      ② 这个假象只在 episode 开头出现两帧，训练时会被当成「随机噪声」学掉，
         于是「刚开机」这个状态永远学不对 —— 扰动出现在策略最脆弱的时刻。

运行
----
    python stage2_perception/homework/hw6_frame_stack.py

产出
----
    终端：reset 之后三段历史是否相同、「填 0 版」差多少（按米算）；5 步真实
    扫描与 ``ObservationBuilder`` 的 108 维逐位对比；帧序验证（最旧在前、
    最新在后）；deque 长度始终 3；判据与结论
============================================================================
"""
from __future__ import annotations

import collections
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]   # homework 是两级
sys.path.insert(0, str(ROOT))

import numpy as np

from stage0_env.config import (
    LIDAR_R_MAX,
    OBS_HISTORY,
    OBS_IDX_CLEARANCE,
    OBS_IDX_LIDAR_BINS,
    OBS_N_LIDAR_BINS,
    OBS_SECTORS,
)
from stage1_maps.mapgen import make_map
from stage2_perception import lidar
from stage2_perception.observation import ObservationBuilder

#: 地图种子：test 区的 2100，和验收脚本同一张图。
SEED = 2100
DIFFICULTY = "medium"
#: 连续推进的步数与随机种子。
N_STEPS = 5
RNG_SEED = 21
#: 判据：108 维逐位误差。
TOL = 1e-6


class FrameStack:
    """3 帧 × 36 扇区的历史；``push`` 返回 108 维、「旧 -> 新」。

    只有一个状态：``collections.deque(maxlen=OBS_HISTORY)``。用 deque 而不是
    list，是因为 ``list.pop(0)`` 要把后面 72 个数全部前移 —— 每控制步都做一次，
    在 10 Hz 的循环里是白送的开销。
    """

    def __init__(self, n: int = OBS_HISTORY) -> None:
        self.n = int(n)
        self._hist: collections.deque[np.ndarray] = collections.deque(maxlen=self.n)

    def reset(self, ranges: np.ndarray) -> None:
        """用当前帧填满历史（不是填 0）—— 见模块开头原理里的两条后果。"""
        raise NotImplementedError("请先实现 reset()")

    def push(self, ranges: np.ndarray) -> np.ndarray:
        """压入一帧，返回 ``(OBS_N_LIDAR_BINS,)`` 的 float64 拼接块。

        步骤提示：``bins = lidar.to_bins(ranges, OBS_SECTORS)``（36 维、已除以
        r_max），append 进 deque，再 ``np.concatenate(list(self._hist))``。
        deque 没满时（第一次 push 前忘了 reset）要从左边补同一帧，别补 0。
        """
        raise NotImplementedError("请先实现 push()")


def main() -> int:
    print("=" * 78)
    print(" 作业 6：三帧激光历史 —— deque(maxlen) 与「用当前帧填满」")
    print("=" * 78)
    try:
        spec = make_map(SEED, DIFFICULTY)
        pose = (float(spec.start[0]), float(spec.start[1]), float(spec.start_yaw))
        state = np.array([pose[0], pose[1], pose[2], 0.0, 0.0], dtype=np.float64)
        print(f"  0. 历史 {OBS_HISTORY} 帧 × {OBS_SECTORS} 扇区 = {OBS_N_LIDAR_BINS} 维，"
              f"占观测的 {OBS_IDX_LIDAR_BINS}..{OBS_IDX_CLEARANCE - 1}；"
              f"地图 seed={SEED}")

        # ---- 1. reset：三段应该一模一样；换成填 0 会差多少 ----
        ranges0 = lidar.scan(spec.grid, pose, rng=np.random.default_rng(RNG_SEED))
        st = FrameStack()
        st.reset(ranges0)
        block = st.push(ranges0)          # reset 后再压一帧，等于「原地不动」
        seg = block.reshape(OBS_HISTORY, OBS_SECTORS)
        d_seg = float(np.abs(seg - seg[-1]).max())
        zero = np.zeros(OBS_N_LIDAR_BINS)
        d_zero = float(np.abs(block - zero).max())
        print(f"  1. reset 后三段之间的最大差 {d_seg:.2e}（应该 0：三帧都是当前帧）")
        print(f"     若改成填 0：与真实块最大差 {d_zero:.4f}（折 {d_zero * LIDAR_R_MAX:.2f} m）；"
              f"0 代表 0 m，策略开机看到的是「三面墙贴脸」")

        # ---- 2. 连续 5 步：与 ObservationBuilder 的 108 维逐位对拍 ----
        rng = np.random.default_rng(RNG_SEED + 1)
        builder = ObservationBuilder()
        ranges = lidar.scan(spec.grid, pose, rng=rng)
        builder.reset(ranges)
        st2 = FrameStack()
        st2.reset(ranges)
        errs = []
        for _ in range(N_STEPS):
            ranges = lidar.scan(spec.grid, pose, rng=rng)
            mine = st2.push(ranges).astype(np.float32)
            obs = builder.build(state, spec.goal, np.zeros(2), ranges)
            ref = np.asarray(obs[OBS_IDX_LIDAR_BINS:OBS_IDX_CLEARANCE])
            errs.append(float(np.abs(mine - ref).max()))
        print(f"  2. 连续 {N_STEPS} 步：与 ObservationBuilder 的 108 维最大差 "
              f"{max(errs):.2e}（阈值 {TOL:g}），逐步 {[f'{e:.1e}' for e in errs]}")

        # ---- 3. 帧序：最旧的在最前面、最新的在最后面 ----
        n_beams = lidar.beam_angles().shape[0]
        st3 = FrameStack()
        st3.reset(np.full(n_beams, 1.0))          # 三帧都是 1 m
        rows = []
        for r in (2.0, 3.0, 4.0):
            b = st3.push(np.full(n_beams, r))
            rows.append((float(b[0] * LIDAR_R_MAX), float(b[-1] * LIDAR_R_MAX)))
        print("  3. reset 时三帧都是 1.0 m；之后依次压入 2、3、4 m：")
        print("     压入 | 块首(最旧) | 块尾(最新)")
        for i, (hd, tl) in enumerate(rows):
            print(f"     {i + 2}.0 m |   {hd:5.1f} m   |  {tl:5.1f} m")
        print(f"     deque 长度始终 = {len(st3._hist)}（maxlen={OBS_HISTORY}，多的自己掉出去）")

        # ---- 4. 与 list.pop(0) 写法比：块一样，代价不一样 ----
        dq: collections.deque[np.ndarray] = collections.deque(maxlen=OBS_HISTORY)
        lst: list[np.ndarray] = []
        for i in range(6):
            f = np.full(OBS_SECTORS, float(i))
            dq.append(f)
            lst.append(f)
            if len(lst) > OBS_HISTORY:
                lst.pop(0)
        same = np.array_equal(np.concatenate(list(dq)), np.concatenate(lst))
        print(f"  4. deque(maxlen=3) 与 list.pop(0) 的块完全一致：{same}；"
              f"但后者每步要搬 {OBS_HISTORY * OBS_SECTORS} 个数，deque 是 O(1)")

        ok = (d_seg == 0.0 and max(errs) <= TOL
              and [r[1] for r in rows] == [2.0, 3.0, 4.0]
              and [r[0] for r in rows] == [1.0, 1.0, 2.0]
              and len(st3._hist) == OBS_HISTORY and same)
    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        print("  提示：reset 里 to_bins 一次，然后 append 同一个 bins 共 OBS_HISTORY 次")
        return 1

    print("-" * 78)
    print(f"  判据：reset 后三段完全相同、108 维误差 ≤ {TOL:g}、块尾是最新帧、长度 = {OBS_HISTORY}")
    print("  结论：" + ("[PASS] 三帧历史与 ObservationBuilder 逐位一致，reset 填的是当前帧"
                       if ok else "[FAIL] 有检查未通过"))
    print(" SELF CHECK（答案写在这里，别只写「是」）")
    print("  1. 为什么 reset 要填当前帧？填 0 会让策略在 episode 开头看到什么？")
    print("  2. 108 维是「旧 -> 新」，如果反过来「新 -> 旧」会怎样？网络能学会吗？")
    print("  3. 为什么是 3 帧而不是 1 帧或 10 帧？从 10 Hz 和 0.6 m/s 算出时间窗。")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
