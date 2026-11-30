"""==== 阶段 3 · 作业 4：把车投影到路径上 —— 弧长 s 与横偏 d ====

目标
    实现 project_point(q, path)：把一个点 q 投到折线 path 上，返回
    (弧长 s, 横向偏差 d, 最近段的编号)。要求一次算完所有线段（向量化），
    再拿解析例子和「2 mm 稠密采样」这种笨办法对拍。

原理
    折线由 N 个点、N−1 条线段组成。对每条线段 [a, b]，令 ab = b − a，
    投影参数 t = clip((q−a)·ab / |ab|², 0, 1)，垂足 foot = a + t·ab，
    点到线段的距离就是 |q − foot|。取距离最小的那一段，弧长
    s = 前 j 段累计长度 + t_j·|ab_j|。t 被夹在 [0,1] 里，所以路径起点
    外侧的点会自然夹到 s = 0，端点外侧夹到 s = 总长。

运行
    & D:\\Miniconda3\\envs\\emr\\python.exe stage3_control/homework/hw4_projection_arclength.py

产出
    3 个解析例子的 (s, d, 段号)，1 组 500 点随机对拍的最大偏差，
    末尾 [PASS]/[FAIL]，退出码 0 表示通过。
"""
from __future__ import annotations

import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]  # homework 是两级
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

#: 随机对拍的种子
SEED = 20261129
#: 随机点个数
N_RANDOM = 500
#: 笨办法的采样间距，2 mm
SAMPLE_STEP = 0.002


def project_point(q: np.ndarray, path: np.ndarray) -> tuple[float, float, int]:
    """把点 q 投影到折线 path 上。

    参数
        q     (2,) 查询点
        path  (N, 2) 折线顶点，N ≥ 2

    返回
        (s, d, seg)：从起点算起的弧长、点到折线的距离、最近线段的编号（0 起）

    提示
        1. a = path[:-1]，b = path[1:]，ab = b − a，ab2 = (ab·ab)。全是 (N−1, 2)。
        2. 分子 (q − a)·ab 可以写成 `np.einsum("jk,jk->j", q - a, ab)`，
           一次算完 N−1 条线段；不要写 Python 循环。
        3. t = clip(分子 / maximum(ab2, 1e-12), 0.0, 1.0)，foot = a + t[:, None]*ab。
        4. d² = ((foot − q)²).sum(axis=1)，argmin 拿到 seg，再回填 s 和 d。
        5. s 用「前 seg 段累计长度 + t[seg]·sqrt(ab2[seg])」；
           累计长度可以用 np.concatenate([[0.0], np.cumsum(np.sqrt(ab2))])。
    """
    raise NotImplementedError("请先实现 project_point()")


def sample_path(path: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    """把折线按 step 稠密采样，返回 (采样点 (M,2), 每个点的弧长 (M,))。

    这是「笨办法」对拍用的脚手架，不用你写。
    """
    pts = []
    ss = []
    s0 = 0.0
    for a, b in zip(path[:-1], path[1:]):
        seg = float(np.linalg.norm(b - a))
        n = max(2, int(math.ceil(seg / step)) + 1)
        for k in range(n):
            u = k / (n - 1)
            pts.append(a + u * (b - a))
            ss.append(s0 + u * seg)
        s0 += seg
    return np.asarray(pts), np.asarray(ss)


def main() -> int:
    print("=" * 78)
    print("阶段 3 · 作业 4：把车投影到路径上 —— 弧长 s 与横偏 d")
    print("=" * 78)
    try:
        line = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
        corner = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 2.0]])
        s1, d1, i1 = project_point(np.array([1.2, 0.20]), line)
        s2, d2, i2 = project_point(np.array([2.0, 1.00]), corner)
        s3, d3, i3 = project_point(np.array([-1.0, 0.00]), line)
        print(f"1) 直线   q=(1.20, 0.20) → s={s1:.9f} d={d1:.9f} 段号={i1}")
        print(f"2) 折线   q=(2.00, 1.00) → s={s2:.9f} d={d2:.9f} 段号={i2}"
              "（拐角后 1 m，弧长应为 3.0）")
        print(f"3) 起点外 q=(-1.00, 0.00) → s={s3:.9f} d={d3:.9f} 段号={i3}"
              "（应夹到 s=0）")

        # 4) 随机对拍：一条折线，500 个点，用 2 mm 稠密采样当参考答案
        zig = np.array(
            [[0.0, 0.0], [1.5, 0.0], [2.5, 1.0], [2.5, 2.5], [1.0, 3.0], [0.5, 1.5]]
        )
        pts, ss = sample_path(zig, SAMPLE_STEP)
        rng = np.random.default_rng(SEED)
        qs = rng.uniform(low=[-0.4, -0.4], high=[2.9, 3.4], size=(N_RANDOM, 2))
        err_d = 0.0
        err_s = 0.0
        for q in qs:
            s, d, _ = project_point(q, zig)
            dist = np.linalg.norm(pts - q, axis=1)
            k = int(np.argmin(dist))
            err_d = max(err_d, abs(d - float(dist[k])))
            err_s = max(err_s, abs(s - float(ss[k])))
        print(f"4) {N_RANDOM} 个随机点 vs {SAMPLE_STEP * 1000:.0f} mm 稠密采样："
              f"max|Δd|={err_d:.2e} m，max|Δs|={err_s:.2e} m")

        ok = (
            abs(s1 - 1.2) < 1e-9
            and abs(d1 - 0.2) < 1e-9
            and i1 == 1
            and abs(s2 - 3.0) < 1e-9
            and abs(d2) < 1e-9
            and i2 == 1
            and abs(s3) < 1e-9
            and abs(d3 - 1.0) < 1e-9
            and i3 == 0
            and err_d < 3e-3
            and err_s < 5e-3
        )
        print("-" * 78)
        print(f" [{'PASS' if ok else 'FAIL'}] 判据：三个解析例 (s,d,段号) 全对；"
              "500 点对拍 max|Δd| < 3 mm、max|Δs| < 5 mm")
        print(f" 结论：{'向量化投影和笨办法一致，误差只剩采样间距' if ok else '对不上，先查 t 有没有夹到 [0,1]'}")

        print("-" * 78)
        print("SELF CHECK（答案写在这里，别只写「是」）")
        print(f" 1) 解析例 2 的弧长为什么是 {s2:.3f} 而不是 2.0？")
        print(f" 2) 对拍误差 {err_d * 1000:.3f} mm，它和采样间距 {SAMPLE_STEP * 1000:.0f} mm "
              "是什么量级关系？")
        print(f" 3) 如果 path 里有一条零长度线段（两个顶点重合），你的代码会出什么？"
              "现在是怎么兜住的？")
        return 0 if ok else 1
    except NotImplementedError as exc:  # 唯一允许的 try/except
        print(f"还没做完：{exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
