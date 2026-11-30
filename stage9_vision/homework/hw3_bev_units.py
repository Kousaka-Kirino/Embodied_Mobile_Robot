"""==============================================================================
阶段 9 · 作业 3：一格到底有多远（0.0625 与 0.05）
==============================================================================

目标
----
把阶段 9 的头号 bug 亲手复现一遍：同一块椅子像素，用两种「一格多长」去
算栅格索引，再把索引换回世界坐标，看它偏到哪儿去。

原理
----
工程里有两套分辨率，名字很像、数值不一样：

    BEV_RES = 0.0625   # 相机俯视图一个像素的边长（6 m / 96 px）
    GRID_RES = 0.05    # 规划栅格一个格子的边长（20 m / 400 格）

相机像素 → 世界坐标，用的是 ``BEV_RES``（这一步没错）：

    fwd   = (48 − (row + 0.5)) · BEV_RES
    right = ((col + 0.5) − 48) · BEV_RES
    x = x0 + cosθ · fwd + sinθ · right
    y = y0 + sinθ · fwd − cosθ · right

世界坐标 → 栅格索引，必须用 ``GRID_RES``：

    ix = floor(x / GRID_RES)      # 错写成 floor(x / BEV_RES) 就是那个 bug

因为 0.0625 / 0.05 = 1.25，格子被当成大了 25%，同一个世界坐标算出来的
索引就只有原来的 80%；等 A* 再按 0.05 解释这些索引，椅子就跑到 80% 的
位置上去了（12 m → 9.6 m，10 m → 8.0 m）。

运行
----
    python stage9_vision/homework/hw3_bev_units.py

产出
----
终端：
    1) 一张「k 格 = 多少米」的对照表（两种边长、差值、比值）
    2) 椅子在 (12, 10)：正确映射的质心与误差、错映射的质心与误差
    3) 一条 [PASS] 判据行与三问 SELF CHECK
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np

from stage0_env.config import BEV_PX, BEV_RES, GRID_RES
from stage9_vision.chairs import Chair, overlay_chairs

# ==== 1. 常量 ====
#: 机器人位姿：站在 (10, 10)，朝 +x。
POSE = (10.0, 10.0, 0.0)
#: 椅子摆在机器人正前方 2 m —— 正好在相机视场中间。
CHAIR_XY = (12.0, 10.0)
#: 判据：正确映射的质心误差（和验收第 9 项同一个阈值）。
ERR_OK_MAX = 0.15
#: 判据：错映射的误差至少要这么大，才配叫「头号 bug」。
ERR_BUG_MIN = 2.0
#: 判据：坐标缩到 80%，允许 1e-3 的浮点误差。
RATIO = GRID_RES / BEV_RES


# ==== 2. 待实现 ====
def bev_pixel_world(pose: tuple[float, float, float], *, n: int = BEV_PX):
    """把 ``n×n`` 的俯视图像素中心变成世界坐标，返回 ``(wx, wy)`` 两张 ``(n, n)`` 图。

    要求
    ----
    - 用 ``BEV_RES`` 和 ``BEV_PX / 2``，别写死 48 或 3.0（``BEV_PX`` 一改就错）；
    - 像素中心是 ``row + 0.5``，不是 ``row``（差半格，质心会偏 3 cm）；
    - 第 0 行是车头前方（``fwd`` 最大），第 0 列是车的左边（``right`` 最小）——
      先跟 ``stage2_perception/camera.py`` 的 ``bev_axes()`` 对一遍再写。
    """
    raise NotImplementedError("请先实现 bev_pixel_world()")


def cells_of(
    sem: np.ndarray, pose: tuple[float, float, float], *, res: float = GRID_RES
) -> tuple[np.ndarray, np.ndarray]:
    """把语义图里所有非空格子写成栅格索引，返回 ``(iy, ix)``。

    要求
    ----
    - 先 ``bev_pixel_world``，再用 ``sem != 0`` 选出障碍像素；
    - ``ix = floor(x / res)``、``iy = floor(y / res)``，``res`` 由调用者决定——
      这个参数就是本作业的全部戏眼；
    - 返回 int64。
    """
    raise NotImplementedError("请先实现 cells_of()")


def centroid_of_cells(
    iy: np.ndarray, ix: np.ndarray, *, res: float = GRID_RES
) -> tuple[float, float]:
    """把栅格索引换回世界坐标的质心，返回 ``(cx, cy)``。

    要求
    ----
    - 格子中心是 ``(ix + 0.5) * res``，不是 ``ix * res``；
    - 这里**永远**传 ``GRID_RES``：世界只认一种格子，索引写错了是调用者的事。
    """
    raise NotImplementedError("请先实现 centroid_of_cells()")


# ==== 3. 主流程 ====
def main() -> int:
    print("=" * 78)
    print(" 作业 3：一格到底有多远（0.0625 与 0.05）")
    print("=" * 78)
    print()
    print(f" BEV_RES = {BEV_RES}（{BEV_PX} px 的俯视图）；"
          f"GRID_RES = {GRID_RES}（20 m / 400 格）")
    print(f" 两者之比 {BEV_RES / GRID_RES:.4f}：拿 BEV_RES 当格子边长，"
          f"格子就大了 {(BEV_RES / GRID_RES - 1) * 100:.0f}%")
    print()

    try:
        # ---- 3.1 k 格在两种世界里的长度 ----
        print(" k 格 = 多少米？")
        print(f"   {'k':>4}{'0.05 × k':>12}{'0.0625 × k':>14}{'差':>10}{'比值':>9}")
        print("   " + "-" * 50)
        for k in (1, 2, 10, 48, 96, 200):
            a = GRID_RES * k
            b = BEV_RES * k
            print(f"   {k:>4}{a:>12.4f}{b:>14.4f}{b - a:>10.4f}{b / a:>9.4f}")
        print()

        # ---- 3.2 椅子：(12, 10) 被写到哪里去了 ----
        sem = overlay_chairs(np.zeros((BEV_PX, BEV_PX), np.uint8), POSE,
                             [Chair(*CHAIR_XY)])
        n_px = int((sem != 0).sum())
        print(f" 椅子 ({CHAIR_XY[0]:.2f}, {CHAIR_XY[1]:.2f})、位姿 {POSE}："
              f"相机里占 {n_px} 个像素")
        print()
        print(f"   {'写法':<26}{'格数':>6}{'质心 x':>10}{'质心 y':>10}{'误差 m':>10}")
        print("   " + "-" * 64)
        rows = []
        for label, res in (("res=GRID_RES（对）", GRID_RES),
                           ("res=BEV_RES（错）", BEV_RES)):
            iy, ix = cells_of(sem, POSE, res=res)
            cx, cy = centroid_of_cells(iy, ix)
            err = float(np.hypot(cx - CHAIR_XY[0], cy - CHAIR_XY[1]))
            rows.append((label, len(ix), cx, cy, err))
            print(f"   {label:<26}{len(ix):>6}{cx:>10.3f}{cy:>10.3f}{err:>10.3f}")
        print()

        _, n_ok, cx_ok, cy_ok, err_ok = rows[0]
        _, n_bug, cx_bug, cy_bug, err_bug = rows[1]
        ratio_x = cx_bug / cx_ok if cx_ok else float("nan")
        ratio_y = cy_bug / cy_ok if cy_ok else float("nan")
        print(f" 同一把椅子，两种写法差 {err_bug:.3f} m；坐标比 {ratio_x:.4f} / {ratio_y:.4f}"
              f"（期望 {RATIO:.4f}）")
        print(f" 注意格数一样（{n_ok} = {n_bug}）：错的不是「看见几个格子」，"
              f"是「这些格子在世界里的哪儿」。")
        print()

        ok = (err_ok <= ERR_OK_MAX and err_bug >= ERR_BUG_MIN
              and abs(ratio_x - RATIO) <= 1e-3 and abs(ratio_y - RATIO) <= 1e-3)
        print(" SELF CHECK（答案写在这里，别只写「是」）")
        print(f"  1. 为什么错的那次误差是 {err_bug:.2f} m，而不是「一点点」？"
              f"因为误差随距离线性放大：格子被当成大了 25%，第 240 格（12 m）"
              f"只算了 {240 * RATIO:.0f} 格，读回来就是 {cx_bug:.2f} m。"
              f"起点附近（1 m 以内）只错 0.2 m，看着像噪声；越远越离谱。")
        print(f"  2. 验收里为什么专门设了一项「已知椅子质心误差 ≤ {ERR_OK_MAX} m」？"
              f"因为它能同时抓住两种错：单位错（这次差 {err_bug:.2f} m）"
              f"和「椅子没进相机」（那一项会直接 0 格、均值出 nan）。"
              f"只测「有没有障碍」测不出这两种。")
        print(f"  3. 正确的质心 ({cx_ok:.3f}, {cy_ok:.3f}) 离真值差 {err_ok:.3f} m——"
              f"这次是运气好（椅子正好在整数米、圆盘左右对称）。换一把偏半格的椅子，"
              f"质心会差 1~3 cm：栅格是 {GRID_RES} m 一格的离散化，圆盘边缘的像素"
              f"落进哪一格有半格抖动。这就是阈值定在 {ERR_OK_MAX} m 而不是 0.01 m 的原因。")
        print()
        print(f" [{'PASS' if ok else 'FAIL'}] 判据：正确映射误差 {err_ok:.3f} ≤ {ERR_OK_MAX}"
              f"；错误映射误差 {err_bug:.3f} ≥ {ERR_BUG_MIN}"
              f"；坐标比 {ratio_x:.4f} = {RATIO:.4f}（±1e-3）")
        return 0 if ok else 1

    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        print(" 提示：先把 bev_pixel_world 写对——它和 camera.py 的 bev_axes() 是一回事，"
              "只差一个位姿变换。写完后先用 k=1 那行对一下：一格应该是 0.05 m。")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
