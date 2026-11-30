"""==============================================================================
阶段 9 · 作业 4：距离门、面积门、开运算——三道闸门各拦什么
==============================================================================

目标
----
把 ``sem_to_cells`` 里的四步过滤拆开，一次只动一个旋钮，看每一种「不该进
栅格的东西」是被哪道闸门拦下来的：

    开运算（3×3） → 连通域 → 面积 ≥ 24 px → 世界边界 → 距离 ∈ [0.55, 3.0] m

原理
----
**距离门**是逐像素筛的，不是逐块：

    keep = (d >= MIN_DETECT_RANGE) & (d <= max_range)

所以椅子不会整块留或整块丢，而是在半径附近漏下一圈格子。0.3 m 的椅子
最远才 0.5 m（< 0.55），整块丢掉；0.4 m 的椅子外沿到 0.6 m，漏下几个格。

**开运算**吃掉「贴着大块的稀疏边缘」：先腐蚀再膨胀，1~2 像素宽的细线
（阴影边界、墙缝）直接消失，0.2 m 的椅子（约 44 像素）留下但瘦一圈。

**面积门**吃掉「整块都很小」的误检：一个 3×3 的暗斑（9 像素）开运算
吃不掉（它自己就是个实心块），只有 24 像素的门能拦住它。

三道闸门各管一类错误，谁也替不了谁。

运行
----
    python stage9_vision/homework/hw4_distance_gate.py

产出
----
终端：
    1) 6 行「场景 / 渲染像素 / 保留格（开运算+面积 24）/ 不开运算 / 面积门关掉」表
    2) 与官方 sem_to_cells 的逐行对照（0.3 / 2.0 / 4.0 / 3.2 m）
    3) 一条 [PASS] 判据行与三问 SELF CHECK
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy import ndimage

from stage0_env.config import BEV_PX, GRID_RES, SEM_FURNITURE
from stage9_vision.chairs import Chair, overlay_chairs
from stage9_vision.fusion import (
    DETECT_RANGE,
    MIN_AREA_PX,
    MIN_DETECT_RANGE,
    OBSTACLE_CLASSES,
    bev_to_world_grid,
    sem_to_cells,
)

# ==== 1. 常量 ====
#: 机器人位姿：站在 (10, 10)、朝 +x；椅子都摆在它前面。
POSE = (10.0, 10.0, 0.0)
#: 四个「距离」场景 + 一个「斜前方、在视场内、但超出 3 m」的场景。
CASES = [
    ("0.3 m 椅子", (10.3, 10.0)),
    ("0.4 m 椅子", (10.4, 10.0)),
    ("2.0 m 椅子", (12.0, 10.0)),
    ("4.0 m 椅子", (14.0, 10.0)),
    ("3.2 m 斜前方", (12.2, 12.32)),
]
#: 判据：2.0 m 那把椅子应该留下多少格（验收第 10 项报的就是这个数）。
CELLS_AT_2M = 36


# ==== 2. 待实现 ====
def keep_cells(
    sem: np.ndarray,
    pose: tuple[float, float, float],
    *,
    min_range: float = MIN_DETECT_RANGE,
    max_range: float = DETECT_RANGE,
    min_area: int = MIN_AREA_PX,
    opening: bool = True,
    classes: tuple[int, ...] = OBSTACLE_CLASSES,
    map_size: float = 20.0,
) -> tuple[np.ndarray, np.ndarray]:
    """语义图 → 栅格索引，四步过滤都能单独关掉。

    要求
    ----
    - 顺序不能换：``binary_opening`` → ``ndimage.label`` → 面积筛 → 世界边界 → 距离门；
    - 面积用 ``np.bincount(lab.ravel())``，别对每个连通域写 for + sum；
    - 距离是「像素中心到机器人」的欧氏距离：``d2 = (xs-x0)**2 + (ys-y0)**2``；
    - 落格用 ``floor(x / GRID_RES)``，返回 ``(iy, ix)``，都是 int64；
    - ``opening=False`` 时跳过开运算，``min_area=1`` 时等于关掉面积门。
    """
    raise NotImplementedError("请先实现 keep_cells()")


# ==== 3. 主流程 ====
def count_cells(sem, *, min_area=MIN_AREA_PX, opening=True) -> int:
    """只关心格数的薄包装。不用你写。"""
    iy, _ = keep_cells(sem, POSE, min_area=min_area, opening=opening)
    return int(len(iy))


def main() -> int:
    print("=" * 78)
    print(" 作业 4：距离门、面积门、开运算——三道闸门各拦什么")
    print("=" * 78)
    print()
    print(f" 位姿 {POSE}；距离门 [{MIN_DETECT_RANGE}, {DETECT_RANGE}] m；"
          f"面积门 {MIN_AREA_PX} px；开运算 3×3")
    print()

    try:
        rows = []
        for name, xy in CASES:
            sem = overlay_chairs(np.zeros((BEV_PX, BEV_PX), np.uint8), POSE, [Chair(*xy)])
            n_px = int((sem != 0).sum())
            rows.append((name, n_px, count_cells(sem), count_cells(sem, opening=False),
                         count_cells(sem, min_area=1)))

        # 第九个像素的误检块：3×3 的实心小块，没有边缘可以让开运算啃
        blob = np.zeros((BEV_PX, BEV_PX), np.uint8)
        blob[16:19, 47:50] = SEM_FURNITURE
        rows.append(("9 px 误检块", int((blob != 0).sum()), count_cells(blob),
                     count_cells(blob, opening=False), count_cells(blob, min_area=1)))

        print(f"   {'场景':<14}{'渲染 px':>8}{'保留格':>8}{'不开运算':>10}{'面积门关掉':>12}")
        print("   " + "-" * 56)
        for name, n_px, n_keep, n_noopen, n_area1 in rows:
            print(f"   {name:<14}{n_px:>8}{n_keep:>8}{n_noopen:>10}{n_area1:>12}")
        print()

        # ---- 3.2 与官方实现逐行对照 ----
        print(" 和官方 sem_to_cells 对照（同一个语义图、同一个位姿）")
        print(f"   {'场景':<14}{'本作业':>8}{'官方':>8}{'一致':>8}")
        print("   " + "-" * 40)
        agree = 0
        for (name, xy), row in zip(CASES, rows):
            sem = overlay_chairs(np.zeros((BEV_PX, BEV_PX), np.uint8), POSE, [Chair(*xy)])
            n_off = int(len(sem_to_cells(sem, POSE)[0]))
            n_me = row[2]
            same = n_off == n_me
            agree += same
            print(f"   {name:<14}{n_me:>8}{n_off:>8}{'是' if same else '否':>8}")
        print(f"   {agree}/{len(CASES)} 行一致")
        print()

        n_px_4m = rows[3][1]
        n_px_32 = rows[4][1]
        n_keep_03 = rows[0][2]
        n_keep_04 = rows[1][2]
        n_keep_2m = rows[2][2]
        n_keep_4m = rows[3][2]
        n_keep_32 = rows[4][2]
        n_blob = rows[5][2]
        n_blob_area1 = rows[5][4]
        n_noopen_2m = rows[2][3]
        ok = (n_keep_03 == 0
              and 1 <= n_keep_04 <= 12
              and n_keep_2m == CELLS_AT_2M
              and n_keep_4m == 0 and n_px_4m == 0
              and n_keep_32 == 0 and n_px_32 > 0
              and n_blob == 0 and n_blob_area1 > 0
              and agree == len(CASES))
        print(" SELF CHECK（答案写在这里，别只写「是」）")
        print(f"  1. 为什么 0.3 m 是 0 格、0.4 m 是 {n_keep_04} 格？门是逐像素筛的："
              f"椅子半径 0.2 m，0.3 m 那把最远才 0.5 m < {MIN_DETECT_RANGE}，整块落在门内；"
              f"0.4 m 那把外沿到 0.6 m，只有 {n_keep_04} 个边缘像素越过门槛。"
              f"「一把椅子要么全进要么全不进」是错的直觉。")
        print(f"  2. 「4.0 m → {n_keep_4m} 格」能证明 max_range 有效吗？不能："
              f"它在 3 m 视场外，相机里只有 {n_px_4m} 个像素——0 格是「没看见」，"
              f"不是「看见了被门挡」。真正能证明的是 3.2 m 斜前方那行："
              f"渲染出 {n_px_32} px、保留 {n_keep_32} 格。"
              f"验收第 10 项用的是正前方 4.0 m，同一个坑。")
        print(f"  3. 三道闸门各管什么？开运算把 2.0 m 的椅子从 {n_noopen_2m} 格啃到 "
              f"{n_keep_2m} 格（啃掉贴边的 {n_noopen_2m - n_keep_2m} 个稀疏边缘）；"
              f"面积门把 9 px 的误检块从 {n_blob_area1} 格拦成 {n_blob} 格；"
              f"距离门管「太近看不见、太远不值得信」。少一道，就漏一类幻影。")
        print()
        print(f" [{'PASS' if ok else 'FAIL'}] 判据：0.3 m → 0 格（{n_keep_03}）；"
              f"0.4 m → 1..12 格（{n_keep_04}）；2.0 m → {CELLS_AT_2M} 格（{n_keep_2m}）；"
              f"4.0 m → 0 格且渲染 0 px（{n_keep_4m}/{n_px_4m}）；"
              f"3.2 m 斜 → 0 格且渲染 >0 px（{n_keep_32}/{n_px_32}）；"
              f"9 px 块 → 0 格（关面积门 {n_blob_area1} 格）；"
              f"官方对照 {agree}/{len(CASES)}")
        return 0 if ok else 1

    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        print(" 提示：先写不通开运算的版本（mask → label → 面积 → 世界 → 距离 → floor），"
              "跑出 2.0 m = 36 格再回来看开运算为什么又少了 8 格。")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
