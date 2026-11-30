"""
============================================================================
阶段 2 · 作业 4：把世界坐标点塞进 96×96 的 BEV 图 —— 行是前方、列是左侧
============================================================================

目标
----
``camera.bev_axes`` 用两行公式造出了整张俯视网格：``fwd = (48-(r+0.5))*res``、
``right = ((c+0.5)-48)*res``。这道题要你写**反方向**的映射：给一个世界坐标点
``(x, y)`` 和车位姿，算出它落在哪一行哪一列；再用 ``bev_axes`` 把那个像素的
中心点变回世界坐标，看能不能回到原处（判据 0.5 像素）。

原理
----
    1) 世界 -> 车体系（只旋转、不平移，因为 BEV 图跟着车走）：

        fwd   =  cos(th)*(x-x0) + sin(th)*(y-y0)
        right =  sin(th)*(x-x0) - cos(th)*(y-y0)

       第二行是 ``sin*dx - cos*dy``，**不是**教科书旋转矩阵的 ``-sin*dx + cos*dy``。
       差别就是左右镜像：照抄旋转矩阵，往返自测会全过（两个错互相抵消），
       但和 ``camera.render_semantic`` 差一个镜像，障碍会画到车的另一边。

    2) 车体系 -> 像素（注意手性：fwd 是前方，而图像行号向下增大，所以「前方」
       对应**较小**的行号；left 对应**较小**的列号，即 right 越小列越小）：

        row = 48 - fwd   / res - 0.5
        col = 48 + right / res - 0.5

       ``-0.5`` 是因为像素 r 的中心在 ``r+0.5`` 处（``bev_axes`` 里的 (r+0.5)）。
       取整用 ``floor(row + 0.5)``，等价于「取最近的像素中心」。

    3) 落在外面的点返回 ``None``：BEV 只有 6 m × 6 m，超出视场的点不该被
       硬塞到边上 —— 塞边会让策略以为旁边有东西。

运行
----
    python stage2_perception/homework/hw4_bev_projection.py

产出
----
    终端：关键像素（第 0 行/第 0 列）对应的世界距离；四个方向的行列号；500 个
    随机点的往返误差（像素）；单个障碍格渲染后点亮了哪几个像素、预测的那个在
    不在里面；判据与结论
============================================================================
"""
from __future__ import annotations

import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]   # homework 是两级
sys.path.insert(0, str(ROOT))

import numpy as np

from stage0_env.config import BEV_PX, BEV_RES, GRID_RES, MAP_SIZE, SEM_EMPTY, SEM_WALL
from stage1_maps.grid import GridMap
from stage1_maps.mapgen import make_map
from stage2_perception import camera

#: 地图种子：test 区的 2100，和验收脚本同一张图。
SEED = 2100
DIFFICULTY = "medium"
#: 随机点个数与种子。
N_POINTS = 500
RNG_SEED = 4
#: 判据：每个轴上的误差不超过半个像素（「落进同一个格子」的定义）。
TOL_PX = 0.5


def world_to_body(
    x: float, y: float, pose: tuple[float, float, float]
) -> tuple[float, float]:
    """世界点 -> 车体系 ``(fwd, right)``（米，前为正、右为正）。

    步骤提示：先 ``dx = x - x0``、``dy = y - y0``，再算
    ``fwd = cos*dx + sin*dy`` 与 ``right = sin*dx - cos*dy``。
    **别照抄**旋转矩阵里的 ``-sin*dx + cos*dy``：那是左右镜像版，往返自测能过，
    和相机却是反的（见模块开头的原理 1）。
    """
    raise NotImplementedError("请先实现 world_to_body()")


def body_to_pixel(
    fwd: float, right: float, px: int = BEV_PX, res: float = BEV_RES
) -> tuple[int, int] | None:
    """车体系 -> ``(row, col)``；超出 96×96 视场返回 ``None``。

    步骤提示：
        ``row = px/2 - fwd/res - 0.5``、``col = px/2 + right/res - 0.5``，
        然后 ``int(math.floor(row + 0.5))``。最后检查 0 <= r < px 且 0 <= c < px，
        越界就返回 None —— 不要 ``np.clip``，那会把「看不见」伪装成「在边上」。
    """
    raise NotImplementedError("请先实现 body_to_pixel()")


def pixel_center_world(
    row: int, col: int, pose: tuple[float, float, float]
) -> tuple[float, float]:
    """``(row, col)`` 的像素中心对应的世界坐标（给定的辅助函数）。

    它直接查 ``camera.bev_axes`` 的网格，是「官方解析公式」那一边的答案：
    用它把像素变回世界，再和原始点比，才知道我们的投影对不对。
    """
    fwd_grid, right_grid = camera.bev_axes()
    fwd = float(fwd_grid[row, col])
    right = float(right_grid[row, col])
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return pose[0] + c * fwd + s * right, pose[1] + s * fwd - c * right


def main() -> int:
    print("=" * 78)
    print(" 作业 4：把世界坐标点塞进 96×96 的 BEV 图 —— 行是前方、列是左侧")
    print("=" * 78)
    try:
        spec = make_map(SEED, DIFFICULTY)
        pose = (float(spec.start[0]), float(spec.start[1]), float(spec.start_yaw))
        fwd_grid, right_grid = camera.bev_axes()
        print(f"  0. 地图 seed={SEED}，车在 ({pose[0]:.3f}, {pose[1]:.3f})，"
              f"航向 {pose[2]:+.4f} rad；BEV {BEV_PX}×{BEV_PX}、{BEV_RES * 100:.2f} cm/px")
        print(f"     第 0 行 fwd={fwd_grid[0, 0]:+.4f} m（车心正前）｜ "
              f"第 0 列 right={right_grid[0, 0]:+.4f} m（负 = 车左侧）")

        # ---- 1. 四个方向的人眼校验：点应该落在哪一行哪一列 ----
        print("  1. 车体系里 4 个点 -> 像素（1 m = 16 px，所以正前 1 m 在 48 行往上 16 行）")
        for name, (fwd, right) in (("正前 1.0 m", (1.0, 0.0)), ("左侧 1.0 m", (0.0, -1.0)),
                                   ("右侧 1.0 m", (0.0, 1.0)), ("正后 1.0 m", (-1.0, 0.0))):
            r, c = body_to_pixel(fwd, right)
            print(f"     {name:<10} -> 行 {r:3d}、列 {c:3d}")

        # ---- 2. 车体系随机点：投影 -> 反投影，误差按像素算 ----
        rng = np.random.default_rng(RNG_SEED)
        pts = rng.uniform(-2.9, 2.9, size=(N_POINTS, 2))       # (fwd, right)
        errs = np.full(N_POINTS, np.nan)
        n_out = 0
        for k in range(N_POINTS):
            fwd, right = float(pts[k, 0]), float(pts[k, 1])
            p = body_to_pixel(fwd, right)
            if p is None:
                n_out += 1
                continue
            wx, wy = pixel_center_world(p[0], p[1], pose)
            f2, r2 = world_to_body(wx, wy, pose)
            errs[k] = max(abs(f2 - fwd), abs(r2 - right)) / BEV_RES   # 每轴误差
        print(f"  2. {N_POINTS} 个随机点：视场内 {N_POINTS - n_out} 个、视场外 {n_out} 个；"
              f"每轴误差 最大 {np.nanmax(errs):.4f} px、平均 {np.nanmean(errs):.4f} px")

        # ---- 3. 用世界坐标再走一遍：随机世界点 -> 像素 -> 格心 ----
        x0, y0, th = pose
        wx = x0 + rng.uniform(-2.9, 2.9, N_POINTS)
        wy = y0 + rng.uniform(-2.9, 2.9, N_POINTS)
        px_err = np.full(N_POINTS, np.nan)
        diag = np.full(N_POINTS, np.nan)
        for k in range(N_POINTS):
            fwd, right = world_to_body(float(wx[k]), float(wy[k]), pose)
            p = body_to_pixel(fwd, right)
            if p is None:
                continue
            cx, cy = pixel_center_world(p[0], p[1], pose)
            f2, r2 = world_to_body(cx, cy, pose)
            px_err[k] = max(abs(f2 - fwd), abs(r2 - right)) / BEV_RES
            diag[k] = math.hypot(cx - float(wx[k]), cy - float(wy[k])) / BEV_RES
        print(f"  3. 世界点直投：每轴误差 最大 {np.nanmax(px_err):.4f} px、"
              f"平均 {np.nanmean(px_err):.4f} px；二维对角 最大 {np.nanmax(diag):.4f} px"
              f"（理论 √2/2 = 0.7071）")

        # ---- 4. 端到端：把一个障碍格渲染出来，看它点亮了哪些像素 ----
        # 位姿挪到地图正中，否则 6 m × 6 m 的视场会伸到画布外、被算成墙。
        pose = (MAP_SIZE / 2, MAP_SIZE / 2, 0.0)
        x0, y0, th = pose
        free = np.ones((int(round(MAP_SIZE / GRID_RES)),) * 2, dtype=bool)
        grid = GridMap.from_free(free, np.full(free.shape, SEM_EMPTY, dtype=np.uint8))
        gx, gy = x0 + 1.0, y0 - 0.3                            # 车正前 1.0 m、右侧 0.3 m
        icx, icy = grid.cell_of(gx, gy)
        grid.free[icy, icx] = False
        grid.kind[icy, icx] = SEM_WALL
        sem = camera.render_semantic(grid, pose, goal_zone=False)
        lit = [tuple(int(v) for v in p) for p in np.argwhere(sem == SEM_WALL)]
        cxw, cyw = grid.world_of(icx, icy)
        pred = body_to_pixel(*world_to_body(cxw, cyw, pose))
        print(f"  4. 障碍格 ({gx:.3f}, {gy:.3f}) 渲染后点亮 {len(lit)} 个像素 "
              f"{lit[:4]}；预测 {pred} 在不在里面：{pred in lit}")

        ok = (
            bool(np.isfinite(errs).any() and np.isfinite(px_err).any())
            and float(np.nanmax(errs)) <= TOL_PX + 1e-9
            and float(np.nanmax(px_err)) <= TOL_PX + 1e-9
            and pred in lit
        )
    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        print("  提示：先旋转出 fwd/right，再 row=48-fwd/res-0.5、col=48+right/res-0.5")
        return 1

    print("-" * 78)
    print(f"  判据：往返误差 ≤ {TOL_PX} px、世界点直投 ≤ {TOL_PX} px、预测像素确实被点亮")
    print("  结论：" + ("[PASS] 投影与 bev_axes 互相一致：行=前方、列=左侧"
                       if ok else "[FAIL] 有检查未通过"))
    print(" SELF CHECK（答案写在这里，别只写「是」）")
    print("  1. 为什么行号要「反着来」（前方是较小的行号）？照抄图像坐标会怎样？")
    print("  2. 投影误差的理论上限为什么是半个像素（3.1 cm）而不是更小？")
    print("  3. 越界点返回 None 与 np.clip 到边上，喂给策略后后果差在哪？")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
