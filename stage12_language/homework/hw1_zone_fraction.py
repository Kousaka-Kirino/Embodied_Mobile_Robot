"""
============================================================================
阶段 12 · 作业 1：象限可通行占比与空区判定（★☆☆）
============================================================================

目标
----
`stage12_language/zones.py` 里有一行 `fraction = n_free / max(1, block.size)`，
看着平淡，却是整个阶段 12 唯一一个「决定某个房间还能不能当目标」的判据。
这道题把它拆成四个小函数写一遍，再拿 `outputs/stage12_demo.json` 的四个占比对账：

1. 从净空图 `grid.dist` 造可通行掩码；
2. 按 2×2 切四块，顺序固定：左上、右上、左下、右下；
3. 逐块数可通行格、算占比；
4. 占比低于 0.03 判「空区」，空区不能出现在语言目标里。

原理
----
    traversable[iy, ix] = dist[iy, ix] ≥ ROBOT_RADIUS
    fraction(q)         = Σ traversable[q] / |q|
    empty(q)            = fraction(q) < MIN_ZONE_FRACTION  或  n_free(q) = 0

    |q|   = 200 × 200 = 40000 格
    0.03 × 40000 = 1200 格 = 1200 × (0.05 m)² = 3.00 m²

    注意分母是「这一块的格数」40000，不是全图 160000 —— 四块占比不能相加。

运行
----
    python stage12_language/homework/hw1_zone_fraction.py

产出
----
    终端 1) 地图与掩码的基本信息
         2) 四块各一行：格数 / 可通行格数 / 占比 / 是否空区
         3) 「封死书房」的对照一行
         4) 三行 SELF CHECK + 一行 [PASS]/[FAIL]；没实现时退出码 1
============================================================================
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]  # homework 是两级
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from stage0_env.config import GRID_RES, LINE_WIDTH, ROBOT_RADIUS
from stage1_maps.grid import GridMap
from stage1_maps.mapgen import make_map
from stage12_language.zones import MIN_ZONE_FRACTION, ZONE_SPECS

# ==== 1. 常量 ====

#: 与 verify_stage12.py、demo.py 用同一张图 —— 数字才能和 stage12_demo.json 对上
SEED = 2001
DIFFICULTY = "easy"
STYLE = "rooms"

#: 对照实验：把这一块整块设成不可通行，看它会不会被判成空区
BLOCKED_ZONE = "书房"

#: stage12_demo.json 里四块的 fraction，顺序与 ZONE_SPECS 相同
EXPECTED_FRACTIONS: tuple[float, ...] = (0.8726, 0.8491, 0.8470, 0.8486)

#: 象限名，顺序即 ZONE_SPECS 的顺序
ZONE_NAMES: tuple[str, ...] = tuple(spec[0] for spec in ZONE_SPECS)


# ==== 2. 待实现 ====


def traversable_mask(grid: GridMap) -> np.ndarray:
    """可通行掩码：净空 ≥ 车半径的格记 True，形状 ``(ny, nx)``。

    别直接用 ``grid.free`` —— 那是「不是墙也不是家具」，没有算车宽。
    想验证差别，把同一个式子里的 ``grid.dist >= ROBOT_RADIUS`` 换成
    ``grid.free``，四块占比会从 87% 附近变成 93% 附近。
    """
    raise NotImplementedError("请先实现 traversable_mask()")


def quadrant_bounds(grid: GridMap) -> list[tuple[int, int, int, int]]:
    """四块的格坐标范围 ``(x0, y0, x1, y1)``，左闭右开。

    顺序必须与 ``ZONE_SPECS`` 一致：左上、右上、左下、右下。
    400×400 的图切出来正好是 ``(0,200,200,400)``、``(200,200,400,400)``、
    ``(0,0,200,200)``、``(200,0,400,200)``。
    """
    raise NotImplementedError("请先实现 quadrant_bounds()")


def zone_fraction(
    mask: np.ndarray, bounds: tuple[int, int, int, int]
) -> tuple[int, int, float]:
    """返回 ``(可通行格数, 总格数, 占比)``；总格数为 0 时占比记 0.0。

    ``mask`` 按 ``[iy, ix]`` 索引，所以切片是 ``mask[y0:y1, x0:x1]``。
    """
    raise NotImplementedError("请先实现 zone_fraction()")


def is_empty_zone(
    fraction: float, n_free: int, *, threshold: float = MIN_ZONE_FRACTION
) -> bool:
    """空区判定：占比低于阈值，**或者**一格可通行都没有。

    两个条件都要写：分母为 0 时占比会退化成 0.0，但「没有格」和「有格但全
    是墙」在日志里应该分得开。
    """
    raise NotImplementedError("请先实现 is_empty_zone()")


# ==== 3. 主流程 ====


def main() -> int:
    print("=" * LINE_WIDTH)
    print(" 作业 1：象限可通行占比与空区判定")
    print("=" * LINE_WIDTH)
    spec = make_map(SEED, DIFFICULTY, STYLE)
    grid = spec.grid
    try:
        mask = traversable_mask(grid)
        bounds = quadrant_bounds(grid)

        print(
            f"\n 地图 #{SEED}（{DIFFICULTY} / {STYLE}）："
            f"{grid.nx} × {grid.ny} 格，格距 {GRID_RES} m，车半径 {ROBOT_RADIUS} m"
        )
        print(
            f" 掩码：净空 ≥ {ROBOT_RADIUS} m 记 True，"
            f"全图 {int(mask.sum())} / {mask.size} 格可通行"
        )
        print(f" 空区判据：占比 < {MIN_ZONE_FRACTION:.2f} 或可通行格 = 0\n")

        rows: list[tuple[str, int, int, float, bool]] = []
        for name, (x0, y0, x1, y1) in zip(ZONE_NAMES, bounds):
            n_free, total, frac = zone_fraction(mask, (x0, y0, x1, y1))
            empty = is_empty_zone(frac, n_free)
            rows.append((name, n_free, total, frac, empty))
            print(
                f" {name}  格 x[{x0:>2}, {x1:>2}) × y[{y0:>2}, {y1:>2})"
                f"  {total:>5} 格  可通行 {n_free:>5} 格"
                f"  占比 {frac * 100:>5.2f}%  空区：{'是' if empty else '否'}"
            )

        # 对照：把「书房」整块设成不可通行，模拟这间房被封死
        blocked = mask.copy()
        bi = ZONE_NAMES.index(BLOCKED_ZONE)
        bx0, by0, bx1, by1 = bounds[bi]
        blocked[by0:by1, bx0:bx1] = False
        n_free_b, total_b, frac_b = zone_fraction(blocked, (bx0, by0, bx1, by1))

        print(f"\n 对照：把「{BLOCKED_ZONE}」整块设成不可通行（模拟这间房被封死）")
        print(
            f" {BLOCKED_ZONE}  {total_b:>5} 格  可通行 {n_free_b:>5} 格"
            f"  占比 {frac_b * 100:>5.2f}%"
            f"  空区：{'是' if is_empty_zone(frac_b, n_free_b) else '否'}"
        )

        sum_free = sum(row[1] for row in rows)
        sum_cells = sum(row[2] for row in rows)
        print("\n  SELF CHECK（答案写在这里，别只写「是」）")
        print("  " + "-" * 74)
        print(
            f"  1) 四块可通行格合计 {sum_free} / {sum_cells} = "
            f"{sum_free / sum_cells * 100:.2f}%，而地图自带的 free_fraction = "
            f"{grid.free_fraction * 100:.2f}%。这两个数差在哪？"
        )
        print(
            f"  2) {MIN_ZONE_FRACTION:.2f} × {sum_cells // 4} 格 = "
            f"{MIN_ZONE_FRACTION * (sum_cells // 4):.0f} 格 = "
            f"{MIN_ZONE_FRACTION * (sum_cells // 4) * GRID_RES ** 2:.2f} m²。"
            f"为什么阈值不是 0.00？"
        )
        print(
            f"  3) 封死「{BLOCKED_ZONE}」后占比 {frac_b * 100:.2f}%，判成空区。"
            f"反过来：占比 87% 的「厨房」就一定当得了目标吗？"
        )

        got = [row[3] for row in rows]
        frac_ok = all(abs(g - e) < 5e-5 for g, e in zip(got, EXPECTED_FRACTIONS))
        no_empty = not any(row[4] for row in rows)
        block_empty = is_empty_zone(frac_b, n_free_b) and abs(frac_b) < 1e-12
        ok = frac_ok and no_empty and block_empty
        print(
            f"\n  [{'PASS' if ok else 'FAIL'}] 判据：四块占比与 stage12_demo.json 一致"
            f"（误差 < 5e-5）、未封死时无空区、封死后「{BLOCKED_ZONE}」占比 0.0000 且判空区"
        )
        return 0 if ok else 1
    except NotImplementedError as exc:  # 唯一允许的 try/except
        print(f"\n 还没做完：{exc}")
        print(" 提示：四个函数在 stage12_language/zones.py 里都有现成写法，")
        print("       `zone_map()` 那 20 行就是答案；分母是这一块的格数，不是全图。")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
