"""
============================================================================
阶段 1 · 作业 5：四档难度的统计画像，以及「单调性」该怎么判
============================================================================
目标
----
``DIFFICULTY`` 里四档参数只差三个数：房间数、通道宽度、家具数。但「难度」
不能靠参数表宣布，得靠**生成出来的地图**自己证明：

    easy 比 medium 好走，medium 比 hard 好走 —— 用数字说话。

这道题要你把四档各 50 张图扫一遍，算出一张统计表，然后写一个只认数字
不认嘴的单调性判定。

原理
----
    指标都从 ``grid`` 上直接量，不依赖任何额外标注：

        自由格比例      = free.sum() / free.size
        可通行比例(r)   = mean(traversable(r))
        可通行比例(r+5) = mean(traversable(r + 0.05))
        起终点净空      = mean((clearance(start) + clearance(goal)) / 2)
        场地最大净空    = mean(dist.max())          （最空旷处能站多远）

    「单调」的定义（容易踩的坑）：

        easy > medium > hard   或   easy < medium < hard

    两个方向都算单调，但**必须连带方向一起报**。只报「单调 = True」而不
    报方向，等于什么都没说：「家具数递增」和「可通行面积递减」都是难度
    递增，可指标本身的方向是相反的。

运行
----
    python stage1_maps/homework/hw5_difficulty_stats.py

产出
----
    终端：四档 × 50 张的统计表、5 个指标的单调性判定、需要额外解释的两行
============================================================================
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]   # homework 是两级
sys.path.insert(0, str(ROOT))

import numpy as np

from stage0_env.config import BENCHMARK, DIFFICULTIES, ROBOT_RADIUS
from stage1_maps.grid import GridMap
from stage1_maps.mapgen import CLEARANCE_MARGIN, MapSpec, get_maps

#: 每档取 50 张。用 BENCHMARK 里登记好的起始种子，别自己另起一套 ——
#: 否则和 verify 报的数字对不上，也没法和别人复现同一批图。
N_MAPS = 50
#: 判单调时只看这三档。dynamic 的几何和 medium 一样（只多了行人），
#: 把它混进来会把「几何难度」和「动态难度」两个概念搅在一起。
ORDER: tuple[str, ...] = ("easy", "medium", "hard")


def stats_of(specs: list[MapSpec]) -> dict[str, float]:
    """对一批同名难度地图算指标，返回 ``{指标名: 数值}``。

    步骤提示：
        1. 累加用 Python float 或 np.float64 都行，最后除以 ``len(specs)``。
        2. ``traversable`` 返回 bool 掩码，比例就是 ``.sum() / .size``。
        3. 净空用 ``grid.clearance(x, y)``（内部会查 dist，越界返 0）。
        4. 别忘了 ``grid.dist`` 第一次访问要算 5 ms，50 张图 = 0.25 s，正常。

    自检：一张完全空旷的图，可通行比例应该是 100%，最大净空 = 到外墙的距离。
    """
    raise NotImplementedError("请先实现 stats_of()")


def monotonic(
    table: dict[str, dict[str, float]], key: str
) -> tuple[bool, str]:
    """检查 ``ORDER`` 三档在 ``key`` 上是否严格单调，并报出方向。

    步骤提示：
        1. 取值 ``v = [table[d][key] for d in ORDER]``。
        2. 严格递增：``all(a < b ...)``；严格递减：``all(a > b ...)``。
        3. 返回 ``(True, "递增")`` / ``(True, "递减")`` / ``(False, "非单调")``。
        4. 不要用「相邻差都同号且非零」之外的花招 —— 相等也算非单调，
           因为相等说明这个指标分不出难度。

    自检：``[89.2, 87.4, 86.0]`` -> ``(True, "递减")``；``[1, 1, 2]`` -> ``(False, "非单调")``。
    """
    raise NotImplementedError("请先实现 monotonic()")


def main() -> int:
    print("=" * 78)
    print(" 作业 5：四档难度的统计画像，以及「单调性」该怎么判")
    print("=" * 78)
    try:
        table: dict[str, dict[str, float]] = {}
        for difficulty in DIFFICULTIES:
            start = BENCHMARK[f"{difficulty}{N_MAPS}"]["start"]
            specs = get_maps(difficulty, N_MAPS, ROOT, start_seed=start)
            table[difficulty] = stats_of(specs)
            print(f"  {difficulty:<8} 读入 {len(specs)} 张（种子 {start}.."
                  f"{start + N_MAPS - 1}）")

        print("\n  难度      自由格%   可通行(r)%  可通行(r+5)%  起终点净空  最大净空  "
              "家具数  起终点m")
        for difficulty in DIFFICULTIES:
            s = table[difficulty]
            print(f"  {difficulty:<8}{s['free_pct']:9.1f}{s['trav_pct']:12.1f}"
                  f"{s['trav_margin_pct']:14.1f}{s['sg_clear']:12.3f}"
                  f"{s['max_clear']:10.3f}{s['n_furniture']:9.1f}{s['sg_dist']:9.2f}")

        print("\n  单调性（只看 easy -> medium -> hard，相等也算非单调）")
        print("  指标               判定      方向    三个值")
        ok_all = True
        for key, label, strict in (
            ("free_pct", "自由格比例", True),
            ("trav_pct", "可通行(r)", True),
            ("trav_margin_pct", "可通行(r+5cm)", True),
            ("max_clear", "场地最大净空", True),
            ("n_furniture", "家具数", True),
            ("sg_clear", "起终点净空", False),
            ("sg_dist", "起终点距离", False),
        ):
            ok, direction = monotonic(table, key)
            if strict:
                ok_all = ok_all and ok
                tag = "[PASS]" if ok else "[FAIL]"
            else:
                # 只观测：这两条不是「几何拥挤度」，判据不认它们（见下方说明）
                tag = "[OK]" if ok else "[XX]"
                tag += " 仅观测"
            vals = ", ".join(f"{table[d][key]:.2f}" for d in ORDER)
            print(f"  {label:<16}{tag:<12}{direction:>8}    {vals}")

        print("  说明：标「仅观测」的两行不是 bug，它们是「这个指标不能当难度用」的证据：")
        print("    - 起终点净空被 0.60 m 的下界截断，均值只会贴着下界来回跳；")
        print("    - 起终点距离由房间几何决定（hard 是 3×3 房间，远角更多），而「离得远」")
        print("      在导航里等于更宽松 —— 它的方向与「更难」相反，所以只能观测不能判定。")

        print(f"\n  判据：5 个拥挤度指标在 easy/medium/hard 上全部严格单调 ｜ "
              f"{'[PASS]' if ok_all else '[FAIL]'}")
        if not ok_all:
            return 1
    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        print("  提示：stats_of 里遍历 specs；monotonic 别把「递增」写死成一个方向")
        return 1

    print("-" * 78)
    print(" SELF CHECK（答案写在这里，别只写「是」）")
    print("  1. 自由格比例和可通行(r+5cm) 的档间落差哪个更大？多出来的落差算在墙上还是通道上？")
    print("  2. 为什么 dynamic 不该混进单调性判定？它的几何和哪一档一样？")
    print("  3. 如果某个指标「递减」，能说「hard 更简单」吗？该怎么说才对？")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
