"""
阶段 4 · 包入口。

这个包回答一个问题：**在已经知道整张地图的房间里，从 A 走到 B 的最短路线长什么样？**

它把「地图 → 一条可执行的折线」拆成四步，每一步都能单独验：

模块地图
--------
    astar.py    栅格 A*：膨胀 → 八邻接搜索 → 回溯 → 拉直

    1. ``inflation_mask``  把墙加厚一个车半径 + 5 cm 余量
                            → 之后的规划只需把机器人当成一个点
    2. ``astar_cells``     八邻接 + 八角距离启发式，出队即最优
    3. ``smooth_path``     视线可达就直连（string pulling），
                            212 个格点压到 4 个拐点
    4. ``plan``            对外的唯一入口：世界坐标进，世界坐标出

为什么 A* 值得单独成阶段
------------------------
它是整条流水线的**上限**：A* 走不通的地图，DWA 和 PPO 也走不通；
A* 走 9.48 m，PPO 走 11.2 m，那 1.7 m 就是学习方法要还的债。
第 10 阶段的评测会把「路径效率 = 实际路径 / A* 路径」当成核心指标之一。

三个反直觉的点（教程里会展开）
------------------------------
- **膨胀不是为了安全，是为了降维**：加厚之后碰撞判据从「圆与格子求交」
  变成「点是否在格子内」，每步省掉一次几何计算。
- **拉直后可能比 A* 的代价更短**：网格代价只对八邻接格序列最优，
  两个格心之间的欧氏直线可以穿过格角，所以 ``smoothed_length <= astar_cost``
  是正常的，验收里不能反过来断言。
- **平滑不检查「线段是否穿过膨胀区」就会出事**：``line_of_sight`` 必须用
  同一张膨胀掩码，而不是原始墙——否则车会贴着墙角画直线，画得出来、开不过去。

实测（RTX 4060 Laptop 的 CPU，单线程）::

    P50 11.7 ms / P95 50.6 ms / 最坏 61.5 ms（45 张 20 m × 20 m 地图）
    Dijkstra 同图 340–430 ms —— A* 的价值就是「同样的最短路，快一个量级」

最小用法::

    from stage1_maps.mapgen import make_map
    from stage4_astar import plan, smooth_path

    spec = make_map(2000, "easy")
    result = plan(spec.grid, spec.start, spec.goal)
    waypoints = smooth_path(result.path, spec.grid)
"""
from __future__ import annotations

from stage4_astar.astar import (
    MAX_EXPAND,
    PLANNING_MARGIN,
    AStarResult,
    astar_cells,
    cell_of_xy,
    inflation_mask,
    line_of_sight,
    octile,
    path_length,
    path_metrics,
    plan,
    smooth_path,
    turning_angles,
    xy_of_cell,
)

__all__ = [
    "MAX_EXPAND",
    "PLANNING_MARGIN",
    "AStarResult",
    "astar_cells",
    "cell_of_xy",
    "inflation_mask",
    "line_of_sight",
    "octile",
    "path_length",
    "path_metrics",
    "plan",
    "smooth_path",
    "turning_angles",
    "xy_of_cell",
]
