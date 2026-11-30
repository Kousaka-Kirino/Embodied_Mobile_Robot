# 阶段 4：把 16 万个格子压成 4 个拐点 —— A* 中位 13.9 ms 找到 8.62 m 的最短路

> 前置：阶段 0（常量与尺子）、阶段 1（`GridMap` 与 Dijkstra）｜本阶段产物：`stage4_astar/`，一条可通行的折线 + 16 项验收 + 2 张图｜预计时间：读 90 分钟，跑 40 分钟；作业另计 4–6 小时

阶段 1 已经能在地图上找最短路了，用的是 Dijkstra。它有一个让人不舒服的地方：为了证明「到终点最短」，它把「到所有格子最短」都算了一遍。400×400 的图上有 16 万个格子，Dijkstra 要 340–430 ms；A* 只要 13.9 ms（中位数），算出来的代价和 Dijkstra 完全一样——最大差 1.07e-14 m，是浮点加法的最后一位。

这一阶段就干一件事：**把「地图 + 起终点」变成「一条机器人真能开过去的折线」**。折线要短、要合法、要能让下游的速度控制器跟得住。

## 学完这一阶段你会做到

- 说清楚「膨胀」到底解决什么问题，以及为什么它能把「圆与格子求交」降维成「点是否在格子里」。
- 手推八邻接网格上的 octile 启发式，并解释它为什么可采纳、一致，因而「出队即最优」。
- 读懂 `astar_cells()` 的每一行，包括补边、展平下标、对角双查、FIFO tie 这些为性能与可复现性做的设计。
- 用 `line_of_sight` + 贪心把 212 个路径点拉成 4 个拐点，并把转角总和从 980° 压到 68°。
- 面对「起点在墙里」「终点不可达」「起终点同格」三种边界情况，知道代码该返回什么而不是抛异常。
- 用 ECDF 而不是直方图回答「我们的 p95 够不够快」，并说清 13.9 / 63.3 / 68.5 ms 三个数与 50/100 ms 两条预算线的关系。
- 给加权 A* 的 w 一个工程解释：用 60% 的展开换 4.2% 的路径长度，什么时候划算、什么时候不划算。

**预计时间**：正文 90 分钟（§2 的六个概念各 10 分钟，§3 逐行 25 分钟，§5 验收 15 分钟），跑验收与看图 40 分钟。作业 4–6 小时，建议先做 hw1 和 hw3。

## 0. 先看清楚我们在哪儿

整条流水线是「地图 → 路径 → 速度 → 轮速」。A* 在第二段，它只负责「走哪条路」，不负责「怎么开过去」。

```text
 stage0 常量/时钟        stage1 地图              stage4 A*               stage5 DWA          stage2/3 仿真
┌────────────────┐   ┌────────────────┐   ┌────────────────┐   ┌────────────────┐   ┌────────────────┐
│ config.py      │   │ GridMap        │   │ 膨胀掩码        │   │ 参考折线        │   │ 轮速 → 位姿     │
│ ROBOT_RADIUS   │──▶│ 400×400×0.05 m │──▶│ A* 八邻接       │──▶│ 局部避障        │──▶│ 碰撞 / 到达     │
│ GRID_RES       │   │ dist 距离场     │   │ string pulling │   │ 速度指令        │   │ 指标 / 失败分类  │
└────────────────┘   └────────────────┘   └────────────────┘   └────────────────┘   └────────────────┘
                                                  ▲
                                           本阶段只做这一块
```

把 A* 放进整条链路看，它的输入输出非常窄：

| 输入 | 输出 | 谁给它 | 谁用它 |
|---|---|---|---|
| `GridMap`（布尔栅格 + 距离场） | `AStarResult.path`（N×2 世界坐标） | 阶段 1 的 `make_map` | 阶段 5 的 DWA 跟踪 |
| 起点 / 终点（米） | `cost`（米）、`expanded`（格） | 评测脚本、episode 重置 | 评测、日志、调试 |
| 车半径 + 余量 | `reason`（失败原因或吸附说明） | `config.py` / `astar.py` | 失败分类统计 |

本阶段新增/改动的文件：

| 文件 | 作用 | 谁依赖它 |
|---|---|---|
| `stage4_astar/astar.py` | 膨胀、A*、拉直、度量，402 行 | `__init__.py`、验收、阶段 5 |
| `stage4_astar/__init__.py` | 再导出 14 个名字，给下游一个稳定入口 | 阶段 5、作业 |
| `stage4_astar/verify_stage4.py` | 16 项验收 + 2 张图 + 报告 | 你、CI |
| `stage4_astar/outputs/stage4_report.txt` | 最后一次验收的原文 | README 的 §5 |

现状：`astar.py`、`__init__.py`、`verify_stage4.py` 已完成；`stage5_dwa/` 还没有；本阶段的验收 16/16 通过，报告里有全部数字。

## 1. 为什么最朴素的做法不够

### 1.1 第一版：每个格子都当点，只看墙不看车宽

最直觉的写法是：把 400×400 的格子当成 16 万个图节点，可通行就建边，然后跑 BFS/Dijkstra。它能跑，但会撞墙——因为**它把机器人当成了一个没有大小的点**。

地图上的「自由格」定义是「格子中心不在障碍里」。机器人半径 0.22 m，格子边长 0.05 m。一条贴着墙走的路径，路径点本身全在自由格里，净空却可能只有半格（0.025 m）——车开过去，车体有一大半在墙里。

这类路径在可视化上尤其有欺骗性：线画得笔直漂亮，仿真一跑就 `collision`。想修，就得在搜索的每一步判断「这个格子能不能容纳一个半径 0.22 m 的圆」，也就是「圆与格子求交」。这个判断比「点是否在格子里」贵得多，而且要把几何塞进搜索内层循环——算法和几何搅在一起，既慢又难测。

### 1.2 第二版：Dijkstra 能出最短路，但太慢

阶段 1 的 `graph.dijkstra` 是正确的：八邻接、对角查两个正交邻居、代价按 1 和 √2 累加。它在 20 m×20 m 的地图上要 **340–430 ms**（45 张图，含 5 ms 的距离场）。

单张图 0.4 秒听起来还能忍，但评测不是一张图：

- 200 张地图跑一轮评测：`200 × 0.4 s ≈ 80 s`，而且这只是「规划」这一步，还没算仿真。
- 阶段 5 的 DWA 每次重规划如果都调 Dijkstra，控制循环直接超时（预算是 15 ms）。
- 调参时你希望 10 秒内看到 200 张图的结果，而不是泡一杯咖啡回来才跑完。

于是需求很明确：**同样最优，快一个数量级**。不是「近似最优」，是「代价必须和 Dijkstra 完全一致」——验收第 4 项就是拿 12 张图和 Dijkstra 逐张比，阈值 1e-9 m。

A* 正好满足：它和 Dijkstra 用同一套 g 值、同一套邻居、同一套代价，只把「按 g 出队」换成「按 g + h 出队」。h 是「到终点的估计」，只要它不高估，出队顺序变了，答案不变。

```text
Dijkstra：优先展开 g 最小的格子  → 像水波从起点漫开，漫到终点为止
A*      ：优先展开 g + h 最小的格子 → 像有一根指向终点的绳子，只朝那边漫
```

代价是：h 必须**可采纳**（不高估）。这就引出了 §2.2 的 octile。

## 2. 六个概念，每个都配一个数字

### 2.1 膨胀与降维：把车缩成一个点

**概念**：先对整张图做一次「障碍物向外扩 0.27 m」的变换，得到一张新的布尔掩码；之后规划器只在掩码上找「点能不能过」，完全不用知道车有多大。

**为什么**：车是一个半径 0.22 m 的圆。圆能放在某个位置，等价于「圆心到最近障碍的距离 ≥ 0.22 m」。再留 5 cm 余量（`PLANNING_MARGIN = 0.05`），判据变成「距离 ≥ 0.27 m」。这个判据只跟**格子**有关，跟「当前在搜索哪一步」无关，所以可以提前算一次、全图复用。

**代码怎么落地**：

```python
def inflation_mask(grid, radius=ROBOT_RADIUS, margin=PLANNING_MARGIN):
    """障碍物向外膨胀后的可通行掩码（[iy, ix]）。"""
    return grid.dist >= (radius + margin)
```

`grid.dist` 是阶段 1 就算好的距离场（`distance_transform_edt(free) * res`），单位米，障碍格为 0。整张 400×400 的距离场约 5 ms，只算一次；`inflation_mask` 只是一次数组比较，几十微秒。

**数字**：0.22 + 0.05 = 0.27 m = 5.4 格。验收第 1 项随机抽 200 个可通行格，全部满足 `dist ≥ 0.27`（违例 0）；同时检查「被挡住的格子里有没有其实够宽的」，也是 0 个。

这就是**降维**：碰撞判据从「圆与格子求交」（二维几何）变成「点是否在格子里」（一次布尔查表）。搜索内层循环里不再有任何几何。

### 2.2 八邻接与八角距离：让 h 既紧又合法

**概念**：每个格子有 8 个邻居，直走代价 1 格，斜走代价 √2 格。启发式用 **octile 距离**：

```text
h(dx, dy) = max(dx, dy) + (√2 − 1) · min(dx, dy)      （单位：格）
```

等价写法是 `(dx + dy) + (√2 − 2) · min(dx, dy)`，`astar.py` 用的是后者（少一次 `max`）。

**为什么**：在空地上，最短路就是「先斜着走 `min(dx,dy)` 步，再直着走 `|dx−dy|` 步」，总代价正好是 octile。所以它**恰好等于**空地真实剩余代价：既不高估（可采纳），又是所有可采纳启发式里最紧的。

对比另外两个常见选择：

| 启发式 | 公式 | 可采纳？ | 20 张图平均展开 | 代价 |
|---|---|---|---|---|
| 曼哈顿 | `dx + dy` | 否（高估斜走） | 2603 | 12.719 m（3 张更贵） |
| 欧氏 | `√(dx²+dy²)` | 是（但松） | 9901 | 12.696 m |
| 八角 | `max + (√2−1)·min` | 是（最紧） | 5711 | 12.696 m |

这三个数是作业 hw1 真跑出来的（20 张 easy/medium/hard 混合图）。欧氏比八角多展开 73.4%，代价一分不差——它把「可以斜着走」当成了「可以走任意角度」，低估了剩余代价，于是 f 变平，A* 退化成 Dijkstra。曼哈顿反过来，把斜走记成两步，高估了，A* 被「看起来更远」的方向骗着冲，展开最少但 3/20 张图走贵了（最多 0.234 m）。

**数字**：验收第 2、3 项用解析路径钉死代价的单位——水平 40 格 = 2.000000000000 m（与解析值差 8.88e-16），对角 20 格 = 1.414213562373 m，比「先横后竖」的 2.000 m 短 29.3%。八邻接不是「更花哨」，是「少绕 29.3% 的路」。

### 2.3 为什么 A* 出队即最优：可采纳 + 一致

**概念**：A* 每次从堆里弹出 f 最小的格子。第一次弹出终点时，它的 g 就是最优代价——前提是 h 满足两条性质。

- **可采纳（admissible）**：`h(n) ≤ 从 n 到终点的真实最优代价`。不高估，所以 f 不会把最优路径「藏」在后面。
- **一致（consistent）**：`h(n) ≤ c(n, n') + h(n')`，等价于「h 沿任何一条边最多下降一个边的代价」。一致 ⇒ 可采纳，并且保证每个点只需要展开一次。

**为什么**：假设第一次弹出终点 G 时，存在一条更便宜的路。那条路上一定有一个还没展开的格子 n，它的 f 不会大于那条路的代价（可采纳），于是它应该比 G 先出队——矛盾。一致则保证「一个格子第一次被弹出时，它的 g 已经是最终值」，所以 `closed` 一置位就可以永久跳过。

用 octile 验一下一致性：对角线移动时 `h` 下降 √2，边的代价也是 √2，取等；直走时 `h` 最多下降 1，边代价 1。所以一致成立。

**代码怎么落地**：`astar_cells` 里没有「找到终点后再检查有没有更优」的代码，只有一行 `if k == goal_k: break`——这一行之所以对，靠的就是上面两段证明。反过来说，如果你把 h 换成曼哈顿，这一行就错了，而代码不会报错，只会悄悄给你次优解。

**数字**：验收第 4 项，12 张图 A* 与 Dijkstra 的最大代价差 **1.07e-14 m**；第 5 项，相邻路径点的最大步长 **1.000 格**（直走 1、斜走 1.414，说明路径是标准的八邻接格序列）。

### 2.4 补一圈墙与整数索引：把 p95 从 121 ms 压到 63.3 ms

**概念**：把二维掩码四周补一圈「墙」，再展平成一维字节串。此后每个邻居就是「当前下标 + 一个固定整数」，循环里既没有越界判断，也没有 `divmod`。

**为什么**：A* 的内层循环是热路径。最朴素的写法每一步要做：

```text
jx, jy = ix + dx, iy + dy
if 0 <= jx < nx and 0 <= jy < ny:   # 越界判断
    if mask[jy, jx]:                 # 二维索引
        ...
```

补边之后：

```python
width = nx + 2
padded = np.zeros((ny + 2, width), dtype=bool)
padded[1:-1, 1:-1] = mask
flat = padded.ravel().tobytes()      # 一维字节串，标量访问 30 ns 级
```

邻居变成 `+1 / −1 / +width / −width / ±width±1`，越界自然落在补出来的墙上（值为 0，不可通行），不需要任何判断。

**性能优化三步**（本阶段真实走过的路）：

1. **g/parent/closed 用 numpy 数组**：每读一个元素都要构造一个 numpy 标量，约 150 ns。7000 个节点 × 8 邻居 × 5 次访问，按 150 ns/次 就是约 40 ms 的开销。p95 卡在 **121 ms**。
2. **换成 `list[float]` / `list[int]` / `bytearray`**：标量访问降到 30 ns 级；再把掩码转成 `bytes`。
3. **补一圈墙 + 固定整数增量 + 启发式内联**：省掉越界判断、`divmod` 和函数调用；最后才拿到 p50 **13.9 ms**、p95 **63.3 ms**。

**数字**：`_padded_deltas` 返回的八条增量里，对角项还带两个「正交邻居」的增量（`corner_a`、`corner_b`），用来拒绝斜穿墙角：

```python
if corner_a and (not flat[k + corner_a] or not flat[k + corner_b]):
    continue
```

这条检查和膨胀是**双保险**：膨胀已经把墙角填掉了，但补边后的整数索引让这条检查只花两次字节查表，便宜到没有理由不加。

### 2.5 string pulling：把 212 个点拉成 4 个点

**概念**：A* 输出的是逐格路径，相邻点只差 1 格。对跟踪器来说这是灾难：几百个点会让「最近点投影」在相邻段之间来回跳，速度指令跟着抖。拉直（string pulling）就是「从当前点尽量看向最远的、直线可达的点，连过去，中间全删」。

**为什么**：一条直线段上的 200 个中间点不提供任何新信息。真正重要的只有拐点——路径的几何形状由拐点决定。

**代码怎么落地**：

```python
def smooth_path(path, grid, *, radius=ROBOT_RADIUS, margin=PLANNING_MARGIN):
    if len(path) <= 2:
        return path.copy()
    mask = inflation_mask(grid, radius, margin)   # 注意：用膨胀后的掩码
    pts = [path[0]]
    i = 0
    n = len(path)
    while i < n - 1:
        j = n - 1                                  # 从最远处往回找
        while j > i + 1 and not line_of_sight(mask, tuple(path[i]), tuple(path[j]), grid.res):
            j -= 1
        pts.append(path[j])
        i = j
    return np.asarray(pts, dtype=np.float64)
```

`line_of_sight` 按 0.5 格步长采样，每个采样点 `floor(x/res)` 落格，全部可通行才算「看得见」。0.5 格是超覆盖采样：宁可多采一倍，也不要在斜线上漏掉一格墙。

**数字**：验收第 11–13 项，9 张图合计 212 点 → **4 点**（最多 376 → 9）；转角总和 980° → **68°**；长度 11.807 m → **11.295 m**；拉直后逐段采样全部可通行，路径点上最小净空 **0.300 m**（阈值 0.27 m）。

### 2.6 边界情况：不抛异常，返回一个能读的 reason

**概念**：规划器会被评测脚本、 episode 重置、随机地图反复调用。任何「意外」都不该让进程崩掉，而应该变成一个可统计的失败原因。

`plan()` 处理了六种情况：

| 情况 | 返回 | 实测 |
|---|---|---|
| 起点/终点在图外 | `_nearest_open` 找不到可吸附的格 → `success=False`，reason 为 `no_free_cell_near_start/goal` | —（`plan()` 不会把越界坐标传进 `astar_cells`，所以这一层看不到 `out_of_bounds`） |
| 起点/终点格不可通行，但 4 m 内有自由格 | 吸附到最近自由格，`reason` 里记 `; snapped_start(0,0)->(6, 6)` | 实际起点 (0.325, 0.325) |
| 终点被围死 | `success=False, reason="unreachable"` | 展开 4770 格后放弃 |
| 起终点同格 | `cost=0.000 m`，1 个点，展开 1 格 | 第 9 项 |
| 展开超过 40 万格 | `reason="expand_limit"` | 防止坏地图卡死评测 |
| 起终点真的连不上（地图被切成两块） | 与「被围死」同一路径：`unreachable` | 第 8 项 |

**为什么**：吸附是「静默修正」的反面——它必须留下痕迹。如果 `plan()` 悄悄把起点挪了 0.3 m 却不说，评测会把「起点被墙挡住」算成「规划成功」，统计就失真了。所以 `reason` 里既有失败原因，也有 `snapped_*` 说明，两者用 `; ` 拼起来。

**数字**：第 7 项，`reason='; snapped_start(0,0)->(6, 6)'`，实际起点 (0.325, 0.325)——正好是格 (6,6) 的格心；第 8 项，4770 格；第 9 项，0 m / 1 点 / 展开 1。

## 3. 完整求解流程逐行讲解

`plan()` 是这一阶段的主入口：世界坐标进，`AStarResult` 出。下面按执行顺序拆开。

### 3.1 计时、膨胀、世界 → 格

```python
t0 = time.perf_counter()
mask = inflation_mask(grid, radius, margin)
sx, sy = cell_of_xy(start_xy[0], start_xy[1], grid.res)
gx, gy = cell_of_xy(goal_xy[0], goal_xy[1], grid.res)
```

计时从第一行开始，所以 `elapsed_ms` 包含膨胀和距离场的摊销——验收的预算是端到端的，不能把准备工作藏到计时外面。

`cell_of_xy` 用 `floor(x / res)`，不是 `round`：世界坐标 0.325 m 属于第 6 格（0.30–0.35），用 `round` 会在边界上抖。

### 3.2 端点吸附：先找最近的自由格

```python
s = _nearest_open(mask, sx, sy)
if s is None:
    return AStarResult(False, reason="no_free_cell_near_start", ...)
if s != (sx, sy):
    notes.append(f"snapped_start({sx},{sy})->{s}")
    sx, sy = s
```

`_nearest_open` 从半径 1 开始逐圈扫，返回**距离最近**的自由格；`max_radius=80` 圈（4 m）还找不到就放弃。它只在失败路径上调用一次，所以用最朴素的写法就够，不需要 KD 树。

注意 `s != (sx, sy)` 判断的是「有没有挪动」，不是「原来那格可不可走」——如果起点本来就在自由格里，`_nearest_open` 第一行就返回原值，不会进 `notes`。

### 3.3 调 `astar_cells`

```python
cost, cells, expanded, reason = astar_cells(
    mask, (sx, sy), (gx, gy), grid.res, weight=weight, max_expand=max_expand
)
```

`astar_cells` 是纯格子层面的搜索，不知道世界坐标、不知道车半径。这个分层很重要：作业 hw3 可以拿任意布尔掩码直接和它对比，不需要构造 `GridMap`。

### 3.4 `astar_cells` 内部：从越界检查到主循环

```python
mask = np.asarray(mask, dtype=bool)
ny, nx = mask.shape
if not (0 <= sx < nx and ...):
    return math.inf, [], 0, "out_of_bounds"
if not mask[sy, sx] or not mask[gy, gx]:
    return math.inf, [], 0, "blocked_endpoint"

width = nx + 2
padded = np.zeros((ny + 2, width), dtype=bool)
padded[1:-1, 1:-1] = mask
n_cells = width * (ny + 2)
flat = padded.ravel().tobytes()
g: list[float] = [math.inf] * n_cells
parent: list[int] = [-1] * n_cells
closed = bytearray(n_cells)
deltas = _padded_deltas(width)

start_k = (sy + 1) * width + (sx + 1)
goal_k = (gy + 1) * width + (gx + 1)
g[start_k] = 0.0
h0 = octile(sx, sy, gx, gy) * res * weight
heap: list[tuple[float, int, int]] = [(h0, 0, start_k)]
tie = 1
```

四件事值得停一下：

1. **`flat` 是 bytes**，不是 numpy 数组。原因在 §2.4：标量访问快 5 倍。
2. **堆元素是三元组** `(f, tie, k)`。`tie` 是自增序号，f 相等时先进先出。没有它，Python 会去比较第三个字段 `k`，出队顺序变成「按格子编号」，同一张图两次运行结果虽然一致，但和「按插入顺序」的语义不同，展开数也会变。
3. **`g` 初始化为 `inf`**，不是 0。0 会让「没访问过的格子」看起来已经零代价。
4. **`start_k` 和 `goal_k` 都 +1**（补边偏移），回溯时要减回去。

主循环：

```python
while heap:
    f, _, k = heapq.heappop(heap)
    if closed[k]:
        continue
    closed[k] = 1
    expanded += 1
    if k == goal_k:
        break
    if expanded > max_expand:
        return inf, [], expanded, "expand_limit"

    gk = g[k]
    for delta, step, corner_a, corner_b in deltas:
        jk = k + delta
        if not flat[jk] or closed[jk]:
            continue
        if corner_a and (not flat[k + corner_a] or not flat[k + corner_b]):
            continue
        tentative = gk + step * res
        if tentative < g[jk]:
            g[jk] = tentative
            parent[jk] = k
            jx = jk % width - 1
            jy = jk // width - 1
            ax_ = jx - gx if jx >= gx else gx - jx
            ay_ = jy - gy if jy >= gy else gy - jy
            h = ((ax_ + ay_) + (sqrt2 - 2.0) * (ax_ if ax_ < ay_ else ay_)) * res * weight
            heapq.heappush(heap, (tentative + h, tie, jk))
            tie += 1
```

- `if closed[k]: continue` 必须在**出队时**判，不能在入队时判。入队时判会拒绝「后来才发现的更优路径」。
- `flat[jk]` 一次查表同时完成「越界 + 是不是墙」：补出来的那一圈全是 0。
- 对角项的 `corner_a/corner_b` 检查两个正交邻居，防止从两个墙角的缝隙斜穿。
- 启发式**内联**在这里，而不是调 `octile()`：`octile` 是 Python 函数，每次调用都要付一次函数调用的开销；7000 节点 × 8 邻居就是 5.6 万次，和整个搜索同一量级。
- `if tentative < g[jk]` 允许同一格子被多次压堆；旧条目出队时靠 `closed` 跳过。

回溯：

```python
path: list[tuple[int, int]] = []
k = goal_k
while k != -1:
    path.append((k % width - 1, k // width - 1))
    k = parent[k]
path.reverse()
```

`% width - 1` 和 `// width - 1` 是补边的逆运算。这里每个路径点算一次，不在热循环里，所以 `divmod` 的代价无所谓。

### 3.5 格 → 世界，组装结果

```python
if cells:
    path = np.array([xy_of_cell(ix, iy, grid.res) for ix, iy in cells], dtype=np.float64)
else:
    path = np.zeros((0, 2))
return AStarResult(
    success=bool(cells),
    path=path,
    cost=cost,
    expanded=expanded,
    elapsed_ms=elapsed,
    reason="; ".join([reason, *notes]) if notes else reason,
    start_xy=(path[0, 0], path[0, 1]) if cells else start_xy,
    goal_xy=(path[-1, 0], path[-1, 1]) if cells else goal_xy,
)
```

`xy_of_cell` 取**格心**：`(ix + 0.5) * res`。所以断言「路径点全在膨胀后自由区」才有意义——格心的净空就是 `dist` 在该格的值，最小 0.950 m（第 6 项）。

`start_xy/goal_xy` 返回的是**实际**起终点（吸附后的），不是调用者传进来的。这一点在 `describe()` 里看不到，但在评测里很关键：如果起点被挪过，规划出的路径长度不是从原始起点算的。

### 3.6 拉直与度量

`plan()` 本身不拉直。拉直是单独的一步：

```python
res = plan(grid, start, goal)
if res.success:
    line = smooth_path(res.path, grid)
```

分开的理由：A* 的代价是「网格代价」，拉直后的长度是「欧氏折线长度」，两者不是同一个量，混在一个函数里会让「验收该断言哪个」变得含糊。这也是 §4.2 要讲的坑。

## 4. 三个反直觉的地方

### 4.1 膨胀不是为了「更安全」，是为了「降维」

第一反应：膨胀 = 把障碍物放大 = 更保守 = 更安全。这只说对了副产品。真正的目的是**换掉碰撞判据的维度**。

不做膨胀时，判断「车能不能在这个格子」需要问「半径 0.22 m 的圆与这个格子及邻格求交」，是连续几何；做了膨胀，判据变成「这个格子的 `dist ≥ 0.27`」，是**一次标量比较**。前者要进搜索内层循环，后者可以提前算成全图掩码。

所以膨胀买到的不是「5 cm 余量」，而是「搜索循环里没有任何几何」。这也是为什么 `inflation_mask` 只有一行：真正的计算在阶段 1 的距离场里，已经摊到建图时付掉了。

### 4.2 拉直之后，可能比 A* 的网格代价更短

这条最容易写错验收。A* 的 `cost` 是**八邻接格序列**的最优代价；拉直后的长度是**折线的欧氏长度**。网格只对「必须走在格心上、每步只能走 8 个方向」的路径最优，一旦允许任意角度的直线，长度可以更短。

一个纯算术的例子：从 (0,0) 到 (20,10) 格，空地。八邻接最优是「10 步斜 + 10 步直」，代价 `10√2 + 10 = 24.142` 格；两点直线是 `√(400+100) = 22.361` 格。**直线短 7.4%**，而这条直线完全合法——它经过的格子都在空地上。

实测也一样：验收第 12 项，9 张图的网格代价合计 11.807 m，拉直后 11.295 m，短 4.3%；作业 hw4 里 easy-2300 更明显，9.906 m → 9.210 m。所以验收**不能**写 `assert smoothed_length >= res.cost`——这条断言在真实地图上会失败，而且失败得理直气壮。

正确的断言是两条：① 拉直后的长度 ≤ 原始折线长度（三角不等式，必然成立）；② 拉直后的线段逐段采样仍然可通行（第 13 项）。

### 4.3 `line_of_sight` 必须用膨胀掩码，不能用原始墙

这条是前两条的必然推论，但特别容易忘。

`line_of_sight` 回答的是「车能不能沿这条直线开过去」。如果拿 `grid.free`（原始墙）判断，墙角那一格是自由的，直线「看起来能过」；但车有半径 0.22 m，实际开过去会蹭墙。画出来是一条漂亮的贴墙直线，仿真里是 `collision`。

用膨胀掩码判断，等价于「直线上的每个点，圆心放在那里都不碰」——这正是我们要的语义。代价是拉直后的路径会更「绕」一点，但那是真实可通行的绕。

**数字**：第 13 项，拉直后 9 张图逐段采样全部通过，路径点上最小净空 0.300 m。如果换成原始墙，按几何估这个数会掉到半格量级（0.025–0.05 m）——贴角直线经过的格心离墙就只有半格；肉眼几乎看不出来，仿真必撞。

## 5. 验收：16 项，全过

### 5.1 怎么跑

```powershell
$env:PYTHONIOENCODING='utf-8'; [Console]::OutputEncoding=[Text.Encoding]::UTF8
D:\Miniconda3\envs\emr\python.exe stage4_astar/verify_stage4.py
echo EXIT=$LASTEXITCODE
```

输出 16 行 `[PASS]`、一行合计、`EXIT=0`；同时写 `stage4_astar/outputs/stage4_report.txt` 和两张图（`stage4_paths.png`、`stage4_timing.png`）。

`verify_stage4.py` 的结构：

```text
verify_stage4.py
├── check_inflation()            1 项   膨胀掩码 = dist >= r + 余量
├── check_analytic_lengths()     2 项   水平 40 格 / 对角 20 格
├── check_matches_dijkstra()     1 项   12 张图 A* 代价 = Dijkstra
├── check_path_geometry()        2 项   相邻步长 / 路径点净空
├── check_edge_cases()           3 项   起点在墙里 / 不可达 / 同格
├── check_weighted()             1 项   w=1 vs w=3
├── check_smoothing()            3 项   点数 / 转角与长度 / 拉直后可通行
├── check_determinism()          1 项   两次跑结果逐点相同
├── check_timing()               2 项   P50 ≤ 50 ms / P95 ≤ 100 ms
└── make_figures()                      stage4_paths.png、stage4_timing.png
```

三个约定：**每项独立**（一项失败不影响后面的项）、**数字入报告**（不是只打印 PASS）、**失败计数决定退出码**（`n_fail == 0` 才 `return 0`）。

### 5.2 实测

| # | 检查项 | 判据 | 实测 |
|---|---|---|---|
| 1 | 膨胀掩码 = `dist >= r + 余量` | 200 个随机可通行格全部满足，且被挡格中没有「其实够宽」的 | 违例 0；被挡格中 0 个够宽 |
| 2 | 水平 40 格 = 解析 2.000 m | 差 ≤ 1e-9 m | 2.000000000000 m，差 8.88e-16 |
| 3 | 对角 20 格 = 解析 1.414 m | 差 ≤ 1e-9 m，且比折线短 | 1.414213562373 m，短 29.3% |
| 4 | 12 张图 A* 代价 = Dijkstra | 最大差 ≤ 1e-9 m | 1.07e-14 m |
| 5 | 相邻路径点只差 1 格 | 最大步长 ≤ 1.4143 格 | 1.000 格 |
| 6 | 路径点全在膨胀后自由区 | 最小净空 ≥ 0.27 m | 0.950 m |
| 7 | 起点在墙里 → 吸附并记 reason | `success=True` 且 reason 含 `snapped_start` | `'; snapped_start(0,0)->(6, 6)'`，实际起点 (0.325, 0.325) |
| 8 | 不可达 → `success=False` | reason 为 `unreachable`，不抛异常 | 展开 4770 格后放弃 |
| 9 | 起终点同格 → 0 m / 1 点 | cost=0、点数=1、展开=1 | cost=0.000 m，1 点，展开 1 |
| 10 | 加权 A*：展开更少、代价不更优 | w=3 展开明显少，代价略高 | w=1：8332 格 / 10.822 m；w=3：3320 格 / 11.278 m（多 4.2%，少展开 60%） |
| 11 | 点数至少降到 1/5 | 9 张图逐张检查 | 212 点 → 4 点（最多 376 → 9） |
| 12 | 转角总和下降且更短 | 两项都严格下降 | 980° → 68°；11.807 m → 11.295 m |
| 13 | 拉直后仍全程可通行 | 逐段采样全通过，净空 ≥ 0.27 m | 9 张图全通过；最小净空 0.300 m |
| 14 | 路径逐点相同 | 两次运行逐点相等 | 141 点 / 8.615433 m；展开 746 vs 746 |
| 15 | P50 ≤ 50 ms | 45 张图总体 P50 | easy 10.9/65.6；medium 30.0/61.3；hard 4.6/35.3；总体 **13.9 ms** |
| 16 | P95 ≤ 100 ms | 45 张图总体 P95 | **63.3 ms**，最坏 68.5 ms；Dijkstra 同图 340–430 ms |

合计：**16 PASS / 0 FAIL**，`EXIT=0`。

### 5.3 三个数字要读懂

**① P50 13.9 / P95 63.3 / 最坏 68.5 ms，与 50 / 100 ms 两条预算线**

预算来自 `config.py`：`PERF_ASTAR_MS = 50.0`（中位数）、`PERF_ASTAR_P95_MS = 100.0`（95 分位）。

- **13.9 ms**：中位数只用掉 50 ms 预算的 28%，比 20 m 地图上的 Dijkstra（340–430 ms）快 24–31 倍。45 张图全跑完不到 1 秒（45 × 13.9 ms ≈ 0.63 s），Dijkstra 要 17 秒。
- **63.3 ms**：P95 用掉 100 ms 的 63%。这条线才是真正的红线——它决定「最慢的 5% 会不会拖垮控制循环」。
- **68.5 ms**：最坏一张图离 100 ms 还有 31.5 ms（32%）。别把这 32% 当保险——同一台机器忙起来时，这一次的最坏值就是下一次的 P95。

三条曲线放在一起看才有意义：easy 的中位数 10.9 ms、P95 65.6 ms（长尾），medium 30.0/61.3（本来就慢），hard 4.6/35.3（障碍多反而展开得少——A* 被障碍「夹」着走，搜索空间小）。**难度越高不一定越慢**，这是 A* 和 Dijkstra 最不一样的地方。

**② 212 点 → 4 点、转角 980° → 68°**

212 → 4 是 9 张图的**合计**：平均每张 23.6 个点变成 0.44 个点；最多的一张 376 → 9。一条走廊被拉直后只剩两端两个点，只有地图里有直角、必须绕的时候才留下拐点——所以「剩几个点」不是算法参数，而是地图几何本身决定的。

转角 980° → 68° 是**总和**：平均每张从 108.9° 降到 7.6°。转角的定义是相邻两段的方向变化，`turning_angles` 用 `atan2(sin, cos)` 处理环绕，所以不会出现 359° 这种假转角。

这两个数字对下游的意义：DWA 的参考路径如果每 5 cm 一个点，最近点投影会在相邻段之间跳；4 个点的折线，投影是稳定的，速度指令也稳定。

**③ 加权 A* w=3：少展开 60%，多走 4.2%**

同一张图（medium seed 2010）：w=1 展开 8332 格、10.822 m；w=3 展开 3320 格、11.278 m。展开少 60.2%，代价多 4.21%。

w 是「用最优性换速度」的旋钮，理论保证是 `cost ≤ w · cost*`（w=3 时允许最多 3 倍）。实际只多 4.2%，是因为 octile 在障碍图上大多在**低估**，放大 3 倍仍然接近真实剩余代价，搜索没有偏太多。作业 hw5 在 9 张图上量到：w=1.5 少展开 73.6%、多走 2.62%；w=3 少展开 86.3%、多走 5.90%。结论是「w=1.5 是性价比拐点，w=3 是赶时间用的」。

### 5.4 图里必须看出来的三个东西

`stage4_paths.png`（左上到右下：easy / medium / hard 各一行）：

1. **红色膨胀带**：贴着每面墙的红色半透明区域就是「被膨胀掉的格子」。路径（蓝线）从不进入红带，只在白区走。这张图是 `imshow(halo, zorder=2)` 画出来的——`draw_map` 的地图图层是 `zorder=1`，覆盖层不显式写 `zorder=2` 就会被压在下面，什么都看不见（见 §6 第一行）。
2. **拉直前后的对比**：灰色细线是 A* 的逐格路径，蓝色粗线是拉直后的折线。灰线在拐角处是「阶梯」，蓝线直接切过去。
3. **路径贴不贴墙**：蓝线离红带总有一点距离——那是 0.27 m 判据的可视化。看起来「还能再近一点」，但再近就进红带了。

`stage4_timing.png` 是耗时 ECDF：横轴毫秒，纵轴累计比例，两条竖线是 50 ms 和 100 ms 预算。曲线在预算线**左侧**的比例就是「达标的比例」。用 ECDF 而不是直方图，是因为直方图看不出「95% 的图在多少毫秒内」——而那正是预算关心的。

### 5.5 诚实边界

- **P95 63.3 ms 距 100 ms 有 37% 余量**，最坏 68.5 ms 也不远；但同一台机器四次验收的 P50 在 11.7–19.3 ms、P95 在 50.6–74.1 ms 之间波动，余量要按最差那次算。这台机器当时还在跑别的进程；换一台空闲机器会好看一些，但**不能**把「空闲机器上的数字」当成「部署环境的保证」。
- **13.9 ms 包含 5 ms 的距离场摊销**。距离场是阶段 1 建图时算的；如果每次规划都重建，这 5 ms 会原样加回来（13.9 → 19 ms 左右）。
- **只测了 20 m×20 m、400×400 的图**。地图再大，A* 的展开数会涨，但涨得比 Dijkstra 慢；没有测过 50 m 的图，不给结论。
- **单线程、纯 CPU**。没有用多进程、没有用 C 扩展；`list` + `bytearray` 的写法已经够快，再快就要换语言了。
- **拉直是贪心，不是全局最优**。它保证「不撞、不变长」，不保证「拐点最少」。真要最少拐点，是可见图 + 最短路，代价高一个量级。
- **验收里的「不可达」是构造出来的**。真实地图上「不可达」通常意味着地图生成器出了问题，而不是规划器要处理常态。

### 5.6 一次真实的排查：p95 从 121 ms 到 63.3 ms

第一版 `astar_cells` 用 numpy 数组存 `g`、`parent`、`closed`。功能全对，16 项也能过，但 p95 是 **121 ms**，超了 100 ms 的线。

排查没有靠猜：`astar_cells` 是纯 Python 循环，热点只可能在最内层那几次数组读写。于是做判决性实验——只把 `g`/`parent`/`closed` 从 numpy 数组换成 `list`/`bytearray`，别的都不动，p95 立刻从 121 ms 掉下来。原因是 numpy 的标量索引每次都要构造一个 `np.float64` 对象，约 150 ns；A* 每展开一个节点要读写 `g` 十几次，7000 个节点按 150 ns/次 算就是几十毫秒。

改法分三步（§2.4 已列）：`list/bytearray` → 补边 + 固定整数增量 → 启发式内联。三步各自单独量过（只换存储、再加补边、最后内联），最终 p95 是 63.3 ms。中间两步的绝对值随机器负载漂移，这里只报首尾，不做「精确到 0.1 ms」的承诺。

这个排查的教训不是「numpy 慢」——numpy 在数组运算上快得多。教训是「**热循环里的标量访问要用 Python 原生类型**」，以及「性能问题要用 profile 定位，不要凭直觉换写法」。

## 6. 常见坑速查表

| 症状 | 原因 | 改法 |
|---|---|---|
| 图上的膨胀带完全看不见 | `draw_map` 的地图图层是 `zorder=1`，覆盖层用默认 `zorder=0` 会被压在下面 | 覆盖层显式 `imshow(..., zorder=2)`，路径用 `zorder=3` |
| 直方图看不出预算够不够 | 直方图看的是「分布形状」，不是「达标比例」 | 换 ECDF（累计分布），曲线在预算线左侧即安全 |
| A* 结果每次不一样 | 堆里 f 相等时按插入顺序出队；若用 `set` 去重或换邻居顺序，代价相同但路径会变 | 堆元素用 `(f, tie, k)`，`tie` 自增；验收只断言「同顺序两次相同」 |
| 平滑后的线段穿墙 | 忘了用膨胀掩码做 `line_of_sight` | `line_of_sight(inflation_mask(grid), ...)`，不是 `grid.free` |
| 起终点在墙里直接崩 | 没做吸附，`astar_cells` 返回 `blocked_endpoint` 后仍去取 `path[0]` | 用 `_nearest_open` 吸附，并在 `reason` 里写 `snapped_*` |
| 用 numpy 数组存 g/parent/closed | 每步 150 ns 的标量访问，p95 121 ms | 换 `list/bytearray` + 补边索引，见 §2.4 |
| 网格代价 vs 欧氏长度的关系搞反 | 以为「拉直一定更长」或「网格代价是欧氏下界」 | 见 §4.2：网格只对八邻接格序列最优，拉直可以更短 |
| 对角移动穿过墙角 | 只查目标格，没查两个正交邻居 | `if corner_a and (not flat[k+corner_a] or not flat[k+corner_b]): continue` |
| 加权 A* 的 w 乘在了 g 上 | 那不是加权 A*，是「惩罚已走路程」 | `f = g + w * h`，w 只乘 h |
| `octile` 忘了乘 `res` | h 的单位是格，g 的单位是米 | `h * res`，加权时再乘 `w` |
| 端点吸附后路径长度对不上 | 调用者拿自己传进去的原始起点算长度，而 `plan()` 返回的路径是从吸附后的点出发的 | 用 `res.start_xy` / `res.goal_xy`，它们来自 `path[0]` / `path[-1]` |

一句话总结：**A* 的坑大多不在算法，在「单位、图层、顺序」这三件小事上**。

## 7. 作业

六道题，把 A* 拆成零件：启发式、膨胀、搜索、拉直、加权、顺序。每题都有骨架、判据和真实终端记录。

| # | 文件 | 难度 | 一句话 |
|---|---|---|---|
| 1 | `homework/hw1_octile_heuristic.py` | ★★☆ | 四条不等式 + 20 张图上三种启发式的展开数 |
| 2 | `homework/hw2_inflation_by_bruteforce.py` | ★★☆ | 不用 EDT，暴力圆盘算膨胀，逐格比对并计时 |
| 3 | `homework/hw3_astar_by_hand.py` | ★★★ | 30×30 上手写 A*，代价必须与 `astar_cells` 一致 |
| 4 | `homework/hw4_string_pulling.py` | ★★☆ | 自己实现 LOS + 贪心拉直，量点数/长度/转角 |
| 5 | `homework/hw5_weighted_astar.py` | ★★☆ | w ∈ {1.0, 1.5, 3.0} 的展开数 vs 代价增幅 |
| 6 | `homework/hw6_tie_breaking.py` | ★★☆ | 邻居顺序反过来：代价不变、路径会变 |

建议顺序：hw1 → hw3 → hw4 → hw2 → hw5 → hw6。先想 20 分钟，再看 `homework/HW4_提示.md`（只给思路）；写完对照 `homework/答案.md`（完整实现 + 终端原文 + 三个关键数字）。

跑法：

```powershell
D:\Miniconda3\envs\emr\python.exe stage4_astar/homework/hw1_octile_heuristic.py
echo EXIT=$LASTEXITCODE
```

未实现时退出码 1、打印「还没做完」；实现后退出码 0、打印 `[PASS]`。

## 8. 下一步

阶段 5（DWA 局部规划）要拿这条折线当**参考路径**：

- **参考点不是目标点**：DWA 在每个控制周期里找「折线上离车最近的点 + 前视距离 1.2 m（`DWA_LOOKAHEAD`）」，把那个点当局部目标。折线只有几个拐点，最近点投影才稳定。
- **拐点决定速度**：转角大的地方要减速，否则 DWA 的采样空间里没有可行速度。68° 的总转角意味着平均每张图只有 1–2 个需要减速的弯。
- **重规划**：车被行人挤离参考线超过 `DWA_GOAL_SWITCH = 1.20 m`，就重新调 `plan()`；A* 的 13.9 ms 让「每个控制周期都重规划」在预算内。
- **失败分类**：A* 的 `reason`（`unreachable` / `snapped_*`）会进入评测的失败统计，和 DWA 的 `collision` / `stuck` 分开计数。

一句话：A* 负责「路对不对」，DWA 负责「这一刻怎么开」。两者之间只有一个契约——**折线是合法的、稀疏的、有序的**。

## 附录 A 术语表

| 术语 | 含义 | 本项目值 |
|---|---|---|
| 栅格 / 分辨率 | 把连续地图切成方格，一格边长即分辨率 | 400×400，0.05 m/格 |
| 膨胀（inflation） | 把障碍向外扩「车半径 + 余量」，把车缩成质点 | 0.22 + 0.05 = 0.27 m |
| 距离场 / EDT | 每个格子到最近障碍的距离，欧氏距离变换 | `GridMap.dist`，首次约 5 ms |
| 八邻接 | 每格 8 个邻居，直走 1、斜走 √2 | `_STEPS` 8 条 |
| octile 距离 | 八邻接网格上的精确最短路长度 | `max(dx,dy) + (√2−1)·min(dx,dy)` |
| 可采纳（admissible） | 启发式不高估真实剩余代价 | octile 满足，曼哈顿不满足 |
| 一致（consistent） | `h(n) ≤ c(n,n') + h(n')`，保证每点只展开一次 | octile 满足 |
| A* | 按 `g + h` 出队的启发式最短路 | 中位 13.9 ms |
| Dijkstra | 按 `g` 出队，无启发式 | 同图 340–430 ms |
| string pulling | 把逐格路径拉成尽量少的拐点 | 212 → 4 点 |
| line of sight | 两点间直线是否全程可通行 | 0.5 格采样 |
| 加权 A* | `f = g + w·h`，用最优性换速度 | w=3：少展开 60%、多走 4.2% |
| 净空（clearance） | 路径点到最近障碍的距离 | 路径点最小 0.950 m；拉直后 0.300 m |
| ECDF | 累计分布函数，回答「多少比例 ≤ x」 | 耗时验收图 |
| 端点吸附 | 起终点落在墙里时挪到最近自由格 | `snapped_start(0,0)->(6, 6)` |

## 附录 B 本阶段新增文件

```text
stage4_astar/
├── __init__.py                 再导出 14 个名字
├── astar.py                    膨胀 / A* / 拉直 / 度量（402 行）
├── verify_stage4.py            16 项验收 + 2 张图 + 报告
├── README.md                   本文件
├── homework/
│   ├── README.md               作业索引
│   ├── HW4_提示.md             六道题的思路与坑
│   ├── 答案.md                 六道题的实现与终端原文
│   ├── hw1_octile_heuristic.py
│   ├── hw2_inflation_by_bruteforce.py
│   ├── hw3_astar_by_hand.py
│   ├── hw4_string_pulling.py
│   ├── hw5_weighted_astar.py
│   ├── hw6_tie_breaking.py
│   └── outputs/                6 份终端记录（hw1–hw6_output.txt）
└── outputs/
    ├── stage4_report.txt       16 项验收原文
    ├── stage4_paths.png        三张地图的路径与膨胀带
    └── stage4_timing.png       耗时 ECDF + 预算线
```

本阶段涉及的常量：

| 常量 | 值 | 定义位置 | 作用 |
|---|---|---|---|
| `PLANNING_MARGIN` | 0.05 m | `stage4_astar/astar.py:41` | 膨胀余量，与地图生成器同值 |
| `MAX_EXPAND` | 400000 | `stage4_astar/astar.py:44` | 展开上限，防止坏地图卡死评测 |
| `PERF_ASTAR_MS` | 50.0 | `stage0_env/config.py` | 中位耗时预算 |
| `PERF_ASTAR_P95_MS` | 100.0 | `stage0_env/config.py` | P95 耗时预算 |
| `ROBOT_RADIUS` | 0.22 m | `stage0_env/config.py` | 膨胀半径的基数 |
| `GRID_RES` | 0.05 m | `stage0_env/config.py` | 格边长，octile 乘它换成米 |

`PLANNING_MARGIN` 不在 `config.py` 里，是阶段 4 自己的常量（`astar.py` 顶部），因为它只被规划器用；如果阶段 5 也要用同一个余量，再考虑上提到 `config.py`。

三条复现命令：

```powershell
$env:PYTHONIOENCODING='utf-8'; [Console]::OutputEncoding=[Text.Encoding]::UTF8

# 1) 16 项验收（约 3 秒，写报告与两张图）
D:\Miniconda3\envs\emr\python.exe stage4_astar/verify_stage4.py

# 2) 单张图的规划与拉直（打印点数、长度、转角、耗时）
D:\Miniconda3\envs\emr\python.exe -c "from stage1_maps.mapgen import make_map; from stage4_astar import plan, smooth_path, path_metrics; s=make_map(2000,'easy'); r=plan(s.grid,s.start,s.goal); print(r.describe()); m=path_metrics(smooth_path(r.path,s.grid)); print(m)"

# 3) 作业骨架（未实现时 EXIT=1）
D:\Miniconda3\envs\emr\python.exe stage4_astar/homework/hw3_astar_by_hand.py; echo EXIT=$LASTEXITCODE
```
