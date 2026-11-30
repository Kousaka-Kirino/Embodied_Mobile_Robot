# 阶段 9 作业提示：六道题，每道三句话加一条判据

> **用法**：卡住十分钟再看。这里只给方向、源码位置和期望数字，不给代码。
> **时间预算**：每题 20–60 分钟；六题连着做 4–6 小时。
> **顺序**：hw1 → hw2 → hw3 → hw4 → hw5 → hw6（前四题拆零件，第五题造场景，第六题出结论）。

总纲两段。**前四题是「读数字」**：hw1 看占比，hw2 看混淆矩阵，hw3 看单位，hw4 看过滤；
它们都能在 2 秒内出结果，错了立刻知道。**后两题是「造和跑」**：hw5 造场景、hw6 跑闭环，
这两题的数字会和教程里的表对上——如果对不上，先怀疑自己的函数，再怀疑教程。

还有一条贯穿六题的规矩：**判据行是考卷，不是建议**。你可以把中间的表打得更好看，
但不要改 `print(f" [PASS] ...")` 里的阈值。判据写的是「什么叫对」，你改它只是骗自己。

---

## hw1 · 语义颜色与占比（★☆☆）

**要看的源码**
- `stage9_vision/dataset.py`：`CLASS_NAMES`、`BASE_COLORS`、`build_samples`、`VAL_SEEDS`
- `stage9_vision/model.py`：`confusion`（`conf[i, j]` 是「真值 i、预测 j」）

**要你做什么**
1. `class_share`：24 张语义图摊平后数五类像素。
2. `mean_color`：按真值类别求平均 RGB，返回 `(5, 3)`。
3. `confusion_pairs`：混淆矩阵按行归一，取前 3 个「真值→预测」组合。
4. `recall_per_class`：对角 / 行和。

**关键判据（带数字）**
- 五类都出现：`5/5`；占比和 `|sum − 1| ≤ 1e-12`
- 最大通道偏差 `≤ 40`（实测 7.17，出现在行人）
- 家具召回 `≥ 0.95`（实测 0.9988）

**三步思路**
1. `sems.ravel()` 之后 `np.bincount(..., minlength=5)`，除以 `flat.size`。
2. 平均色别看整幅图，用 `sem == k` 的布尔掩码去索引 `rgb.reshape(-1, 3)` 的行。
3. 混淆表先把对角线清零（那是对的那部分），再 `c[i] / c[i].sum()`。

**常见错法**
- 整幅图求平均 → 五类都是同一个灰，因为空占了 80%。
- 用 `mean` 而不是 `nanmean` → 目标区没像素时整列变 nan，后面全挂。
- 混淆表不归一 → 榜首永远是「空→墙」，你看不到「目标→墙 94.1%」那个真信号。

---

## hw2 · 手算混淆矩阵与 IoU（★★☆）

**要看的源码**
- `stage9_vision/model.py`：`confusion`、`iou_per_class`、`mean_iou`、`pixel_accuracy`
- `stage9_vision/verify_stage9.py` 第 7 项：它怎么把 24 张图的 pred/target 拼起来

**要你做什么**
1. `confusion_by_hand`：一个 `bincount` 出 5×5。
2. `iou_from_confusion`：`diag / (行和 + 列和 − diag)`。
3. `miou_from_confusion`：支持 `ignore=(4,)`。
4. `accuracy_from_confusion`：`trace / sum`。

**关键判据（带数字）**
- 与库里的四个函数逐项差 `≤ 1e-9`（实测 `0.0e+00`）
- `mIoU ∈ [0.6, 0.8]`（实测 0.719）
- `mIoU(ignore=(4,)) − mIoU ≥ 0.15`（实测 +0.167）

**三步思路**
1. `idx = target.astype(np.int64) * 5 + pred`，`np.bincount(idx, minlength=25).reshape(5, 5)`。
2. 分母 `row + col - diag`；分母为 0 的类用 `np.where` 填 `nan`，不要填 0。
3. `ignore` 用 `np.delete(iou, list(ignore))`，再 `np.nanmean`。

**常见错法**
- 把 `pred * 5 + target` 写反 → 矩阵转置，IoU 不变但读表全错。
- 分母漏了「减对角」→ IoU 虚高到 0.99，和库一比就露馅。
- 用 `float32` 累加 22 万像素 → 差 1e-6，`≤1e-9` 判据直接挂。

---

## hw3 · BEV 单位：0.0625 与 0.05（★★☆）

**要看的源码**
- `stage2_perception/camera.py`：`bev_axes`、`render_semantic` 的像素坐标约定
- `stage9_vision/fusion.py`：`bev_to_world_grid`、`sem_to_cells` 的 `res` 参数
- `stage0_env/config.py`：`BEV_RES = 0.0625`、`GRID_RES = 0.05`、`BEV_PX = 96`

**要你做什么**
1. `bev_pixel_world`：`(row, col)` → 世界坐标（含 `+0.5` 像素中心）。
2. `cells_of`：世界坐标按给定 `res` 落格。
3. `centroid_of_cells`：索引 → 世界坐标，**永远用 `GRID_RES`**。

**关键判据（带数字）**
- 正确映射误差 `≤ 0.15 m`（实测 0.000）
- 错误映射误差 `≥ 2.0 m`（实测 3.124）
- 两种边长的坐标比 `0.800 ± 1e-3`；格边长比 `1.250`

**三步思路**
1. `fwd = (BEV_PX/2 - (row + 0.5)) * BEV_RES`，`right = ((col + 0.5) - BEV_PX/2) * BEV_RES`，
   再按 `(cos, sin)` 旋转到世界系。
2. 落格用 `np.floor(x / res)`，`res` 由参数传进来，**不要在函数里写死**。
3. 还原用 `(idx + 0.5) * GRID_RES`——这一行是整道题的题眼。

**常见错法**
- 忘了 `+0.5` → 整幅图偏 3 cm，判据能过，但你以为自己的坐标是对的。
- `fwd` 的符号反了 → 图上下颠倒，椅子出现在车后面。
- 还原也用 0.0625 → 误差变成 0，你会得出「两种写法一样」的结论（最危险）。

---

## hw4 · 距离门、面积门、开运算（★★☆）

**要看的源码**
- `stage9_vision/fusion.py`：`sem_to_cells` 的完整实现（20 行，逐行读）
- `stage0_env/config.py`：`MIN_DETECT_RANGE = 0.55`、`DETECT_RANGE = 3.0`、`MIN_AREA_PX = 24`

**要你做什么**
实现 `keep_cells`，四步过滤都能单独关掉：开运算 → 连通域 → 面积 → 世界边界 → 距离门。

**关键判据（带数字）**
- `0.3 m → 0`、`0.4 m → 1..12`（实测 6）、`2.0 m → 36`、`4.0 m → 0`
- `3.2 m 斜前方 → 0 格，但渲染 44 px`（证明门限真的生效）
- `9 px 块 → 0 格`；关掉面积门 → 9 格
- 与官方 `sem_to_cells` 五行对照 `5/5` 一致

**三步思路**
1. 先写「不开运算」的版本，确认 2.0 m 是 44 格；再打开开运算，看它变成 36。
2. 面积用 `np.bincount(lab.ravel())`，`keep[0] = False` 把背景排除掉。
3. 距离门是逐像素的：`(d2 <= max_range**2) & (d2 >= min_range**2)`，别按连通域筛。

**常见错法**
- 先面积后开运算 → 结果碰巧一样，但语义错了（面积应该是「去毛刺后」的面积）。
- `mask = sem != 0` → 把墙和目标区也当障碍，2.0 m 那行会变成 100 多格。
- 忘了世界边界 → `ix` 出现负数，负索引静默写进栅格另一边。

---

## hw5 · 沿路径摆椅子与净空检查（★★☆）

**要看的源码**
- `stage9_vision/chairs.py`：`place_chairs`（看它怎么采样、怎么拒绝）、`Chair.distance_to`
- `stage3_control/pursuit.py`：`path_arclength`、`point_at_arclength`
- `stage4_mapping/grid.py`：`GridMap.clearance`（返回的是米）

**要你做什么**
1. `arclen` / `point_at` / `dist_to_path`：三个几何原语。
2. `check_chair`：端点 ≥1.2 m、净空 ≥0.85 m、离路径 ≤0.05 m。
3. `place_by_hand`：等弧长采样 + 拒绝采样，凑 3 把。

**关键判据（带数字）**
- 官方 30 把全合法（`30/30`）
- 离路径最大 `0.0000 m`（椅子就压在路径中线上）
- 净空最小 `0.850 m`（seed 2007 卡在门槛上）
- 离端点最小 `1.215 m`
- 自己摆的 30 把 0 违规；两个故意违规的样例都被拒

**三步思路**
1. 先算 `s = cumsum(hypot(diff))`，再在 `[1.2, total-1.2]` 上 `uniform` 采样。
2. `searchsorted` 找到段号后**要在段内插值**，直接取 `pts[j]` 会让椅子跳到拐点上。
3. 拒绝采样的顺序：端点（便宜）→ 净空（贵）→ 间距（最便宜但依赖已有列表）。

**常见错法**
- 点到折线用 `min(|p - pts|)` → 拐弯处高估 0.3 m 以上，明明在路上的椅子被判「离路径太远」。
- `grid.clearance` 又减一次椅子半径 → 门槛变 0.65，椅子会贴着墙摆。
- `tries` 不设上限 → 净空不够时死循环。

---

## hw6 · 四行消融：视觉到底帮了什么（★★★）

**要看的源码**
- `stage9_vision/scenario.py`：`VisionPolicy.scan`（五行，逐行看）、`run_episode`、`_BaseDwa.step`
- `stage9_vision/chairs.py`：`overlay_chairs`（椅子只在这一步进相机）
- `stage9_vision/dataset.py`：`paint`、`style_for`

**要你做什么**
1. `first_cells`：起点拍一帧，返回格数与质心（叠 / 不叠各一次）。
2. `run_row`：包 `run_episode`，整理成一行。
3. `sweep_ablation`：六张图对照盲走与「忘了叠椅子」。

**关键判据（带数字）**
- blind `hit_chair` 且 `≤ 5 s`（实测 2.5 s）
- vision / oracle 都 `reached`，用时差 `≤ 10%`（实测 0.6%）
- 首拍格数 `90 vs 30`（≥2 倍）
- 六张图：盲走 `6/6` 撞椅；不叠椅子 `0/6` 到达、`≥5/6` 撞椅；逐秒重合 `≥4/6`

**三步思路**
1. 先把 `first_cells` 写出来跑一遍：叠 90 格、不叠 30 格，10 秒就能确认「相机里有没有椅子」。
2. `NoOverlayVision` 只重写 `scan`，**继承** `VisionPolicy`，这样 belief grid、重规划、擦除全都复用。
3. 消融扫描里视觉策略的随机种子用图的种子（`default_rng(seed)`），否则六张图不可复跑。

**常见错法**
- 两次 `first_cells` 共用一个 rng → 噪声不同，30 格可能变 45 格，对照不干净。
- 重写整个 `step` 而不是 `scan` → 你测的不是「没叠椅子」，是「换了个策略」。
- 把 `timeout` 读成「还行」→ seed 2000 只走了 3.48 m，是卡死不是保守。
- 忘了 `load_weights()` 要 3–4 s（import torch）→ 以为程序卡死，其实在加载。

---

## 最后：四个「一定要对上」的数字

1. **0.719 / 0.8867**：hw2 手算的 mIoU，和剔除目标区之后的 mIoU。两个都得对上，
   和库的差要在 1e-9 以内——手算和库同时错的可能性很小，对不上就是你的公式错了。
2. **3.124 m**：hw3 的错位误差。算出 3.12 上下就对了；算出 0.15 说明你把两种步长
   反着用了（正确的那次误差是 0.000）。
3. **36 格 / 90 格 / 30 格**：hw4 的 2.0 m 椅子、hw6 的首拍「叠」与「不叠」。
   这三个数串起了整条链路：像素 → 栅格 → 相机里的椅子。
4. **2.5 s / 18.9 s**：hw6 的盲走撞椅时刻与自愈后的到达时刻。同一张图，差 16 秒。

交作业之前，把六道题的 `[PASS]` 行贴在一起看一遍：每行都写了判据和实测值，
如果哪一行只有「通过」两个字，说明你的 SELF CHECK 在糊弄自己。

## 卡住了怎么办

按这个顺序自查，通常三步之内能定位：

1. **先跑空骨架**：EXIT=1 且提示语正确，说明环境和 import 都没问题；
   报 `ModuleNotFoundError` 才是环境问题（检查 cwd 是不是仓库根）。
2. **把中间量和判据并排看**：hw4 打印「渲染 px」和「保留格」，两个数一比就知道
   是距离门干的（44 px → 0 格）还是面积门干的（9 px → 0 格）。
3. **换一个种子复跑**：只在 seed 2000 上对，可能只是那一次凑巧；hw5/hw6 都要跨种子。
4. **还是不对，就看答案里的「跑出来是什么样」**：先对齐行数和列名，再对齐数字。

