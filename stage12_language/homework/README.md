# 阶段 12 作业：从数格子到重放整条链路

> 前置：读完 `stage12_language/README.md` §2 – §4（区域、语言、状态机）｜产物：6 个文件都打印 `[PASS] 判据：…`｜时间预算：2 – 3 小时｜环境：`D:\Miniconda3\envs\emr\python.exe`，只依赖 numpy 与本仓库源码

先说清楚：这 6 道题**不要求你改源码**。`zones.py` / `language.py` / `task.py` 是只读的参照物，你要做的是在自己的文件里把同样的逻辑再写一遍，然后和真源对账。写不出来的地方，答案.md 里有逐行解释。

## 题目

| # | 文件 | 难度 | 主题 | 你实现的函数 | 对应教程 |
| --- | --- | --- | --- | --- | --- |
| 1 | `hw1_zone_fraction.py` | ★☆☆ | 象限可通行占比与空区 | `traversable_mask` / `quadrant_bounds` / `zone_fraction` / `is_empty_zone` | §2.1 – §2.4 |
| 2 | `hw2_representative_point.py` | ★★☆ | 代表点为什么不是质心 | `free_cells` / `centroid` / `nearest_cell` / `cell_to_world` | §2.3 |
| 3 | `hw3_parse_table.py` | ★★☆ | 12 条指令的期望表 | `build_expected` / `judge` | §3.5 |
| 4 | `hw4_intent_edges.py` | ★★☆ | 边界用例与优先级 | `predict` / `snap_to_free` | §3.7、§4.4 |
| 5 | `hw5_fsm_trace.py` | ★★★ | 手写五状态机 | `build_table` / `MiniFSM.step` | §4.1 – §4.3 |
| 6 | `hw6_demo_replay.py` | ★★★ | 重放 demo 的 JSON | `load_demo` / `summarize` / `replay` / `compare` | §4.7、§5.1 |

六道题的数据流是这样的（箭头方向就是依赖方向）：

```text
        ┌──────────────┐
        │  GridMap     │  阶段 1 的地图：free / dist / cell_of / world_of
        └──────┬───────┘
               │
   hw1 ────────┼───── 掩码 → 四块占比 → 空区判定
   hw2 ────────┼───── 可通行格 → 质心 → 最近格 → 世界坐标
               │
        ┌──────▼───────┐
        │  language.py │  parse_command → Intent
        └──────┬───────┘
   hw3 ────────┼───── 期望表（不看源码，先自己写）
   hw4 ────────┼───── 自己写一个迷你解析器，再和它对账
               │
        ┌──────▼───────┐
        │   task.py    │  五状态机
        └──────┬───────┘
   hw5 ────────┼───── 不调 TaskRunner，自己写状态机
   hw6 ────────┴───── 读 JSON、重跑、逐字段比
```

## 五条规矩

1. **先自己写，再看答案。** 答案.md 里贴了真实终端输出，看一眼就知道对错 —— 但看之前先跑一遍，错的才有价值。
2. **只改 `raise NotImplementedError(...)` 那几行。** SELF CHECK、常量、打印格式都别动，答案里的数字是按原样核对过的。
3. **数字必须自己跑出来。** 报告里写「和 stage12_demo.json 一致」的东西，别手抄，用代码读一遍。
4. **不允许调 `parse_command` 的题（hw4）就真别调。** 那题的目的是让你知道规则解析有多脆，抄一遍真源就学不到了。
5. **卡住超过 20 分钟就看提示**（`HW12_提示.md`），提示只看「卡住时看这里」那一节，别整篇读。

## 怎么跑

```powershell
# 中文输出先设编码，否则 Windows 控制台可能是乱码
$env:PYTHONIOENCODING='utf-8'; [Console]::OutputEncoding=[Text.Encoding]::UTF8

# 单题
D:\Miniconda3\envs\emr\python.exe stage12_language\homework\hw1_zone_fraction.py

# 六题一起看退出码（0 = 做完且判据通过，1 = 没做完或判据不过）
foreach ($n in 1..6) {
  $f = Get-ChildItem "stage12_language\homework\hw$n`_*.py"
  & D:\Miniconda3\envs\emr\python.exe $f.FullName | Out-Null
  "hw$n  exit=$LASTEXITCODE"
}
```

每题的判据都写在最后一行 `[PASS]/[FAIL] 判据：…`。**PASS 不等于全对**：只说明关键数字对上了，SELF CHECK 的三个问题还得自己答。

## 建议顺序与理由

1. **hw1 → hw2**：都只碰 `zones.py` 的输入侧（网格与掩码），不涉及解析和状态机。先把「一块区域有多少可通行格」这件事弄明白，后面所有的数字才有参照。
2. **hw3**：只读 `language.py` 的 12 条样例，写一张期望表。它是 hw4 的对照组 —— 先知道「正常说法」长什么样，才知道「边界」有多脆。
3. **hw4**：自己写一个 10 行的迷你解析器。写完你会发现它和 `language.py` 几乎一样，区别只在 `normalize` 删了哪些字符 —— 这就是踩坑①的由来。
4. **hw5**：不碰任何源码，纯手写状态机。9 条转移，两条事件序列，重点在「终态不再变化」。
5. **hw6**：最后做。它要跑 4 条完整指令（约 5 s），还要读 JSON、逐字段对账，是前面所有东西的合练。

## 交作业前自检

- [ ] 六题都退出码 0，六行 `[PASS]`。
- [ ] hw1 的四块占比能背下来：87.26 / 84.91 / 84.70 / 84.86 %。
- [ ] hw2 能说清 #2003 的卧室质心为什么在墙里（净空 0.000 m）。
- [ ] hw3 的置信度分布是 8 / 3 / 1，能指出哪三条是 0.90。
- [ ] hw4 能解释「去 12 8.5」为什么是 unknown，而「去 0.03, 0.03」不是。
- [ ] hw5 能解释 9 个事件为什么只有 4 次状态变化。
- [ ] hw6 的合计是 68.1 s / 681 拍 / 36.765 m，平均速度 0.540 m/s。

最后一问：如果明天换一张地图，这六道题里哪几道**不用改代码**就能跑？想清楚这个，你就知道这一阶段哪些东西是「结构」，哪些只是「这张图上的数字」。
