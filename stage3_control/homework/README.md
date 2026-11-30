# 阶段 3 作业：6 道题，把「这一拍」自己算一遍

> 前置：读完 `stage3_control/README.md` 的 §2 – §6，并且跑过 `verify_stage3.py`（27 PASS）。
> 产物：6 个 `[PASS]` 的脚本 + 一份能复现的终端记录。
> 时间预算：4 – 6 小时（hw1 与 hw5 各半小时，hw6 与 hw3 各 1 小时）。

`答案.md` 就在本目录，但**先做完再看**：6 道题的判据都写在骨架 `main()` 的最后一行，
你不需要老师也能知道自己对不对。`HW3_提示.md` 每题只给三个提示、只给期望数字，不给代码。

## 索引

| # | 文件 | 难度 | 主题 | 对应教程 § |
| --- | --- | --- | --- | --- |
| 1 | `hw1_pid_no_windup.py` | ★★☆ | 手写条件积分，对比朴素写法：50 拍后 0 vs 0.30 | §2.2 – 2.3 |
| 2 | `hw2_windup_overshoot.py` | ★★☆ | 扫 `ki ∈ {0,2,4,8,16}`，看超调、稳态与极限环 | §3.2 – 3.4 |
| 3 | `hw3_pure_pursuit_derive.py` | ★★☆ | 从几何推 `κ = 2sinα/L`，再扫前视距离 | §5.1、§5.7 |
| 4 | `hw4_projection_arclength.py` | ★★☆ | 向量化点到折线投影，返回 `(s, d, 段号)` | §5.2 |
| 5 | `hw5_brake_distance.py` | ★★☆ | `v²/(2a)` 与 `√(2ag)` 互逆，0.6 m/s 要 0.12 m | §6.3 |
| 6 | `hw6_shield_scan_offsets.py` | ★★★ | 扫横向偏移，复现 +45° 盲区与 11.482 m 停车 | §6.6 – 6.7 |

难度只表示「要同时想清楚几件事」，不表示代码行数：hw1 只有 1 个函数、hw5 只有 2 个，
每题实现都不超过 25 行。

## 五条规矩

1. **先跑一遍空骨架**。看到 `还没做完：请先实现 pid_step()` 和退出码 1 是**设计好的**，不是报错；
   那个 `[PASS]/[FAIL]` 行就是判卷标准，判据里的阈值（`1e-3`、`10°/s`、`0.22 m`）不要改。
2. **只实现 `raise NotImplementedError` 所在的函数**。`main()`、常量、`print_table()`、
   `SELF CHECK` 都别动 —— 你改了 `main`，答案.md 里的终端输出就和你的对不上了。
3. **不许改 `pid.py` / `pursuit.py` / `shield.py` / `config.py` / `verify_stage3.py`**。
   缺常量就在自己文件顶部定义，并写一行注释说明为什么它不该进 `config.py`。
   本阶段有个真实例子：`GOAL_SLOW_RADIUS` 不在 `config.py` 里，`pursuit.py` 自己定义了 1.20。
4. **图和数据一律写到 `homework/outputs/`**，文件名沿用骨架里的。该目录由脚本自动创建，
   不要手动 `mkdir` 之后又提交空目录。
5. **提交前 6 个脚本都要 `EXIT 0` + `[PASS]`**，并把终端输出原样贴进你的报告。
   数字对不上时先怀疑自己，别先怀疑判据。

## 怎么跑

先设编码，否则中文在 PowerShell 里是乱码（Windows 控制台默认不是 UTF-8）：

```powershell
$env:PYTHONIOENCODING='utf-8'; [Console]::OutputEncoding=[Text.Encoding]::UTF8
cd D:\TheZe\复试项目\Embodied_Mobile_Robot
D:\Miniconda3\envs\emr\python.exe stage3_control\homework\hw1_pid_no_windup.py
echo $LASTEXITCODE
```

骨架里已经写了 `sys.path.insert(0, str(ROOT))`（`ROOT` 是仓库根，`homework/` 往上两级），
所以在任何目录下跑都能 `import stage3_control`，不需要设 `PYTHONPATH`。跑完检查两件事：
终端最后一行是 `[PASS] 判据：…`，`echo $LASTEXITCODE` 是 `0`。

想一次跑完六道：

```powershell
$py = 'D:\Miniconda3\envs\emr\python.exe'
Get-ChildItem stage3_control\homework\hw*.py | ForEach-Object {
  & $py $_.FullName; "exit=$LASTEXITCODE" }
```

## 建议顺序（以及为什么）

**hw1 → hw5 → hw4 → hw3 → hw2 → hw6**

- **hw1 先做**：条件积分是整个阶段 3 的「母题」。50 拍攒出 0.30 那个数字一旦你自己算出来，
  第 3 节航向环的 346.6°、尾段 -32.09°/s 就全都能解释了。
- **hw5 第二**：两个公式、十行代码，但它给出「0.6 m/s 需要 0.12 m 刹车距离」这个量级，
  后面 hw6 看到 0.32 m 的 `stop_dist` 你才知道那 0.10 m 余量是从哪来的。
- **hw4 第三**：纯几何，不依赖控制器。先会算 `(s, d)`，hw3 的「沿路径往前 0.6 m」才有落脚点。
- **hw3 第四**：推导 + 扫描。推到 `κ = 2sinα/L` 之后再跑 L 扫描，你才会注意「L 小收敛快、
  但峰值角速度 0.924 rad/s」这个权衡，而不只是抄一张表。
- **hw2 第五**：它要同时用到 hw1 的抗饱和开关和 `simulate_heading_loop`。放在 hw1 之后做，
  你会主动调 `anti_windup=False` 去复现极限环，而不是等答案告诉你。
- **hw6 最后**：综合题。它把 `scan`、`min_range_in_wedge`、`SafetyShield.filter`、`exact_step`、
  `clearance` 五件东西串起来，前五题有任何一处没吃透，这一题就会卡在「为什么 45° 不触发」。

## 评分要点

| 题 | 必须做到 | 常见扣分点 | 权重 |
| --- | --- | --- | --- |
| hw1 | 饱和时积分 0.0000、误差归零输出 +0.00e+00，朴素对照 0.3000 / +0.30 | 只在饱和时冻结、误差反向也不积分（车退不出饱和） | 15% |
| hw2 | `ki` 从 0 到 16 的超调单调性、关抗饱和后能指出「在转」而非「停歪」 | 只看末帧误差，不看尾段角速度；把 149.29° 当成「稳定在 149°」 | 15% |
| hw3 | 四行 κ 偏差 < 1e-3，L 扫描四行 RMSE/收敛/峰值 ω 齐全 | 用 `θ+π/2` 当起点航向；把「弦长」当成弧长 | 20% |
| hw4 | 三个解析例全对，500 点对拍 max\|Δd\| < 1e-4 | 忘了 `clip(t, 0, 1)`；用 `argmin` 的下标当段号 | 15% |
| hw5 | 三个速度的刹车距离、互逆差 0、欧拉与解析差 3.00e-04 | 把 `2a·gap` 写成 `a·gap`；`gap` 为负不夹 0 | 15% |
| hw6 | 四行偏移的 `reason`/`v_out`、45° pass 与 11.482 m 停车 | 用闭区间算楔形（变 62 束）；把 `d_front=inf` 当成 0 | 20% |

评分不看「代码短不短」，只看两件事：**判据过了没有**，以及**你能不能用自己的话解释那三个数**。
hw6 的 20% 里有一半是给「盲区」那段解释的：能说清「为什么不修」比能修更重要。

---

交之前问自己一句：**「如果队友只记得阶段 3 的一个数字，我希望他记住 4.86 还是 0.32？」**
答不上来，说明你还没分清「控制器的性能」和「安全层的底线」——前者可以商量，后者不能。
