# EMR 阶段规划 v2.0（教程形态 · 唯一开发基线）

> **文档定位：** 本文件是本项目**唯一的开发基线**。目录结构、接口常量、阶段顺序、验收阈值、文档格式一律以本文件为准；代码与本文件冲突时，改代码或改本文档并记录在 §14，不允许"代码里悄悄改了"。
> **与 v1.0 的关系：** `Embodied_Mobile_Robot_Project_Plan_v1.0.md` 是"想做什么"（愿景、模块清单、面试话术），保留作背景；本文件是"怎么做完、怎么验收"（可执行的排期与契约）。两者冲突以本文件为准。
> **形态：** 参考 `PandaVLA`（同作者的另一份教程型项目）的组织形式——每个阶段 = 一篇教程 + 可运行代码 + 6 道作业 + 答案，全部阶段收敛成一个可安装的大项目 `emr/`。
> **版本：** v2.0 ｜ **日期：** 2026-11-29 ｜ **状态：** 执行中

---

## 0. 一句话

用**纯 Python + NumPy 自建的 2D 差速机器人仿真**（不依赖 ROS/Gazebo/Webots），把"感知 → 规划 → 控制 → 强化学习 → 评测"完整走一遍：先做出**每个数字都能复现**的传统基线（S0–S5），再把它变成 Gymnasium 环境训 PPO（S6–S7），最后用动态障碍、视觉语义和方法学评测把它做扎实（S8–S10）；**唯一允许"跑不出正结果"的是 S7 的 PPO 相对 DWA 的优势**，其余阶段不允许以"没做完"收场。

---

## 1. 对 v1.0 的五个修正（为什么必须改）

| # | v1.0 的做法 | 问题 | v2.0 的改法 |
|---|---|---|---|
| **A** | 以 Webots 为仿真底座 | 本机**未安装 Webots**（已核实：`%ProgramFiles%\Webots` 不存在，`PATH` 里也没有 `webots` 命令）；Webots 是 1 GB 级 GUI 程序，安装、Python 绑定、世界文件调试都会成为阻塞项；复试现场依赖 GUI 演示风险高 | **自建 2D 仿真**（`numpy` 向量化，20 万步/分钟量级），核心链路零外部依赖、100% 可复现；Webots 降级为**可选阶段 S11**，提供完整世界文件与 extern 控制器，装好即可跑，装不上不阻塞交付 |
| **B** | 只有"阶段任务 + 验收"，没有学习材料 | 规划书不是教程，读者无法自学；面试官看不到"你怎么想清楚的" | 每阶段 = `README.md`（教程正文，含理论/代码走读/踩坑/验收清单）+ `verify_stageN.py`（可执行验收）+ `homework/`（6 题 + 提示 + 答案） |
| **C** | 状态设计无时间维度 | 单帧 LiDAR 分不清"静止椅子"和"走来的人"⇒ 标题里的"动态避障"不可学 | 观测固定 **3 帧堆叠**（S2 讲清为什么），并单列 S8 验证时序信息的必要性 |
| **D** | 验收标准是形容词（"能到达目标""表现优于随机"） | 无法判定能否进下一阶段 | 全部阈值数字化（§7），`verify_stageN.py` 失败时**退出码 2**并打印缺哪一条 |
| **E** | 没有接口契约 | 频率、动作范围、坐标约定、种子划分未定义 ⇒ 换环境必返工 | §4 冻结契约，**`stage0_env/config.py` 是唯一真源**（`emr/core/contract.py` 只做再导出），代码从常量读取，禁止魔数 |

**保留 v1.0 的四条纪律（升格为硬规则）：** 先闭环再增强 / 先基线再学习 / 先低维状态再多模态 / 实验结果必须真实（预设指标是目标不是结果）。

---

## 2. 形态：一个阶段到底包含什么

```
stageN_xxx/
├── README.md               ← 教程正文（唯一入口，读者从这里开始）
├── __init__.py
├── <3~6 个 .py>            ← 本阶段的"标准答案实现"，后面所有阶段 import 它
├── verify_stageN.py        ← N 项验收，逐条打印 PASS/FAIL，全过退出码 0
├── homework/
│   ├── README.md           ← 6 题索引（难度/主题/对应教程章节/建议顺序）
│   ├── HW<N>_提示.md       ← 卡住再看：思路 + 公式 + 常见错法（不给完整代码）
│   ├── hw1_xxx.py ... hw6_xxx.py  ← 骨架，TODO + raise NotImplementedError
│   ├── 答案.md             ← 完整解答 + 可运行代码 + 实测结果 + 常见错误
│   └── outputs/            ← 作业产出的图/JSON
└── outputs/                ← 本阶段产出的图/报告/JSON（只有精选 2~4 张进 git）
```

**读者四步：** 读 README → 跑本阶段脚本 → 做 homework（不写作业等于没学）→ 对照 `verify_stageN.py` 全过再进下一阶段。

**作业规矩（与 PandaVLA 一致）：**
1. 不允许修改 `stageN_*/` 下的源码，作业只能 import 它；认为源码有错就写在作业文件末尾。
2. 未完成时程序打印「还没做完」并 `sys.exit(1)`，这是设计好的。
3. 作业产物统一写 `stageN_*/homework/outputs/`。
4. 每个 hw 文件末尾有 `SELF CHECK` 三问，能答上来才算做完。

---

## 3. 系统架构与数据流

```
                      任务指令 / 目标点（S12 支持 "去厨房"）
                                    │
                        ┌───────────▼────────────┐
                        │ 任务管理 FSM (S12)      │  IDLE→PLAN→EXEC→(RECOVER)→DONE/FAIL
                        └───────────┬────────────┘
                                    │ 目标点 (x, y, θ)
        ┌───────────────────────────▼────────────────────────────┐
        │ 全局规划 A* (S4)  ──► 参考路径（稀疏 waypoint）           │
        └───────────────────────────┬────────────────────────────┘
                                    │
   ┌──────────────┐   ┌─────────────▼──────────────┐   ┌──────────────────┐
   │ LiDAR (S2)   │──►│ 局部决策 local planner      │──►│ 控制 (S3)         │
   │ 360 束 + 噪声 │   │  ├ DWA (S5)                │   │ 纯跟踪 + PID      │
   ├──────────────┤   │  ├ PPO 策略 (S7)           │   │ 轮速限幅/加速度约束│
   │ 语义相机 (S9) │──►│  └ 语义融合状态 (S9)        │   └────────┬─────────┘
   └──────────────┘   └─────────────┬──────────────┘            │ v, ω
                                    │                            ▼
                        ┌───────────▼────────────┐    ┌──────────────────┐
                        │ 安全层 shield (S3)      │    │ 差速底盘 (S0/S1)  │
                        │ 硬急停/减速区/脱困      │    │ 40 ms 积分步长    │
                        └────────────────────────┘    └────────┬─────────┘
                                                               │ 新位姿
        ┌──────────────────────────────────────────────────────▼──────────┐
        │ 评测 (S10)：指标 / Wilson CI / 配对检验 / 热力图 / 失败分类学     │
        └─────────────────────────────────────────────────────────────────┘
```

**三条分层原则（面试可讲）：**
1. **仿真层**（`sim/`）只负责"给定动作 → 新状态"，不含任何决策逻辑，可被 Gymnasium 包装。
2. **算法层**（感知/规划/控制/RL）只吃 `Observation` 结构体，不直接读仿真内部状态（真值位姿仅在 oracle 基线中使用，且必须显式标注）。
3. **评测层**（`evaluation/`）只读 `EpisodeRecord`，不碰仿真 ⇒ 任何策略都能用同一套指标比较。

---

## 4. 接口契约（冻结，改这里必须改 §14）

### 4.1 单位与坐标系
- 一律 **SI**：米（m）、秒（s）、弧度（rad）；角度**只在打印/文档**用度。
- 世界坐标：`x` 向右，`y` 向上（俯视图），`θ` 为 **从 +x 逆时针**，范围 **(-π, π]**。
- 栅格坐标：`(col, row)`，`col` 沿 +x，`row` 沿 -y（图像习惯），`world = origin + (col+0.5, row+0.5)*res`。
- 所有角度**入状态/入损失前必须 wrap 到 (-π, π]**（`wrap_to_pi()` 在 `contract.py`）。

### 4.2 机器人（差速，圆形足迹）
| 常量 | 值 | 说明 |
|---|---:|---|
| `ROBOT_RADIUS` | 0.22 m | 足迹外接圆；碰撞/膨胀都用它 |
| `WHEEL_BASE` | 0.34 m | 轮距 b |
| `WHEEL_RADIUS` | 0.05 m | 轮半径 r，`ω_wheel = v/r ∓ bω/(2r)` |
| `V_MAX` / `V_MIN` | 0.60 / 0.00 m/s | **策略不倒车**（前向 LiDAR 假设）；DWA 允许 v=0 |
| `W_MAX` | 1.20 rad/s | 最小转弯半径 0.5 m |
| `A_MAX` / `ALPHA_MAX` | 1.50 m/s² / 3.0 rad/s² | 加速度约束，控制层执行 |
| `MOTOR_TAU` | 0.08 s | 一阶电机滞后（S0 作业 5 用它做实验，默认开启） |

### 4.3 时间
| 常量 | 值 | 说明 |
|---|---:|---|
| `SIM_DT` | 0.02 s | 积分步长 50 Hz（RK4） |
| `CONTROL_DT` | 0.10 s | 策略/DWA 决策 10 Hz |
| `ACTION_REPEAT` | 5 | `CONTROL_DT / SIM_DT`，**env 内部必须严格等于此值** |
| `LIDAR_HZ` | 10 | 每控制步一帧 |
| `CAMERA_HZ` | 5 | 隔一个控制步一帧，其余步保持上一帧 |
| `EPISODE_T_MAX` | 60 s | 600 个控制步 |
| `STUCK_WINDOW` / `STUCK_DISP` | 4 s / 0.10 m | 4 s 内净位移 < 0.1 m ⇒ `truncated=True, reason="stuck"` |

### 4.4 传感器
**LiDAR：** 360 束、360°、`R_MIN=0.10`、`R_MAX=8.00` m、高斯噪声 `σ=0.01` m、随机 dropout `0.5%`（置为 `R_MAX`）、角度噪声 `σ=0.2°`。
- 束索引 `i` 对应角度 `θ_i = wrap(-π + i·2π/360)`（**第 0 束朝 -x**，S2 作业 1 要求你自己验证这一点并解释为什么这么定）。
- 机体坐标系：`+x` 为车头。

**语义相机（BEV）：** 以机器人前方为中心、覆盖 `6 m × 6 m` 的俯视语义图，`96 × 96` 像素（0.0625 m/px），旋转到机体系（车头朝上）。
- 通道：`RGB(3)` + `semantic_id(1)`，`semantic_id` 取 `{0 空,1 墙,2 家具,3 行人,4 目标区}`。
- 真值语义图用于训练/评测；导航用的输入**只能是模型预测**（S9 强制，防止"用真值作弊"）。

### 4.5 观测向量（`OBS_DIM = 123`，索引即契约）
| 区间 | 维度 | 含义 | 归一化 |
|---|---:|---|---|
| 0 | 1 | 到目标距离 `d_g` | `/ MAP_DIAG(12m)`，截断到 [0,1] |
| 1–2 | 2 | `sin(θ_g)`, `cos(θ_g)` | — |
| 3–4 | 2 | 当前 `v`, `ω` | `/V_MAX`, `/W_MAX` |
| 5–6 | 2 | 上一步动作 `a_{t-1}` | 已是 [-1,1] |
| 7–114 | 108 | **3 帧 × 36 bin** LiDAR，每 bin 取该扇区最小距离 | `/R_MAX`，无回波填 1.0 |
| 115–117 | 3 | 正前/左前/右前 30° 扇区最小距离 | `/R_MAX` |
| 118 | 1 | 语义图"非空占比"（模型预测） | [0,1] |
| 119 | 1 | 语义图"行人数"（模型预测） | `/5`，截断 |
| 120–121 | 2 | 最近行人的相对方位 `sin/cos`（无机=0,0） | — |
| 122 | 1 | 距最近障碍物表面距离（LiDAR 全局最小） | `/1.0`，截断 |

- `36 bin` = 每 10° 一个扇区，`bin = (i*36)//360`。
- 帧堆叠顺序：`[t, t-1, t-2]` 依次排布（第 7 维是当前帧）。
- **禁止**把真值位姿、真值语义图、障碍物速度放进观测（除 oracle 基线）。

### 4.6 动作
`a ∈ [-1,1]^2`，`v = 0.5·V_MAX·(a0+1) ∈ [0, V_MAX]`，`ω = W_MAX·a1 ∈ [-W_MAX, W_MAX]`。
- 控制层再做加速度限幅：`|v_t − v_{t−1}| ≤ A_MAX·CONTROL_DT`，`|ω_t − ω_{t−1}| ≤ ALPHA_MAX·CONTROL_DT`。
- 这一步是**故意放在策略之外**的：策略学"想去哪"，控制层保证"能去、不抖"。

### 4.7 奖励（PBRS + 稀疏终止，`γ=0.99` 必须与训练一致）
```
phi(s)        = -min(d_goal, D0)/D0          # D0 = 12 m
r_progress    = γ·phi(s') - phi(s)           # 势函数差分，不改变最优策略
r_step        = -0.01
r_action_rate = -0.02 · ||a_t − a_{t−1}||²
r_clearance   = -0.05 · max(0, 0.30 − d_min)/0.30     # 软安全，d_min 来自 LiDAR
r_terminal    = +15（到达）/ −10（碰撞）
r_trunc       = 0（超时/卡死不给终止奖）
```
- 违约即失败：到达判据见 §4.9；**若同一回合既到达又碰撞，判碰撞**。
- 奖励总和裁到 `[-20, 20]`。

### 4.8 地图与数据集划分
- 默认地图 `12 m × 12 m`，`res = 0.05 m`（240×240）；benchmark 允许 10–16 m。
- 三种生成风格：`office`（房间+家具）、`corridor`（长走廊+岔路）、`clutter`（随机障碍）。
- 生成器硬约束：① 起点/终点在自由栅格；② A* 连通；③ 最优路径 ≥ 4 m；④ 最小通道宽 ≥ `2·ROBOT_RADIUS + 0.10`；⑤ 起终点距离 ≥ 6 m。
- **种子分段（铁律）：** `train: 0–999`｜`val: 1000–1999`｜`test: 2000–2999`｜`demo: 9000–9099`。任何"调参"只许用 train/val；test 只许在最终报告跑一次（跑第二次要在 §14 记录）。

### 4.9 回合与判据
| 判据 | 定义（代码级） |
|---|---|
| 到达 | `dist(robot, goal) ≤ 0.25 m` |
| 碰撞 | 足迹圆（r=0.22）与任一障碍物/墙相交（穿透 > 0），或与行人圆相交 |
| 超时 | `t ≥ 60 s` |
| 卡死 | 4 s 净位移 < 0.1 m |
| 成功 | 到达 且 未碰撞 |
| 失败原因枚举 | `collision / timeout / stuck / out_of_bounds / error` |
| 路径效率 | `实际路程 / A* 最优路程`（仅在成功回合计） |

### 4.10 文件与产物格式
- 所有实验记录落 `EpisodeRecord`（dataclass）→ `results/<suite>/<policy>/episodes.jsonl`，**一行一回合**，字段顺序固定（`records.py` 定义 + `verify` 校验 schema）。
- 图表一律 `matplotlib`，`dpi=150`，中文字体回退链 `Microsoft YaHei, SimHei, DejaVu Sans`，保存到对应 `outputs/`。
- 报告 `report.txt`（人读）+ `summary.json`（机读，`schema_version` 字段必填）。
- 模型 `models/<policy>/<preset>_seed<k>.zip` + 同名 `.json`（超参、env 版本、git commit、训练步数）。

### 4.11 退出码与日志
`0` 成功 ｜ `1` 未实现（homework 骨架）｜ `2` 验收失败（打印哪几条没过）｜ `3` 环境/依赖缺失。
日志统一 `logging`，格式 `%(asctime)s %(levelname)s %(name)s: %(message)s`，不加颜色码（Windows 重定向友好）。

---

## 5. 阶段总表

| 阶段 | 目录 | 你做出什么 | 难度 | 前置 | 必须 | 学时 |
|---|---|---|---|---|:--:|---:|
| 0 | `stage0_env/` | 环境自检 + 手写差速积分，画出一条闭环轨迹 | ⭐ | — | ✅ | 4–6 h |
| 1 | `stage1_world/` | 栅格地图 + 三种风格地图生成器（连通性/通道宽校验） | ⭐⭐ | 0 | ✅ | 8–10 h |
| 2 | `stage2_sensing/` | 360 束 LiDAR（噪声/丢点）+ BEV 语义相机 + 观测构建 | ⭐⭐⭐ | 1 | ✅ | 10–14 h |
| 3 | `stage3_control/` | PID 航向跟踪 + 纯跟踪 + 轮速/加速度限幅 + 安全 shield | ⭐⭐ | 1 | ✅ | 8–10 h |
| 4 | `stage4_planning/` | A*（8 邻域/加权）+ 障碍膨胀 + 路径平滑 | ⭐⭐⭐ | 1 | ✅ | 8–12 h |
| 5 | `stage5_dwa/` | DWA 局部避障 + 全局-局部级联 + 局部极小复现 | ⭐⭐⭐⭐ | 1–4 | ✅ | 14–18 h |
| 6 | `stage6_rl_env/` | 合规 Gymnasium 环境（3 帧堆叠、PBRS 奖励、真值不进观测） | ⭐⭐⭐ | 1–2 | ✅ | 10–14 h |
| 7 | `stage7_ppo/` | PPO 训练管线 + 诊断 + 与 DWA 的首轮对比 | ⭐⭐⭐⭐ | 6 | ✅ | 16–24 h |
| 8 | `stage8_dynamic/` | 行人模型 + 密度×速度压测 + 失败分类学 | ⭐⭐⭐ | 5,7 | ✅ | 10–14 h |
| 9 | `stage9_vision/` | 自标注语义数据 + 小 CNN/BEV 分割 + 语义融合与消融 | ⭐⭐⭐⭐ | 2,6 | ✅ | 14–20 h |
| 10 | `stage10_eval/` | 统一评测：Wilson/bootstrap/McNemar/热力图/oracle 上限 | ⭐⭐⭐ | 5,7 | ✅ | 10–12 h |
| 11 | `stage11_webots/` | （可选）Webots 世界 + extern 桥 + sim-to-sim 差距表 | ⭐⭐⭐⭐ | 2–7 | ⛔可选 | 12–16 h |
| 12 | `stage12_system/` | 语义区域+语言指令 + FSM + 一条命令跑完 + 验收矩阵 | ⭐⭐ | 全部 | ✅ | 6–8 h |
| F | `emr/` | 大项目包：CLI、单文件讲解、`run_all.py`、报告与交付物 | — | 全部 | ✅ | 8–12 h |

**顺序即依赖：** `0 → 1 → 2 → 3 → 4 → 5 → 6 → 7 → 8 → 9 → 10 → 12 → F`，`11` 任意时刻可插入（装好 Webots 就做）。
**判定"做完"的唯一标准：** `python verify_stage<N>.py` 退出码 0 且 README 末的验收清单逐条可勾。

---

## 6. 各阶段明细

> 每阶段的 §6.x 给三件事：**教程大纲**（README 的一二级标题）、**代码文件**（职责一句话）、**6 道作业**（标题 + 主题 + 对应教程小节）。验收项数量与关键阈值在这里定死，`verify_stageN.py` 必须逐项对应。

### S0 环境与最小可运行（⭐）

**要学会的东西：** 为什么这个项目不用 ROS/Gazebo 起步；Python 环境与依赖锁；坐标系与单位约定；差速运动学正反解；数值积分的阶数与误差；一个 20 行的闭环。

**教程大纲**
1. 你将得到什么 / 前置 / 预计耗时
2. 为什么自己写仿真：可控、可复现、可测量（附与 Webots/Gazebo 的取舍表）
3. 环境安装与自检（`env_check.py` 打出的 8 行版本表）
4. 坐标系、单位、角度 wrap：三个最容易错的约定
5. 差速底盘运动学（正解 / 反解 / 轮速限幅）
6. 数值积分：Euler / 半隐式 / RK4 的差别（附一张轨迹误差图）
7. 代码走读：`ddsim.py` 的 60 行
8. 第一个闭环：开环走正方形，看角点超调
9. 常见坑：`math.atan2` 的返回值、弧度制、轮速符号、浮点累积漂移
10. 验收清单（8 条）

**代码**：`env_check.py`（8 项环境检查）/ `ddsim.py`（`DiffDrive`、`State`、积分器）/ `minimal_run.py`（三种输入 → 轨迹图）/ `verify_stage0.py`（8 项验收）

**作业（6）**
1. `hw1_euler_vs_rk4.py` ★★☆ — 手写两种积分器，量化同一段圆弧的累积误差（对应 §6）
2. `hw2_wheel_roundtrip.py` ★☆☆ — 轮速↔车体速度往返转换，含限幅边界（§5）
3. `hw3_square_overshoot.py` ★★☆ — 开环走正方形，解释角点超调与"为什么会绕大弯"（§8）
4. `hw4_dt_sweep.py` ★★☆ — 采样频率扫描：dt 从 0.1 到 0.005，误差曲线（§6）
5. `hw5_motor_lag.py` ★★★ — 加一阶电机滞后，说明它对控制带宽的限制（§5）
6. `hw6_integrator_table.py` ★★★★ — 三种积分器 × 三种输入 → 误差对照表（挑战）

### S1 世界与地图生成（⭐⭐）

**要学会的东西：** 占据栅格、世界↔栅格双线性映射、圆-矩形/圆-线段距离、障碍膨胀、连通性、拒绝采样与种子契约。

**教程大纲**
1. 你将得到什么 / 前置
2. 占据栅格：分辨率怎么选（精度 vs 速度 vs 最小通道宽）
3. 坐标变换与"半像素中心"约定（附三个易错点）
4. 几何：点到线段、圆到矩形、圆到多边形的距离（三种实现与性能）
5. 障碍膨胀：为什么必须膨胀 `r + margin`，而不是"撞了再算"
6. 地图生成器：三种风格、五条硬约束、拒绝采样
7. 连通性校验：BFS / A* 的等价性
8. 种子契约：train/val/test 分段与"跑两次 test 就是作弊"
9. 可视化：一张图看懂地图、起终点、膨胀层
10. 常见坑：`row/col` 反了、`y` 轴朝下、边缘越界
11. 验收清单（10 条）

**代码**：`geometry.py` / `grid.py`（`GridMap`、`inflate`、`free_space_ratio`）/ `mapgen.py`（`MapSpec`、三种生成器、五约束校验）/ `viz.py` / `verify_stage1.py`

**作业（6）**
1. `hw1_ray_traversal.py` ★★☆ — DDA 与 Bresenham 两种栅格遍历，比较穿透判定差异
2. `hw2_connectivity.py` ★★☆ — BFS 连通性与 A* 可达性等价性验证（1000 张图）
3. `hw3_inflation_radius.py` ★★☆ — 从"可通行"到"机器人可通行"：临界膨胀半径推导与实测
4. `hw4_rejection_bias.py` ★★★ — 拒绝采样导致障碍密度分布偏移，量化并修正
5. `hw5_edt.py` ★★★ — 手写欧氏距离变换，与 `scipy.ndimage.distance_transform_edt` 对拍
6. `hw6_office_generator.py` ★★★★ — 设计"办公室风格"生成器（家具贴墙、门宽约束）（挑战）

### S2 传感与观测（⭐⭐⭐）

**要学会的东西：** 射线投射仿真、LiDAR 角度约定、噪声与丢点建模、扇区降采样、帧堆叠的信息论意义、BEV 语义渲染、观测归一化。

**教程大纲**
1. 你将得到什么 / 前置
2. LiDAR 怎么仿真：向量化 raycast（一次算完 360 束）
3. **角度约定陷阱**：第 0 束朝哪？顺/逆时针？为什么必须在 S2 就钉死
4. 噪声模型：测距噪声、角度噪声、dropout、量程饱和；用直方图验证
5. 从 360 维到 36 维：扇区最小值 vs 均值 vs 分位数（附对比图）
6. **为什么必须帧堆叠**：单帧无法区分静止/运动障碍（附一个反例场景）
7. BEV 语义相机：occupancy → 调色板 → RGB + `semantic_id`
8. 观测构建：`OBS_DIM=123` 的逐维说明与归一化
9. 常见坑：`inf` 进网络、`NaN` 传播、相机与 LiDAR 帧不同步
10. 验收清单（10 条）

**代码**：`lidar.py`（`raycast_batch`、`LidarModel`）/ `camera.py`（`BEVCamera`）/ `noise.py` / `obs_builder.py`（`Observation`、`build_obs`）/ `verify_stage2.py`

**作业（6）**
1. `hw1_angle_convention.py` ★☆☆ — 单障碍物实验，验证 360 束的角度映射并写出公式
2. `hw2_vectorized_raycast.py` ★★☆ — 循环版 vs 广播版，测速并解释 100× 差距
3. `hw3_noise_calibration.py` ★★☆ — 给定 σ/dropout，统计实测分布并反推参数
4. `hw4_frame_stack.py` ★★★ — 构造"静止 vs 迎面"场景，证明单帧不可分、双帧可分
5. `hw5_bev_roundtrip.py` ★★★ — BEV 渲染后从 RGB 反解 occupancy（自编码一致性）
6. `hw6_invisible_obstacle.py` ★★★★ — 低矮/透明障碍：LiDAR 看不见但相机看得见，量化可观测性（挑战）

### S3 运动控制（⭐⭐）

**要学会的东西：** PID 的物理直觉与整定、积分饱和、微分噪声、航向 wrap、纯跟踪几何、加速度约束、安全 shield 状态机。

**教程大纲**
1. 你将得到什么 / 前置
2. 从"给速度"到"给轮速"：差速反解与限幅（单位是 rad/s）
3. PID：P 不够、I 补稳态、D 抑制超调；阶跃响应四个指标
4. 积分饱和与 anti-windup 三种写法（clamp / 条件积分 / 反算）
5. 微分项为什么必须滤波：噪声放大的定量分析
6. 纯跟踪：前视距离 `L_d` 的几何意义与速度自适应
7. 加速度/角加速度约束：为什么"平滑"比"快"重要
8. 安全 shield：硬急停、减速区、脱困（状态机图）
9. 常见坑：角度 wrap、`0/0`、控制频率与积分步长混用
10. 验收清单（10 条）

**代码**：`pid.py` / `pure_pursuit.py` / `safety.py` / `tracker.py`（把三者串成"给路径 → 给 (v,ω)"）/ `verify_stage3.py`

**作业（6）**
1. `hw1_pid_tuning.py` ★★☆ — 手工整定三组参数，画阶跃响应并算超调/上升时间
2. `hw2_windup.py` ★★☆ — 复现积分饱和（大偏差+限幅）并对比三种 anti-windup
3. `hw3_lookahead_sweep.py` ★★☆ — `L_d` 扫描：振荡 ↔ 抄近路 的权衡曲线
4. `hw4_wrap_bug.py` ★☆☆ — 复现不 wrap 角度导致的"掉头"bug
5. `hw5_accel_limit.py` ★★☆ — 有/无加速度约束的轨迹 jerk 对比
6. `hw6_shield_rates.py` ★★★ — shield 的误触发率/漏触发率统计（挑战）

### S4 全局规划（⭐⭐⭐）

**教程大纲**
1. 你将得到什么 / 前置
2. 栅格图搜索：Dijkstra → A*，为什么启发式能省 90% 展开
3. 启发式：欧氏/曼哈顿/对角；可采纳性与一致性（反例）
4. 8 邻域与对角穿角问题（禁止 corner cutting）
5. 加权 A*：`f = g + w·h` 的 w 与"更快但更绕"
6. 障碍膨胀与"安全走廊"（与 S1 的 `inflate` 联动）
7. 路径平滑：拉线（string pulling）、梯度平滑、曲率约束
8. 复杂度与缓存：一次规划 vs 每步重规划
9. 常见坑：浮点比较进堆、重复入队、路径穿过膨胀层
10. 验收清单（9 条）

**代码**：`astar.py`（含 `dijkstra`、`weighted_astar`）/ `smooth.py` / `path.py`（`Path`、重采样、最近点投影）/ `verify_stage4.py`

**作业（6）**
1. `hw1_expansions.py` ★★☆ — Dijkstra vs A* 的展开节点数（10 张图统计）
2. `hw2_heuristic_admissibility.py` ★★☆ — 构造"高估"启发式，展示次优路径
3. `hw3_corner_cutting.py` ★★☆ — 4/8 邻域 + 禁穿角的路径长度与碰撞率对比
4. `hw4_inflation_critical.py` ★★★ — 临界膨胀半径：从"有解"到"无解"的相变
5. `hw5_smooth_curvature.py` ★★★ — 平滑前后的最大曲率与可跟踪性
6. `hw6_theta_star.py` ★★★★ — 任意角度 A*（Theta*）实现与对比（挑战）

### S5 DWA 局部避障（⭐⭐⭐⭐）

**教程大纲**
1. 你将得到什么 / 前置
2. 为什么要局部规划：全局路径 ≠ 可执行指令
3. DWA 三件套：速度采样、前向仿真、评价函数
4. 动态窗口：由当前速度与 `a_max` 决定的可行速度集合（推导）
5. 评价函数：heading / clearance / velocity 三项权重怎么定
6. 与全局规划级联：局部目标点取路径上 `L_d` 处
7. **局部极小**：U 型陷阱为什么必然失败（可复现的实验）
8. 动态障碍：线性外推预测 + 时间膨胀窗口
9. 参数敏感性：分辨率、`L_d`、权重的网格扫描
10. 常见坑：评价函数量纲不一致、无可行解时的兜底、死锁
11. 验收清单（10 条）

**代码**：`dwa.py`（`DWAPlanner`、`trajectory_rollout`）/ `local.py`（全局+局部级联 `CascadedPlanner`）/ `recovery.py`（无解兜底：旋转/后退/重规划）/ `verify_stage5.py`

**作业（6）**
1. `hw1_local_minima.py` ★★☆ — 构造 U 型陷阱，复现 DWA 卡死并给出三种脱困方案
2. `hw2_weight_ablation.py` ★★★ — 三项权重网格扫描，画成功率/碰撞率热力图
3. `hw3_resolution.py` ★★☆ — 采样分辨率 vs 成功率 vs 单步耗时
4. `hw4_dynamic_window.py` ★★☆ — 从运动学推导动态窗口边界，与代码对拍
5. `hw5_prediction.py` ★★★ — 加入障碍物匀速外推，量化动态场景收益
6. `hw6_velocity_obstacle.py` ★★★★ — 用 VO 替代评价函数，与 DWA 对比（挑战）

### S6 Gymnasium 环境（⭐⭐⭐）

**教程大纲**
1. 你将得到什么 / 前置
2. Gymnasium API：五种返回值、`terminated` vs `truncated`（一张决策表）
3. 环境分层：`Env` 只管接口，`Sim` 只管物理，`Reward` 只管钱
4. 观测与动作空间：`Box` 的 dtype/shape 契约
5. 动作重复与时间尺度：`ACTION_REPEAT` 为什么必须是契约
6. 奖励实现：PBRS 的推导与"为什么不会改变最优策略"
7. 随机化：地图、起终点、障碍密度、噪声、行人（分层开关）
8. `check_env` 与 12 项自检清单
9. 向量化：`SubprocVecEnv` / `DummyVecEnv` 的取舍与 Windows 的坑
10. 常见坑：truncated 当 terminated、观测未归一化、`reset` 返回旧 obs
11. 验收清单（12 条）

**代码**：`envs/nav_env.py` / `envs/reward.py` / `envs/spaces.py` / `envs/wrappers.py`（`FrameStack`、`NormalizeObs`、`TimeLimit`）/ `verify_stage6.py`

**作业（6）**
1. `hw1_min_env.py` ★☆☆ — 30 行最小 env 过 `check_env`
2. `hw2_truncation_bug.py` ★★☆ — 复现"truncated 写成 terminated"的价值偏差
3. `hw3_reward_scale.py` ★★☆ — 奖励尺度 vs 学习率：`r_step` 放大 10× 会怎样
4. `hw4_stack_ablation.py` ★★★ — 1 帧 vs 3 帧堆叠在动态场景的成功率差
5. `hw5_curriculum.py` ★★★ — 实现 4 级课程（密度/速度/噪声）
6. `hw6_determinism.py` ★★★★ — 3 个种子 × 固定动作序列，证明环境可复现（挑战）

### S7 PPO 训练（⭐⭐⭐⭐）

**教程大纲**
1. 你将得到什么 / 前置
2. PPO 直觉：策略梯度 → 重要性采样 → clip（三张图讲完）
3. SB3 的接口：`MlpPolicy`、`n_steps`、`batch_size`、`gae_lambda`、`clip_range`
4. `VecNormalize`：训练/评测必须用同一份统计量（附反例）
5. 训练曲线怎么读：`ep_rew_mean`、`entropy_loss`、`approx_kl`、`explained_variance`
6. 五种典型失败模式：原地打转 / 贴墙 / 抖动 / 奖励涨成功率不涨 / 早熟
7. 课程学习与超参：先易后难的配比
8. 评测协议：`deterministic=True`、固定地图集、多个种子
9. 与 DWA 的首轮对比：同地图、同起点、同预算
10. 常见坑：观测未归一化、`gamma` 与 PBRS 不一致、评测时忘了 `VecNormalize`
11. 验收清单（10 条）

**代码**：`train.py`（CLI：`--preset quick|full --seed --curriculum`）/ `evaluate.py` / `callbacks.py`（`SuccessRateEval`、`CurriculumScheduler`）/ `diagnose.py`（曲线诊断 + 自动结论）/ `verify_stage7.py`

**作业（6）**
1. `hw1_reward_up_success_flat.py` ★★☆ — 复现"回报涨、成功率不涨"并定位原因
2. `hw2_vecnorm.py` ★★☆ — 评测时用/不用 `VecNormalize` 的成功率差
3. `hw3_hparam_grid.py` ★★★ — `lr × ent_coef` 小网格（9 组 × 短训），画热力图
4. `hw4_no_norm.py` ★★☆ — 关闭观测归一化后的崩溃曲线
5. `hw5_seed_variance.py` ★★★ — 3 个种子的成功率均值±标准差
6. `hw6_ppo_from_scratch.py` ★★★★ — 200 行手写 PPO，在简化任务上追平 SB3（挑战）

### S8 动态障碍与泛化（⭐⭐⭐）

**教程大纲**
1. 你将得到什么 / 前置
2. 行人模型：往返 / 横穿 / 跟随 / 对向（四种轨迹生成器）
3. 冲突检测：为什么必须保证"有可行解"
4. 动态场景的时序要求：再论帧堆叠与预测
5. 泛化实验设计：密度 × 速度网格（5×3），每格 ≥ 30 回合
6. 鲁棒性压测：观测延迟 / dropout / 位姿噪声 / 动作延迟
7. **失败分类学**：8 类失败 + 自动判定规则（这是面试最加分的一节）
8. 从"成功率"到"安全裕度"：最小间距的分布而非均值
9. 常见坑：动态障碍穿墙、行人速度过快导致不可解、评测用了训练种子
10. 验收清单（10 条）

**代码**：`pedestrians.py` / `dynamics.py`（速度/延迟/噪声注入）/ `stress.py`（网格压测）/ `taxonomy.py`（失败分类）/ `verify_stage8.py`

**作业（6）**
1. `hw1_pedestrian_gen.py` ★★☆ — 四种轨迹生成器 + 冲突检测
2. `hw2_speed_generalization.py` ★★★ — 训练速度 0.8 m/s，测 0.4/0.8/1.2，画泛化曲线
3. `hw3_obs_delay.py` ★★☆ — 观测延迟 50/100/200 ms 的影响
4. `hw4_dropout.py` ★★☆ — LiDAR dropout 5%/20% 的鲁棒性
5. `hw5_taxonomy.py` ★★★ — 实现 8 类失败自动判定并统计占比
6. `hw6_adversarial_ped.py` ★★★★ — 用 DWA 当"对手"生成对抗行人（挑战）

### S9 视觉语义（⭐⭐⭐⭐）

**教程大纲**
1. 你将得到什么 / 前置
2. 为什么需要视觉：LiDAR 的三个盲区（低矮/透明/语义）
3. 合成数据：真值语义图 → 输入 RGB → 标签（自标注管线）
4. 小模型：3 层 CNN 分割 vs 轻量 U-Net（参数量/耗时/IoU）
5. 类别不平衡：行人才 2% 像素，怎么办（加权 CE / Dice）
6. 评估：IoU、召回、漏检率，以及"对导航意味着什么"
7. 语义融合：预测语义图 → 3 维状态特征（不是把整张图塞进策略）
8. **视觉关键场景**：设计一个"没有视觉就必然失败"的场景并证明它
9. 失败分析：模型在什么条件下失效（遮挡/远距/新颜色）
10. 常见坑：用真值语义图训练策略（作弊）、RGB 与语义 id 混用、训练集泄漏
11. 验收清单（10 条）

**代码**：`dataset.py`（`SemanticDataset`、自标注）/ `model.py`（`SmallUNet`）/ `train_seg.py` / `fusion.py`（语义 → 状态特征）/ `verify_stage9.py`

**作业（6）**
1. `hw1_autolabel.py` ★★☆ — 渲染 500 帧 + 自动标注，检查标签一致性
2. `hw2_train_seg.py` ★★★ — 训到验证 IoU ≥ 0.60（CPU ≤ 10 min）
3. `hw3_class_imbalance.py` ★★☆ — 加权 CE vs 普通 CE 的行人召回对比
4. `hw4_semantic_ablation.py` ★★★ — 视觉关键场景：有/无语义的成功率
5. `hw5_detector_alt.py` ★★☆ — 用"检测框 + 规则"替代分割，比较优劣
6. `hw6_perspective_cam.py` ★★★★ — 射线柱前视相机（Wolfenstein 式）渲染（挑战）

### S10 评测方法学（⭐⭐⭐）

**教程大纲**
1. 你将得到什么 / 前置
2. 指标定义表：成功率/碰撞率/路径效率/最小间距/平滑度/耗时（每个都给公式）
3. 为什么均值不够：Wilson 区间（小样本比例的置信区间）
4. Bootstrap：任意统计量的 CI，20 行代码
5. 配对比较：同一批地图上的 McNemar 检验（为什么不能直接比两个成功率）
6. 样本量：想区分 80% 与 85% 需要多少回合
7. 图表规范：热力图、森林图、学习曲线阴影、失败分类条形图
8. **oracle 上限**：A* + 完美跟踪给出"这个场景最多能多好"
9. sim-to-sim 与公平性：输入信息对齐表（A*/DWA/PPO 各看到什么）
10. 报告写作：一页纸讲清"结论 + 证据 + 局限"
11. 验收清单（10 条）

**代码**：`records.py`（`EpisodeRecord` schema）/ `metrics.py` / `stats.py`（Wilson/bootstrap/McNemar）/ `benchmark.py`（统一跑测）/ `figures.py` / `verify_stage10.py`

**作业（6）**
1. `hw1_wilson_by_hand.py` ★☆☆ — 手算 Wilson 并与库对拍（5 组数字）
2. `hw2_bootstrap.py` ★★☆ — 实现 bootstrap CI，与解析解对比
3. `hw3_sample_size.py` ★★☆ — 给定目标 CI 宽度反推回合数
4. `hw4_paired_test.py` ★★★ — 配对 vs 非配对：同一份数据得出相反结论
5. `hw5_selective_reporting.py` ★★☆ — 复现"只报最好一次"的偏差有多大
6. `hw6_figures.py` ★★★ — 生成报告级 4 张图（挑战）

### S11 Webots 桥（可选，⛔ 默认跳过）

**状态：** 本机未装 Webots，本阶段**不阻塞交付**。代码与世界文件照常提供，`verify_stage11.py --dry-run` 只校验契约映射（角度、频率、动作范围）是否一致；装好 Webots 后去掉 `--dry-run` 即可跑真实对比。

**教程大纲**：为什么要第二个仿真（外部效度）；Webots 安装与版本锁定；世界构建（地板/墙/家具/差速机器人）；`<extern>` 控制器与同步循环；传感器对齐（角度、量程、噪声）；同策略跨环境评测；sim-to-sim 差距表；常见坑（`controller` 模块路径、渲染拖慢、时间步不一致）。

**代码**：`worlds/office.wbt` / `worlds/empty.wbt` / `protos/EMRRobot.proto` / `bridge/webots_controller.py` / `bridge/webots_env.py`（Gymnasium 包装）/ `verify_stage11.py`

**作业（6）**：1 搭世界并截图；2 验证 LiDAR 方向一致性；3 手写 extern 同步循环；4 测传感器对齐误差；5 出 sim-to-sim 差距表；6 录一段 30 s 演示视频（挑战）。

### S12 系统集成（⭐⭐）

**教程大纲**
1. 你将得到什么 / 前置
2. 语义区域地图：给房间命名（厨房/客厅/走廊），支持"去厨房"
3. 指令解析：规则优先，LLM 可选（为什么第一版不用 LLM）
4. FSM：IDLE → PLAN → EXEC → RECOVER → DONE/FAIL（状态图 + 转移表）
5. 计划-执行-监控：重规划触发条件（偏离/新障碍/超时）
6. 安全层与人工接管：急停键、日志、回放
7. 一条命令跑完：`python -m emr demo --scene office --planner dwa`
8. 验收矩阵：功能 × 场景 × 通过标准（自动生成表格）
9. 交付物：README/报告/视频/一键复现脚本
10. 验收清单（10 条）

**另加视觉-语言接地**：CLIP ViT-B/32 用每类 2 张合成渲染图做少样本原型，判断"这块地是哪个房间"（dev 97.9% / holdout 100%，纯英文文本提示的零样本对照只有 33.3% / 37.5%）；Qwen2.5-0.5B 把中文指令解析成 JSON，输出要过线索校验防幻觉。验收由 21 项扩到 24 项。

**代码**：`app/regions.py` / `app/tasks.py` / `app/fsm.py` / `app/replay.py` / `verify_stage12.py`

**作业（6）**
1. `hw1_task_parser.py` ★★☆ — 扩展指令：同义句、否定句、带约束（"别经过客厅"）
2. `hw2_fsm_states.py` ★★☆ — 增加 RECOVER 子状态并画状态图（防状态爆炸）
3. `hw3_replay.py` ★★☆ — 从 `episodes.jsonl` 回放任意一回合
4. `hw4_failure_recovery.py` ★★★ — 卡死/超时/碰撞后的三级恢复策略
5. `hw5_acceptance_matrix.py` ★★☆ — 自动生成验收矩阵并判定
6. `hw6_one_command.py` ★★★★ — 一条命令从零复现全部实验（挑战）

### F 大项目 `emr/`（汇总）

把 S0–S12 的代码收敛成一个**可安装包**（不是把 13 个目录塞进 git）：

```
emr/
├── __init__.py            # 版本、公开 API（make_env / make_planner / evaluate）
├── __main__.py            # CLI：python -m emr {demo,train,eval,report,verify,replay}
├── core/                  # contract.py  geometry.py  grid.py  records.py
├── sim/                   # ddsim.py  world.py  mapgen.py  pedestrians.py
├── sensing/               # lidar.py  camera.py  noise.py  obs_builder.py
├── control/               # pid.py  pure_pursuit.py  safety.py  tracker.py
├── planning/              # astar.py  smooth.py  dwa.py  local.py
├── learning/              # nav_env.py  reward.py  train.py  evaluate.py  model.py
├── evaluation/            # metrics.py  stats.py  benchmark.py  figures.py
├── app/                   # regions.py  tasks.py  fsm.py
└── cli/                   # 子命令实现
```

**交付附加物：** `README.md`（单文件讲清架构/数据流/如何复现/如何扩展）、`RUNBOOK.md`（每条命令 + 预期输出）、`REPORT.md`（实验报告：方法/结果/消融/局限）、`DELIVERY.md`（验收矩阵）、`面试准备/`（20 问 + 主线讲稿）、`run_all.py`（一键复现全部图表与数字）。

---

## 7. 验收阈值（数字，`verify_*` 与 benchmark 都以本表为准）

> 这些是**开发目标，不是预先保证的结果**。达不到就在 §14 记录偏差与原因，不允许改测试集或改判据凑数。

| # | 指标 | 场景 | 目标 | 由谁验收 |
|---|---|---:|---:|---|
| 1 | 环境自检全绿 | S0 | 8/8 | `verify_stage0` |
| 2 | 地图生成合法率 | S1 | 100%（五约束） | `verify_stage1` |
| 3 | 单帧 LiDAR 耗时 | S2 | ≤ 2.0 ms（360 束，向量化） | `verify_stage2` |
| 4 | 观测构建耗时 | S2 | ≤ 0.5 ms | `verify_stage2` |
| 5 | 纯跟踪 + PID 跟踪误差 | S3 | 直线 RMSE ≤ 0.05 m，圆弧 ≤ 0.10 m | `verify_stage3` |
| 6 | A* 规划耗时 | S4 | ≤ 50 ms（12 m 图，8 邻域） | `verify_stage4` |
| 7 | A* 最优性 | S4 | 与 Dijkstra 路径长度差 ≤ 1e-6 | `verify_stage4` |
| 8 | DWA 单步耗时 | S5 | ≤ 15 ms | `verify_stage5` |
| 9 | DWA 成功率 | S5 easy/medium | ≥ 95% / ≥ 85% | `verify_stage5` |
| 10 | Gymnasium 合规 | S6 | `check_env` 全过 + 12 项自检 | `verify_stage6` |
| 11 | 环境吞吐 | S6 | ≥ 2000 步/s（单进程） | `verify_stage6` |
| 12 | PPO 简单场景成功率 | S7 easy | ≥ 90% | `verify_stage7` |
| 13 | PPO 训练成本 | S7 | quick preset ≤ 30 min（8 核 CPU） | `verify_stage7` |
| 14 | 动态场景成功率 | S8 hard | ≥ 75% | `verify_stage8` |
| 15 | 语义分割 IoU | S9 | ≥ 0.60（验证集，行人类 ≥ 0.45） | `verify_stage9` |
| 16 | 视觉关键场景差异 | S9 | 有语义 − 无语义 ≥ +15 个百分点 | `verify_stage9` |
| 17 | 统计工具正确性 | S10 | Wilson/bootstrap 与解析/库差 ≤ 1e-3 | `verify_stage10` |
| 18 | 评测规模 | S10 | 主表 ≥ 3 suite × 50 地图 × 5 策略 | `verify_stage10` |
| 19 | sim-to-sim 差距（可选） | S11 | 成功率差 ≤ 15 个百分点 | `verify_stage11` |
| 20 | 一键复现 | S12/F | `python -m emr report` 在干净环境 ≤ 20 min 出全部图表 | `verify_stage12` |

**主对比表（必须出现在 REPORT.md）：** 随机策略 / A*+纯跟踪 / DWA / PPO / PPO+shield / oracle(A*+完美跟踪) × {easy, medium, hard, dynamic} 的 成功率、碰撞率、路径效率、平均耗时、最小间距 P5、推理耗时。

---

## 8. 实验协议（谁都不许破）

1. **数据集：** `benchmark_v1` = easy(50) + medium(50) + hard(50) + dynamic(50)，种子 2000–2999；`demo` 用 9000–9099。
2. **调参与报告分离：** 一切超参/权重只在 train(0–999)/val(1000–1999) 上调；test 集只在最终报告跑一次。
3. **公平性：** 每个策略必须声明"它看到了什么"（真值位姿？全局地图？语义？），填进 §8 的输入信息表；不允许给 PPO 的信息少于 DWA。
4. **重复：** 每个 (策略, suite) 至少 50 回合；PPO 至少 3 个训练种子，报告 均值 ± 标准差。
5. **统计：** 主结论必须给 95% CI；两策略比较用**同一批地图**上的配对检验（McNemar）。
6. **负面结果照实写：** 如果 PPO 打不过 DWA，结论就是"在低维状态 + 2D 场景下 DWA 更强"，并给出原因分析（这是加分项）。
7. **可复现：** 每个数字必须能由 `run_all.py` 重跑得到；`results/` 里的 jsonl 是唯一事实来源。
8. **不许偷看：** 策略运行时禁止读取真值语义图/真值障碍速度；oracle 基线必须在结果里显式标注"用了真值"。

---

## 9. 工程规范

- **命名：** 目录/文件 `snake_case`；类 `PascalCase`；常量 `UPPER_SNAKE`；中文注释允许，标识符一律英文。
- **类型：** 公开函数必须有类型注解 + 中文 docstring（`Args/Returns/Raises` 三段）。
- **禁止：** 魔数（一律从 `contract.py` 取）、`print` 当日志（用 `logging`）、在库代码里 `sys.exit`、修改全局随机状态（必须显式 `np.random.default_rng(seed)`）。
- **依赖：** `numpy`、`scipy`、`matplotlib`、`pandas`、`opencv-python`、`gymnasium`、`stable-baselines3`、`torch`、`pyyaml`、`tqdm`、`pytest`。**不引入**：`pygame`、`PyQt`、ROS、Webots（S11 除外）、任何云端 API。
- **性能红线：** 单步 `env.step()` ≤ 5 ms；`raycast_batch` 向量化（禁止 360 次 Python 循环）。
- **测试：** 每阶段 `verify_stageN.py` 是"集成测试"；库函数另有 `tests/test_*.py`（pytest，≥ 3 个用例/模块）。
- **git：** 每完成一个阶段一次 commit（`S3: control + verify + homework`）；`outputs/` 只提交精选 2–4 张图；`models/*.zip` 不入 git（放 `models/.gitkeep` + 下载/重训说明）。

---

## 10. 文档规范

**阶段 README 骨架（固定十节）：**
`# 阶段 N：标题` → 你将得到什么 / 前置条件 / 预计耗时 → 原理（公式+图） → 代码走读（逐文件） → 动手步骤（编号命令） → 我踩过的坑 → 实验数据（表格，引用 outputs/ 图） → 验收清单（复选框 + 阈值） → 延伸阅读 → 下一阶段预告

**hw 骨架：**
```python
"""HWn：标题（难度 ★★☆）

对应教程：§X.X
目标：一句话
产出：outputs/hwN_xxx.png 与终端表格
"""
# 允许 import stageN_xxx 下的模块；禁止修改源码
def main() -> int:
    # TODO(1) ...
    raise NotImplementedError("还没做完：TODO(1)")
if __name__ == "__main__":
    sys.exit(main())
# SELF CHECK
# 1) ...
# 2) ...
# 3) ...
```

**答案骨架：** 每题 = 结论先行 → 原理/公式 → 完整代码 → 运行输出（贴真实数字）→ 常见错误 → 自评分标准。

---

## 11. 时间盒与执行状态

**读者侧（每周 12–15 h）：** 12 周。S0 第 1 周；S1–S2 第 2–3 周；S3–S4 第 4–5 周；S5 第 6 周；S6 第 7 周；S7 第 8–9 周；S8 第 10 周；S9 第 11 周；S10–S12 + F 第 12–13 周。**S11 不计入。**

**仓库侧（我这一侧的执行状态）：**

| 阶段 | 代码 | 教程 | 作业+答案 | verify 通过 |
|---|:--:|:--:|:--:|:--:|
| S0 | ⬜ | ⬜ | ⬜ | ⬜ |
| S1 | ⬜ | ⬜ | ⬜ | ⬜ |
| S2 | ⬜ | ⬜ | ⬜ | ⬜ |
| S3 | ⬜ | ⬜ | ⬜ | ⬜ |
| S4 | ⬜ | ⬜ | ⬜ | ⬜ |
| S5 | ⬜ | ⬜ | ⬜ | ⬜ |
| S6 | ⬜ | ⬜ | ⬜ | ⬜ |
| S7 | ⬜ | ⬜ | ⬜ | ⬜ |
| S8 | ⬜ | ⬜ | ⬜ | ⬜ |
| S9 | ⬜ | ⬜ | ⬜ | ⬜ |
| S10 | ⬜ | ⬜ | ⬜ | ⬜ |
| S11 | ⛔ | ⛔ | ⛔ | ⛔ |
| S12 | ⬜ | ⬜ | ⬜ | ⬜ |
| F | ⬜ | ⬜ | — | ⬜ |

> 图例：⬜ 未开始 ｜ 🟨 进行中 ｜ ✅ 完成 ｜ ⛔ 默认跳过（可选）

---

## 12. 风险与应对

| 风险 | 早期信号 | 应对 |
|---|---|---|
| PPO 不收敛 | 200k 步后成功率 < 30% | 先回 S5：DWA 能过说明环境没问题；再查观测归一化/奖励尺度/`ACTION_REPEAT`；最后才加步数 |
| PPO 打不过 DWA | 简单场景两者就差 10 pt | **这是可接受的结论**；重点转向"何时/为何"，把 S8 的密度×速度热力图做成主结果 |
| 仿真过慢 | `env.step` > 10 ms | 向量化 raycast、降低 `R_MAX`、缓存静态地图的 EDT、numba 不做（避免新依赖），先优化到 2 ms |
| 视觉模型学不动 | IoU < 0.4 且不涨 | 缩小输入（96×96→64×64）、加深类别权重、先做二分类（行人/非行人） |
| 作业写不完 | 某阶段 HW 超过 2 天 | 作业可跳过但**必须在 README 标注"未完成"**；不影响后续阶段（作业是学习工具，不是依赖） |
| 范围膨胀 | 想加 VLM/LLM/真机 | 一律进 §14 的"后置清单"，不进主线 |
| test 集泄漏 | 报告数字异常好 | `benchmark.py` 强制校验种子区间，越界直接 `raise` |

---

## 13. 交付清单

- [ ] 13 个阶段目录，每阶段 = README + 代码 + verify + 6 作业 + 提示 + 答案
- [ ] `emr/` 可安装包 + CLI（`demo/train/eval/report/verify/replay`）
- [ ] `benchmark_v1`（200 张地图 / 4 suite）与全部 `results/*.jsonl`
- [ ] `REPORT.md`：主对比表、消融、热力图、失败分类学、局限
- [ ] `RUNBOOK.md`：每条命令 + 预期输出 + 耗时
- [ ] `DELIVERY.md`：验收矩阵（20 条阈值逐条打勾）
- [ ] `面试准备/`：主线讲稿 + 20 问 + 5 张"能讲 5 分钟"的图
- [ ] `run_all.py`：一键复现全部数字与图
- [ ] 演示视频脚本 `scripts/record_demo.py`（OpenCV 写 mp4）
- [ ] 预训练模型（small/full）+ 训练日志 + 种子说明

---

## 14. 变更记录

| 日期 | 版本 | 变更 | 原因 |
|---|---|---|---|
| 2026-11-29 | v2.0 | 建立本基线；A–E 五项修正（去 Webots 硬依赖、教程形态、帧堆叠、数字验收、接口契约）；确定 13 阶段 + F | 见 §1 |

**后置清单（明确不做，别在主线里提）：** 真机部署 / sim-to-real / ROS2 / VLA 端到端 / 激光 SLAM / 多机器人 / 3D LiDAR。
