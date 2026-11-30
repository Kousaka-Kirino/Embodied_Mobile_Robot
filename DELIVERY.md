# DELIVERY · 具身移动机器人 13 阶段教程

> 一页纸版本：[`交付材料/04_一页纸.md`](交付材料/04_一页纸.md) ｜ 数字权威：[`REPORT.md`](REPORT.md)
> 口径：所有成功率都是 **test 集**（4 档 × 20 张 = 80 张地图，种子 2000–2019），不是训练集、不是验证集。

---

## 1. 这是什么

一个从零实现、逐阶段验收的**具身移动机器人教程仓库**：13 个阶段，从积分器与栅格地图开始，
经过感知、控制、全局/局部规划、Gymnasium 环境、PPO 与行为克隆、动态行人、视觉语义分割、
评测统计、Webots 接口契约，最后到中文指令驱动整条链路就地到达。

它的组织原则只有一条：**每个阶段都要有一个能跑的验收脚本，每个结论都要能追到一行输出**。
所以 13 个阶段共 236 项检查、78 道分层作业（含答案），全部结论都能在 `REPORT.md` 或
`stage*/outputs/*_report.txt` 里找到原文，没有一个数字是「大概」。

规模：169 个 Python 文件、39,451 行（约 3.9 万行；含 78 道作业骨架）；纯 NumPy + PyTorch（只在阶段 7/9 用到），
Windows 原生，无 ROS、无 Gazebo、不需要 GPU，`python verify_all.py` 约 3 分钟（实测墙钟 164 s）跑完全部 13 阶段。

**它不是什么**：不是产品，不是 SOTA 复现，没有真机，也没有在 Webots 里真正跑过一次
（第 11 阶段只验接口契约）。这三条在 §5 里逐条写清。

---

## 2. 关键数字

| 数字 | 值 | 出处 |
| --- | --- | --- |
| DWA 到达率 | **91.2%**（73/80，Wilson 区间 83.0–95.7） | `runs/bench_main.json`；`REPORT.md` §3 |
| A*+纯跟踪 | **80.0%**（64/80，区间 70.0–87.3） | 同上 |
| 纯跟踪 | **75.0%**（60/80，区间 64.5–83.2） | 同上 |
| PPO（满额 200 万步 + BC 预热） | **43.8%**（35/80，区间 33.4–54.7）；easy **55%** | 同上；**未超过 DWA** |
| PPO + 安全层 | **53.8%**（43/80，区间 42.9–64.3）；碰撞率 37.5% → 11.2% | 同上；安全层在会撞的策略上才值钱 |
| DWA 闭环 | **12/12** 到达，路程/最优 0.94×，最小净空 0.269 m | `stage5_dwa/outputs/stage5_report.txt:52–55` |
| DWA 单拍耗时 | **0.34 ms**（p95 0.58），预算 15 ms | `REPORT.md` §4.6；负载下实测过 0.478 |
| 视觉：激光看不到的椅子 | 盲走 **0% 成功 / 100% 撞**；视觉 **100% / 0%**（10 张图） | `stage9_vision/outputs/stage9_report.txt:26–29` |
| 安全层（BC） | 撞墙率 **60% → 15%**，成功率 40% 不变 | `runs/shield_check.json` |
| 语言指令 | 四区域 **4/4** 到达（8.3 / 21.3 / 13.1 / 25.4 s） | `stage12_language/outputs/stage12_report.txt:27–28` |
| 工程规模 | 13 阶段 / **236** 项 PASS / **78** 道作业 | 13 个 `*_report.txt` 的 `[PASS]` 行数之和 |

> 验证集上 PPO 最高 **80%**（`runs/v9_sweep.json`，20 个 checkpoint 里 1.4M 步那个），
> 那是**用验证集挑 checkpoint 挑出来的**，有选择偏差；同一份权重在 test easy 上是 55%，
> 四档合并 43.8%。所以对外只报 test 的数字（`REPORT.md` §4.8 有完整三段对比）。

---

## 3. 怎么跑

### 3.1 三分钟

```bash
pip install -r requirements.txt
python verify_all.py                 # 13 阶段 236 项，约 3 分钟
python -m emr demo --seed 2001       # 四条中文指令 → 到达，出 2×2 图
```

`python -m emr demo` 的产物即 [`stage12_language/outputs/stage12_demo.png`](stage12_language/outputs/stage12_demo.png)：
四个区域、紫色轨迹、绿色星标，每格标着「83 拍 / 8.3 s / 3.9 m」这样的数。

### 3.2 全套验收

```bash
python verify_all.py                 # 13 阶段全跑
python verify_all.py --only 4 7 9    # 只跑第 4、7、9 阶段
python verify_all.py --list          # 看阶段清单
```

每个阶段的验收命令、耗时、期望输出都在 [`RUNBOOK.md`](RUNBOOK.md) 的表格里（第 98–112 行）。
阶段 11 必须带 `--dry-run`——它验的是契约，不是「跑过 Webots」。

### 3.3 重跑主表（§2 那张）

```bash
python tools/bench_main.py --n 20                        # 7 策略 × 4 档 × 20 张 ≈ 9 分钟
python tools/bench_main.py --n 20 --suites easy50 hard50
```

结果写 `runs/bench_main.json`，字段 `policy / suite / seed / outcome / t / steps / travelled /
min_clearance`，可以直接拿去做 Wilson 区间和 McNemar（`stage10_eval/stats.py`）。

### 3.4 单看一个阶段

```bash
python -m stage5_dwa.verify_stage5       # 30 项，约 7 s
python -m stage9_vision.verify_stage9    # 18 项，约 42 s
python -m emr navi --seed 2001 --policy dwa
python -m emr report --n 20              # easy 档三策略重跑，图 + 表（不是上面那张 7×80 主表）
```

---

## 4. 目录

```
Embodied_Mobile_Robot/
├── DELIVERY.md            ← 本文件
├── README.md              教程入口：13 阶段导读、怎么学、为什么这么设计
├── RUNBOOK.md             每个阶段的命令、耗时、期望输出、常见报错
├── ENVIRONMENT.md         机器指纹、Python 版本、153 个配置常量
├── REPORT.md              数字权威：主表、边界清单、失败分析
├── 写作规范.md            文档与代码风格（本套交付材料按它写）
├── verify_all.py          13 阶段一键验收
├── requirements.txt       numpy / torch / gymnasium / matplotlib / pillow
│
├── stage0_env/            0 运动学与仿真：差速模型、RK4、常量表
├── stage1_maps/           1 栅格地图：生成、四档难度、距离场、拓扑图
├── stage2_perception/     2 感知：360 束激光、噪声、BEV 语义、123 维观测
├── stage3_control/        3 控制：PID 抗饱和、纯跟踪、安全层
├── stage4_astar/          4 全局规划：A*、膨胀、拉直、代价一致
├── stage5_dwa/            5 局部规划：DWA 窗口/采样/打分，12 图闭环
├── stage6_env/            6 环境：Gymnasium 封装、回合判据、奖励
├── stage7_ppo/            7 学习：BC 温启动、PPO、向量化、健康检查
├── stage8_dynamic/        8 动态障碍：行人、SocialDWA、失败分类
├── stage9_vision/         9 视觉语义：小 U-Net、融合、椅子场景
├── stage10_eval/         10 评测：Wilson / McNemar / bootstrap / 主表
├── stage11_webots/       11 Webots 契约：PROTO、场景、桥、控制器（未实跑）
├── stage12_language/     12 语言：区域解析、状态机、四指令演示
│
├── emr/                   对外入口：api / cli（map|navi|demo|eval|report）
├── models/                PPO 与 BC 权重（ppo_best.zip 是主表用的那个）
├── runs/                  评测原始数据（bench_main.json、v8_sweep.json、shield_check.json）
├── tools/                 bench_main.py（主表）、sweep_checkpoints.py（12 个 checkpoint 扫描）
├── 交付材料/              ← 本套材料（索引见 00_材料索引.md）
└── 面试准备/              逐阶段问答笔记（另一套，互补）
```

---

## 5. 边界（如实写）

**① 没跑过 Webots，只验契约。**
第 11 阶段产出 PROTO 文本、场景、桥、控制器四件东西，验的是 18 项「不报错但会错」的契约：
单位、时间步（20 ms）、束序（重排后误差 0.501°，不重排会差到 45°）、轮速符号、
fov=270° 时 89 束是物理盲区。`stage11_webots/controller.py` **从未在 Webots 进程里执行过**，
任何「Webots 仿真跑通」的说法都是错的。

**② PPO 没超过 DWA。**
同一张表上 43.8% vs 91%。`REPORT.md` §7 给的原因是「低维观测 + 2D 走廊里 DWA 的归纳偏置接近最优」；
我自己的补充是奖励塑形把「绕远但安全」和「抄近道但擦边」压平了。**满额 200 万步也没救回来**：
验证集从 70% 爬到 80%，test 只有 55%（easy）／43.8%（四档），多训的 80 万步换来的点数全被选择偏差吃掉。
另外，安全层也不是「加上就提升」：在旧 v8（失败以超时为主）上它让 easy 从 35% 掉到 30%；换成 v9（碰撞 37.5%）后才变成 44% → 54%、碰撞降到 11.2%（`REPORT.md` §5.4）。**它换的是「撞」不换「到」。**

**③ 语言层是规则解析。**
`stage12_language/language.py:102` 的 `parse_command` 是 12 条模式的正则/词典匹配，
加一个状态机；四区域 4/4 到达，但换个说法就走 `bad_intent` 分支。不是大模型，不是语义理解。

**另外两条也要主动说：**
- 地图是**程序生成**的四档（障碍密度、走廊宽度、行人数），不是真实建筑；能回答「A 比 B 强多少」，
  不能回答「在你们仓库里能不能跑」。
- 视觉那 100% 的样本只有 **10 张图**，区间下界约 72%；分割是自标注数据训的 10 万参数小网络
  （mIoU 0.719，目标类只有 0.049）。它证明的是融合链路通了，不是视觉泛化。

---

## 6. 四个必答追问

**Q1：为什么不用 ROS2 / Nav2？**
为了「每个数字都能读懂」，也因为课程环境是 Windows 原生。代价是真机迁移要重写接口，
所以我单独做了第 11 阶段的契约验收，而不是假装跑通。可迁移的部分在
`交付材料/01_架构说明.md` §7 里按改动量排过序。

**Q2：91% 可信吗？样本量多少？**
80 张 test 地图、每张一回合、种子 2000–2019，Wilson 区间 83.0–95.7。
80 个样本能区分「80 分」和「50 分」量级的差，区分不了 91% 和 93%。

**Q3：PPO 为什么输？那个 80% 又是怎么回事？**
输在观测表征与样本效率，不在算法本身。80% 是验证集上 20 个 checkpoint 里挑的最大值（1.4M 步），
同一份权重在 test easy 20 张上是 55%、四档 80 张是 43.8%——差值是选择偏差加难度分布，不是噪声。
所以对外只报 test 的 43.8%（95% 区间 [33.4, 54.7]）。

**Q4：这套东西有多少能搬到真机？**
方法能搬：频率契约（50 Hz 物理 / 10 Hz 决策、5 步 = 1 拍）、失败分类、区间与配对检验、
契约式验收。数字不能搬：所有成功率都绑定这台机器、这套仿真、这批种子。

---

## 7. 交付材料

| 文件 | 用途 | 篇幅 |
| --- | --- | --- |
| [`交付材料/00_材料索引.md`](交付材料/00_材料索引.md) | 每个文件给谁看、读多久 | 88 行 |
| [`交付材料/01_架构说明.md`](交付材料/01_架构说明.md) | 分层图、数据流、频率、逐层关键文件 | 245 行 |
| [`交付材料/02_简历条目.md`](交付材料/02_简历条目.md) | 3 条项目描述 + 数字怎么查 + 不要写的话 | 105 行 |
| [`交付材料/03_复试陈述与问答.md`](交付材料/03_复试陈述与问答.md) | 5 分钟逐字稿（886 字）+ 12 问 | 142 行 |
| [`交付材料/04_一页纸.md`](交付材料/04_一页纸.md) | A4 打印一页：定位、六个数字、三边界 | 44 行 |

最高的那条数字与最容易被追问穿的那条（视觉 0% → 100%），都在
`交付材料/02_简历条目.md` §4 里写明了「怎么答才不被打穿」。
