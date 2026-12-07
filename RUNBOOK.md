# RUNBOOK：怎么跑，跑出来该是什么样

> 这份文件只回答一个问题：**在你这台机器上，从零到看见结果，每一步敲什么、等多久、应该看到什么。**
> 讲原理的部分在顶层 `README.md` 和各阶段的 `README.md`；数字的来源在 `REPORT.md`。

---

## 0. 前置条件

```powershell
conda create -n emr python=3.11 -y
conda activate emr
pip install -r requirements.txt
```

验收这一步：

```powershell
python env_check.py
```

应该看到 `[OK] 已写入 ...ENVIRONMENT.md`。如果打印 `[XX] 缺必需依赖`，回到 `pip install -r requirements.txt`。

> Windows 上这几个脚本都写中文，**PowerShell 默认编码会让中文变成乱码**。跑之前先执行：
>
> ```powershell
> $env:PYTHONIOENCODING='utf-8'; [Console]::OutputEncoding=[Text.Encoding]::UTF8
> ```
>
> 或者用 Windows Terminal（默认 UTF-8）。这不是代码问题，是控制台代码页问题。

---

## 1. 三分钟：看它跑起来

```powershell
python -m emr demo --seed 2001
```

它做四件事：生成一张 easy 地图 → 把地图切成厨房 / 客厅 / 卧室 / 书房四个语义区域 →
依次执行「去厨房」「到客厅去」「去卧室」「去书房」→ 打印一张执行表并写两张图。

预期输出（节选）：

```
[1/4] 去厨房     parse → plan → drive → arrived   8.3 s
[2/4] 到客厅去   parse → plan → drive → arrived  21.3 s
[3/4] 去卧室     parse → plan → drive → arrived  13.1 s
[4/4] 去书房     parse → plan → drive → arrived  25.4 s
```

产物在 `stage12_language/outputs/`：`stage12_zones.png`（四块颜色 + 指令复盘的 2×2 图）。

> 这四条的用时和地图种子绑定。换种子（`--seed 2002`）用时和路线都会变，但「4/4 到达」应当保持。

---

## 2. 一次跑完全部验收

```powershell
python verify_all.py
```

它按阶段顺序跑 13 个 `verify_stageN`，打印一张表：

```
==============================================================================
全仓验收：13 个阶段
==============================================================================
阶段        通过    失败        耗时  模块
------------------------------------------------------------------------------
  0 OK     12     0      1.3s  stage0_env.verify_stage0
  1 OK     13     0      8.0s  stage1_maps.verify_stage1
  2 OK     14     0      3.1s  stage2_perception.verify_stage2
  3 OK     27     0      3.1s  stage3_control.verify_stage3
  4 OK     16     0      8.6s  stage4_astar.verify_stage4
  5 OK     30     0      6.5s  stage5_dwa.verify_stage5
  6 OK     20     0      9.3s  stage6_env.verify_stage6
  7 OK     14     0     14.9s  stage7_ppo.verify_stage7
  8 OK     15     0     41.1s  stage8_dynamic.verify_stage8
  9 OK     18     0     41.6s  stage9_vision.verify_stage9
 10 OK     18     0     18.1s  stage10_eval.verify_stage10
 11 OK     18     0      2.4s  stage11_webots.verify_stage11
 12 OK     24     0     27.6s  stage12_language.verify_stage12
------------------------------------------------------------------------------
总计 13 个阶段全部通过，墙钟 219.9 s
```

> 同一台机器上另几次是 156.2 s、150.9 s 与 206.5 s；表里每行也会跟着浮 5–15%（墙钟随负载变）。项数与 PASS/FAIL 不会变。
> 阶段 12 的 27.6 s 里有约 13 s 是第一次加载 CLIP 权重与编码 12 块区域；模型已在磁盘缓存，不会重复下载。
> 计时类检查（雷达单帧、DWA 单拍、环境吞吐）已改成「多轮取最好一轮」，机器忙不会再把它们判红。

- 退出码 `0` = 全过；`1` = 有阶段失败。
- 它还会对比「实际项数 vs 期望项数」：删了检查项、或汇总行坏掉，都会判失败——防止「检查变少了但全绿」的假通过。
- 只想跑某几个：`python verify_all.py --only 4 7 9`。
- 每个阶段的具体判据和实测值在 `stageN_*/outputs/stageN_report.txt`，图在同目录。

---

## 3. 每个阶段单独跑

| 阶段 | 命令 | 典型耗时 | 通过后应该看到 |
| --- | --- | --- | --- |
| 0 运动学 | `python -m stage0_env.verify_stage0` | 1 s | 12 项全 PASS；`stage0_trajectories.png` 三联图 |
| 1 栅格地图 | `python -m stage1_maps.build_maps`（生成缓存，10 s）<br>`python -m stage1_maps.verify_stage1` | 8 s | 13 项；四档各 50 张全合法 |
| 2 感知 | `python -m stage2_perception.verify_stage2` | 3 s | 14 项；雷达/语义图/123 维观测 |
| 3 控制 | `python -m stage3_control.verify_stage3` | 3 s | 27 项；PID 抗饱和、纯跟踪、安全层 |
| 4 全局规划 | `python -m stage4_astar.verify_stage4` | 9 s | 16 项；A* 与 Dijkstra 代价一致 |
| 5 局部规划 | `python -m stage5_dwa.verify_stage5` | 7 s | 30 项；12 张图闭环全到达 |
| 6 Gym 环境 | `python -m stage6_env.verify_stage6` | 9 s | 20 项；`check_env` 通过 |
| 7 强化学习 | `python -m stage7_ppo.verify_stage7` | 15 s | 14 项；BC 与温启动权重对齐 |
| 8 动态障碍 | `python -m stage8_dynamic.verify_stage8` | 41 s | 15 项；crossing 撞人率对比 |
| 9 视觉语义 | `python -m stage9_vision.verify_stage9` | 42 s | 18 项；0% → 100% |
| 10 评测方法 | `python -m stage10_eval.verify_stage10` | 18 s | 18 项；Wilson / McNemar / 主表 |
| 11 Webots 契约 | `python -m stage11_webots.verify_stage11 --dry-run` | 2 s | 18 项；不打桩成「跑过 Webots」 |
| 12 语言指令 | `python -m stage12_language.verify_stage12` | 28 s | 24 项；四条指令全到达；CLIP 房型识别 97.9%/100% |

> 第 1 阶段的 `build_maps` 会往 `stage1_maps/outputs/_cache/` 写 1.3 MB 地图缓存。
> 不跑也能过验收（verify 会按需生成 50 张），只是每次多花几秒。

---

## 4. 训练怎么复现

训练是唯一「不是几秒钟」的部分。**两种预算，都只要 CPU**：

### 4.1 行为克隆（约 4 分钟）

```powershell
# 1) 采集专家演示：DWA 跑 6 万步，约 3 分钟
python -m stage7_ppo.imitation --collect --steps 60000

# 2) 训练 BC 网络：30 个 epoch，约 10 秒
python -m stage7_ppo.imitation --train --epochs 30

# 3) 单独评测 BC（20 张 easy 图）
python -m stage7_ppo.imitation --evaluate --n 20
```

预期：采集 264 个回合、DWA 到达 250 次（95%）；BC 的 val MSE ≈ 0.005；
BC 单独评测成功率 **40%**、撞墙 **60%**——这是教程里要讲的「分布漂移」现象，不是 bug。

### 4.2 PPO 温启动（约 40 分钟跑 60 万步）

```powershell
python -m stage7_ppo.train --preset quick --n-envs 8 --difficulty easy `
    --warm-start models/bc_policy.pt --lr 3e-4 --out models/ppo_mine
```

- `--preset quick` = 60 万步；`--preset full` = 200 万步（满额约 51 分钟：8 worker、650 步/秒、3,076 s，日志 `runs/train_v9.log`）。
- 每 10 万步存一个 checkpoint 到 `models/checkpoints/`。
- 曲线写到 `runs/ppo_<preset>.csv`，每 2 万步一行。
- **不要用 14 个 worker**：Windows 上每个子进程都会重新加载 torch/CUDA DLL，14 个会撞
  `WinError 1455 页面文件太小`。8 个是这台机器的实测上限。

`models/` 是训练产物目录，**默认不入库**。如果你拿到的副本里带了 `models/ppo_best.zip`
（v9 的 1.4M 步 checkpoint，val 80%），不用重训也能跑第 7 / 10 阶段的验收和报告；
没有的话，按 4.1–4.3 训练一遍（BC 约 4 分钟 + PPO 约 51 分钟 + 分割约 1 分钟），
或者只跑 `tools/bench_main.py` 的非学习策略——它发现权重缺失会自动跳过 ppo / ppo_shield。

第 7 阶段的验收**不依赖预训练权重**：`models/bc_policy.pt` 不存在时，它用同结构的随机权重
把"加载 / 确定性 / 暖启动搬运 / 层数校验"这四件事测掉，只是不测精度。

### 4.3 分割网络（约 1 分钟）

```powershell
python -m stage9_vision.train --epochs 20
```

预期 mIoU ≈ 0.72、家具 IoU ≈ 0.87、行人 IoU ≈ 0.72，权重写到 `stage9_vision/weights/sem_seg.pt`。

---

## 5. 主表与报告

```powershell
# 冒烟版（每档 3 张图，约 5 秒）——用来确认整条链路没坏，不是主表
python -m emr report --quick

# 主表（7 策略 × 4 档 × 20 张，约 9 分钟单进程）
python tools/bench_main.py --n 20
```

`emr report` 的产物在 `outputs/report/`：`report_table.md`（**只是 n=3 的冒烟表**）、
`report_summary.json`、`report_maps.png`、`report_nav.png`、`report_lang.png`。

**真正的主表**是 `python tools/bench_main.py` 写的 `runs/bench_main.json` + `runs/bench_main.log`，
`REPORT.md` §3 那张表就是它。两者不要混：`emr report` 的 n=3 只能证明「跑通了」，
成功率 100% / 67% / 100% 是三个样本的噪声，**不能拿去当结论**。

---

## 6. 常见坑速查

| 症状 | 原因 | 改法 |
| --- | --- | --- |
| 中文输出是 `锟斤拷` 或乱码 | PowerShell 控制台不是 UTF-8 | 先 `$env:PYTHONIOENCODING='utf-8'; [Console]::OutputEncoding=[Text.Encoding]::UTF8` |
| 图里中文变成方框 | matplotlib 没找到中文字体 | 所有出图都走 `stage0_env.plotting.setup_matplotlib()`，别自己 `plt.rcParams` |
| `UnicodeDecodeError` 读 `npz` | 用了 `np.load` 默认编码读含中文的键 | 统一用 `stage1_maps.grid.GridMap.load()` / `BenchResult.from_dict()` |
| `WinError 1455 页面文件太小` | `SubprocVecEnv` worker 太多，每个都加载 torch | `--n-envs 8`，别超过 8 |
| `cv2.imwrite` 静默失败（图没生成） | Windows 中文路径 | 用 `cv2.imencode(...).tofile(path)`，仓库里 `save_figure` 已处理 |
| 同一 seed 换进程后地图变了 | 用了内置 `hash(str)` 派生种子（受 `PYTHONHASHSEED` 影响） | 只用 `SPLITS` / `zlib.crc32` / 整数字面量派生 |
| 训练一开始就 `stuck` 收场 | 奖励塑形用了折扣差 `γφ(s')−φ(s)`，不动反而赚 | 已改 `R_PROGRESS_GAMMA=1.0`；别再改回去 |
| PPO 温启动后立刻崩 | `log_std_init` 默认 0 → 动作 std=1.0，把 BC 均值盖住 | 已改 `PPO_LOG_STD_INIT=-1.5` |
| `python -m emr` 报 `ModuleNotFoundError` | 不在仓库根目录 | `cd` 到仓库根再跑（所有 `-m` 都依赖 cwd） |
| 验收里的耗时忽快忽慢 | 同机还有其他任务（另开训练/文档代理） | 耗时段落写的是区间，判据留了 2–3 倍余量 |
| `verify_all.py` 只有吞吐项红，别的全绿 | 同一份代码在这台机器上从 250 到 640 步/秒都测到过 | 吞吐的**门限**是 `PERF_ENV_SPS_FLOOR=150`（只抓数量级回归），`PERF_ENV_SPS=300` 只是目标值；先重跑一次，再怀疑代码 |

---

## 7. 复现审计：哪些数字稳定，哪些会漂

**稳定（换机器也一样，或只差浮点末位）**

- 运动学误差（`8.9e-16`、`2.8e-11`）、A* 与 Dijkstra 的代价差（`1.07e-14`）、
  雷达与解析墙面的偏差（`1.95 cm`）、BEV 像素几何（`0 像素错`）。
- 所有「同种子两次逐位相同」类检查（差 `0.0e+00`）。
- 成功率、SPL、McNemar 的 b/c——**只要种子和代码不变，它们逐位不变**。

**会漂（但都在标注的区间内）**

- 墙钟耗时：雷达单帧 1.4 ms、DWA 单拍 0.34 ms、A* p50 12 ms、单环境吞吐 250–640 步/秒……
  这些是「同一台机器空载」的数字；并行跑别的任务、或者刚跑完一整天训练时，
  吞吐能掉到 250–300 步/秒（差两倍多），所以验收的门限取 150、目标值 300
  （见 `stage0_env/config.py` 的 `PERF_ENV_SPS` / `PERF_ENV_SPS_FLOOR`）。
- 训练曲线：CPU 占用不同 → 每秒步数不同，但**同样的步数下曲线形状一致**。
- 图的字节数、报告里的总耗时。

**恢复干净状态**

```powershell
# 只删缓存/产物，代码与权重不动
Remove-Item -Recurse -Force stage1_maps\outputs\_cache, outputs\report, runs\monitor -ErrorAction SilentlyContinue

# 想从零重训（会删掉仓库里预置的 PPO/BC 权重）
Remove-Item models\ppo_best.zip, models\bc_policy.pt -ErrorAction SilentlyContinue
```

---

## 8. 目录里哪些东西不入库

| 路径 | 内容 | 为什么不入库 |
| --- | --- | --- |
| `stage1_maps/outputs/_cache/` | 地图缓存 1.3 MB | 可由种子重新生成 |
| `models/checkpoints/` | 每 10 万步一个 zip，共 18 个 | 单个最大 5 MB，总量超限 |
| `runs/monitor/` | SB3 Monitor 的逐回合 csv | 训练过程的中间产物 |
| `runs/bc_demos.npz` | 6 万条演示（约 60 MB） | `imitation --collect` 可重生成 |
| `__pycache__/` | 字节码 | 标准忽略 |