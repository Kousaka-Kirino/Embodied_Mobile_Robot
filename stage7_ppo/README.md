# 阶段 7：让策略自己学 —— 从 15% 到 70%，以及两个把学习带偏的 bug

> **前置**：阶段 0–6 已完成。你能跑 `python -m stage6_env.verify_stage6`，
> 知道 123 维观测、`(v, ω)` 动作、5 种失败分类，也见过 DWA 在 easy 图上
> 稳定到达的样子。
>
> **这一阶段交付**：`stage7_ppo/` 下 6 个模块（环境包装、评测、体检、
> 行为克隆、训练入口、验收），一份 60,000 步的 DWA 示范集，
> 一个 32,642 参数的小策略，以及 3 条训练曲线（v4 / v6 / v8）。
>
> **时间预算**：采演示 192.5 s + 训 BC 9.0 s + 温启动 PPO 1.2M 步 2,181 s
> ≈ 40 分钟（8 个 worker、CPU）。只想跑通验收：约 3 分钟。
> 复现全部数字：约 45 分钟；**不需要 GPU**。
>
> **诚实边界**：标题里的 70% 是 30 张 easy **验证**图上的成绩；
> 同样这个 500k checkpoint，在 20 张没参与选择的 **test** 图上只有 40%。
> 这一阶段的正确结论不是「PPO 能到 70%」，而是
> 「修完两个 bug、加上 BC 预热，PPO 能从 15% 走到 val 70%，
> 但离计划里的 90% 还差得远，而且小验证集会把成绩吹高 30 个点」。
>
> **2026-11-30 补充（满额预算）**：后来按计划把预算加到 **200 万步**（v9，BC 温启动），
> 20 个 checkpoint 在 30 张 val 图上扫，最高 **80%**（1.4M 步），test easy 55%、四档 43.8%。
> 本阶段正文仍以 v8 为主线（它把两个 bug 的因果讲透）；v9 的完整记录见 `REPORT.md` §4.8。
> `models/ppo_best.zip` 已换成 v9 的 1.4M checkpoint。本章正文里出现的 70%、40%、12 个 checkpoint
> 都是**旧 v8 权重**的记录，不是当前 `ppo_best.zip` 的成绩。

学完这一阶段，你会做到：

1. 说清 **PBRS 的「最优策略不变」为什么在函数近似下失效**，
   并能用「年金」两个字解释「不动为什么是理性的」。
2. 从 `entropy_loss` 反推高斯策略的 σ，判断一条曲线是「探索收缩」
   还是「成功率震荡」——这两件事在 CSV 里长得很像。
3. 用 DWA 当老师采 6 万步演示，训一个 123→128→128→2 的 BC 网络，
   并把它**逐层搬进** SB3 的 PPO 策略网络（不是「重新初始化」）。
4. 读懂 `VecNormalize`、`SubprocVecEnv`、`CheckpointCallback` 各自
   在训练管线里负责什么，以及 Windows + `spawn` 为什么会把 14 个
   worker 打成 `WinError 1455`。
5. 用 30 张验证图 + Wilson 区间选 checkpoint，并解释为什么
   「选最好的那一版」会引入选择偏差。
6. 独立跑完 14 项验收，并说清每一项在防什么错。

---

## 0. 先看清楚我们在哪儿

### 0.1 前六个阶段给了什么

| 阶段 | 交付 | 对阶段 7 的意义 |
|------|------|-----------------|
| 0 | `config.py`、种子分区、常量唯一真源 | 所有超参从这里读，作业不许另写一份 |
| 1 | 差速底盘、运动学、`(v, ω)` 归一化 | 动作空间是 [−1,1]²，σ=1 等于乱撞 |
| 2 | 激光雷达、123 维观测 | PPO 的输入是低维向量，不是图像 |
| 3 | A* / 平滑 / Pure Pursuit | `evaluate.optimal_length` 的参考长度 |
| 4 | DWA、动态窗口 | 阶段 8 的老师，也是 BC 的数据源 |
| 5 | 课程地图、easy/mixed/hard | 训练与验证必须分难度、分种子 |
| 6 | `EMREnv`、奖励、5 种失败分类 | PPO 真正交互的环境 |

阶段 6 结束时，DWA 在 easy 图上能稳定到达；PPO 还没出场。
阶段 7 要回答的问题是：

> **在 123 维观测、2 维动作、奖励稀疏且带塑形的情况下，
> 从零开始的 PPO 到底能学到什么程度？**

答案不体面，但真实：纯 PPO 跑 400k 步，20 张 test 图只有 **15%**；
跑 1.5M 步到 **40%**，而且 `stuck` 占比随训练上升。
修完两个 bug、加上 BC 预热之后，val 30 张能到 **70%**，
但留出 test 只有 **40%**。

### 0.2 这一阶段的文件地图

```text
stage7_ppo/
├── __init__.py          # 包说明 + 公共导出（当前有 re-export 遮蔽问题，见 §8）
├── vec.py               # make_env / make_vec_env：Gymnasium → SB3 VecEnv
├── evaluate.py          # 固定种子集评测：成功率、SPL、失败分类
├── health.py            # HealthLog：每 20k 步抄指标 + 跑 5 张 val 图
├── imitation.py         # 采演示 → 训 BC → BCPolicy → warm_start_ppo
├── train.py             # 命令行入口：建模型、挂回调、训练、落盘
├── verify_stage7.py     # 14 项验收（只读，不许改）
├── outputs/
│   ├── stage7_report.txt
│   ├── stage7_curves.png
│   ├── stage7_bc.png
│   ├── stage7_model_eval.json
│   └── stage7_checkpoint_val_test.json
└── homework/            # 六道题 + 提示 + 答案
```

### 0.3 一次训练实际发生了什么

以 v8 为例（1.2M 步、8 个 worker、seed 0）：

```text
采 60,000 步 DWA 演示（192.5 s，264 回合，250 次到达）
        ↓
监督训练 BC 网络（30 epoch，9.0 s，val MSE 0.004946）
        ↓
把 BC 的前两层 + 动作头搬进 PPO（逐位相同，最大差 0.0）
        ↓
PPO 继续训练（lr 1e-4，log_std_init −1.5，8 worker，2,181 s）
        ↓
每 20k 步：抄 10 个训练指标 + 在 5 张 val 图上跑 5 局
        ↓
每 100k 步：存 checkpoint + VecNormalize 统计量
        ↓
训练结束：用 30 张 val 图扫 12 个 checkpoint，选 500k
        ↓
留出 20 张 test 图只跑一次：40%（8/20），Wilson [0.219, 0.613]
```

这条流水线里，**任何一步的「小聪明」都会在后面变成假数字**：
验证集选 checkpoint 会吹高成绩，5 张图的 val 会抖 ±30 个点，
BC 的验证 MSE 很小但闭环会撞墙。后面的章节逐条解释。

---

## 1. 为什么纯 PPO 学不会：两个 bug

### 1.1 bug 1：塑形折扣偏置，让「不动」变成年金

#### 现象

v4 是纯 PPO、400k 步、16 个 worker，训练曲线看起来很「健康」：
回合奖励从 −6.1 涨到 +24.4，回合长度从 96.6 涨到 469。
但 20 张 test 图只有 **15%（3/20）**，失败分类是
`timeout 45% + stuck 40%`——它不是不会走，是**学会了不走**。

v6 跑到 1.5M，成功率 **40%（8/20）**，`stuck` 仍然占 50%。
更刺眼的是：`stuck` 占比随训练**上升**，v4 在 380k 时到 50%，
v6 在 1.02M 时到 100%（5 张 val 图全 stuck）。

#### 公式

阶段 6 的塑形项原本是：

```text
r_progress(s, s') = k · ( γ · φ(s') − φ(s) )
φ(d) = −min(d, 30) / 30
k = 10, γ = 0.99
```

这是标准的 PBRS 形式。问题出在 `γ`：它既是**训练折扣**，
又被用在了**塑形项内部**。

原地不动时 `s' = s`，于是：

```text
r_stay = k · (γ − 1) · φ(d)
       = 10 · (−0.01) · (−d/30)
       = +d/300   （每步）
```

在 d=20 m 处，`r_stay = +0.0667/步`。全速前进一步走
`V_MAX · CONTROL_DT = 0.6 × 0.1 = 0.06 m`，塑形是：

```text
r_forward = 10 · (0.99 · φ(19.94) − φ(20))
          = 10 · (0.99 × (−0.664667) + 0.666667)
          = +0.08647
```

单步看，前进（+0.0865）确实高于不动（+0.0667），
所以这不是「贪心一步选错」。真正的问题是**年金**：

- 不动：+0.0667/步 × 600 步 = **+40.00**；
- 到达：塑形总和只有 **+17.74**（334 步，且到达后年金停止）。

再把步惩罚与终端奖励算进去（`R_STEP=−0.01`、到达 +15、超时 −5）：

| 配置 | 原地耗满 600 拍 | 全速到达 334 拍 | 差 |
|------|-----------------|-----------------|----|
| γ=0.99 | **+29.000** | **+29.404** | +0.404 |
| γ=1.00 | **−11.000** | **+18.327** | +29.327 |

γ=0.99 时，「耗到超时」和「到达」几乎同分。而到达需要连续 334 步
精确转向；在函数近似、观测噪声、探索噪声都在的情况下，
「原地不动」是一个**更容易被找到、且回报几乎不差**的局部最优。

#### 为什么旧注释写 +0.05

`config.py:253–256` 的注释写的是「不动 +0.067/步、前进 +0.05/步」。
那个 +0.05 是按旧的 `V_MAX=1.2`（甚至 1.5）算的；
当前 `V_MAX=0.60`、`CONTROL_DT=0.10`，全速一步只走 0.06 m，
前进塑形精确值是 **+0.020/步**，不是 +0.05。

数字变了，结论没变：**边际收益 +0.0198 远小于年金 +0.0667/步**。
这也是读源码时要注意的：注释里的数字会过期，常量才是真的。

#### 修法

```python
# stage0_env/config.py
R_PROGRESS_GAMMA = 1.0     # 塑形自己的折扣；与训练 GAMMA 解耦
```

`reward.py` 里改成不打折的势差：

```text
r_progress = k · ( φ(s') − φ(s) )
```

修完之后：

- 不动：严格 **0.000**（`φ(s)−φ(s)=0`）；
- 前进：每步 **+0.020**；
- 到达：塑形恒为 `k·|φ(d)| = 10 × 20/30 = +6.667`，与走了几步无关；
- 振荡：来回走净塑形为 0（势函数只看状态，不看路径）。

#### 一句话教训

> **PBRS 的「最优策略不变」是对精确值函数说的。**
> 函数近似下，`(1−γ)` 的偏置如果和 progress 同量级，
> 「不动」就是最优——因为它在领年金。

### 1.2 bug 2：探索噪声把 BC 的均值盖住了

#### 现象

修完塑形后，纯 PPO 仍然不稳。v7 试了温启动：20k 步 33%、
40k 步 17%、60k 步 0%、80k 步 0%——BC 学到的「会走」在 80k 步内
被打回原形，失败全是 timeout。

#### 公式

SB3 的 `MlpPolicy` 默认 `log_std_init = 0`，即动作标准差 `σ = e⁰ = 1.0`。
动作空间是 [−1,1]²，σ=1 意味着：

```text
v_norm ~ N(μ_v, 1.0)  →  约 32% 的样本落在 [−1,1] 之外（被 clip）
ω_norm ~ N(μ_ω, 1.0)  →  同样
```

BC 学到的均值 μ 大约是「前进 +0.8」，但每步叠一个 σ=1 的噪声，
实际执行的动作基本是均匀乱撞。策略梯度看到的回报与 μ 几乎无关，
于是它先把 μ 拉回 0（「反正噪声这么大，学均值没用」），
再把 σ 慢慢缩小——这就是 v7 前 80k 步成功率归零的机制。

证据在 CSV 里：v4 第一行 `entropy_loss = −2.8464`，反推
`H = 2lnσ + ln(2πe)`，得 **σ = 1.0043**。这不是「初始值接近 1」，
是「精确地 1」。

#### 修法

```python
# stage0_env/config.py
PPO_LOG_STD_INIT = -1.5    # σ = exp(−1.5) = 0.2231
```

只改初始噪声还不够：温启动之后如果还用 `PPO_LR=3e-4`，
BC 的权重会被 PPO 的梯度迅速冲掉。`train.py` 的规则是：

- 传了 `--warm-start` 且没显式给 `--lr` → 自动 `lr = 1e-4`，
  并打印「温启动默认学习率 1e-04」；
- 想改学习率必须显式 `--lr`，不要靠默认值猜。

#### 证据

`runs/train_bc_ppo.log` 是一次 800k 的反例：温启动 + 默认 σ + lr 3e-4，
20k 步 67%、40k 步 50%、60k 步 33%、80k 步 0%（全 timeout）、140k 步 0%。
BC 的均值被噪声和过大步长一起冲掉。

v8 把两件事都修了：`log_std_init=−1.5`、显式 `--lr 1e-4`。
20k 步就是 **67%**，260k 步到 **100%**（5 张 val 图）。

### 1.3 两个 bug 的对照

| | bug 1：塑形折扣 | bug 2：探索噪声 |
|---|---|---|
| 症状 | 奖励涨、成功率不涨；stuck 上升 | 温启动后成功率归零；熵项接近 0 |
| 根因 | `k(γφ'−φ)` 的不动项 +0.0667/步 | `log_std_init=0` → σ=1.0 |
| 证据 | 原地 +29.00 vs 到达 +29.40 | v4 首行熵 −2.8464 → σ=1.0043 |
| 修法 | `R_PROGRESS_GAMMA=1.0` | `PPO_LOG_STD_INIT=−1.5` + lr 1e-4 |
| 一句话 | 不动在领年金 | 噪声把均值盖住 |

---

## 2. 环境包装与并行：让 SB3 吃得下

### 2.1 为什么需要 `vec.py`

`EMREnv` 是 Gymnasium 接口：`reset()` 返回 `(obs, info)`，
`step()` 返回 5 元组。SB3 要的是 `VecEnv`：批量 `reset()` 返回
`(n_envs, obs_dim)`，`step()` 返回 4 元组，且每个子环境要能
**独立重置**。`vec.py` 就是这层适配器：

```python
def make_env(
    difficulty: str = "mixed",
    *,
    split: str = "train",
    map_seed: int | None = None,
    noise: bool = True,
    seed: int = 0,
    monitor_dir: Path | None = None,
) -> Callable[[], gym.Env]:
    """返回一个 thunk；SubprocVecEnv 会在子进程里调用它。"""
```

注意它返回的是**函数**，不是环境实例。Windows 用 `spawn` 启动子进程，
父进程里的环境对象不能 pickle 过去；只能把「怎么造环境」的代码
送过去，让子进程自己造。

`make_vec_env` 负责组装：

```python
venv = SubprocVecEnv([make_env(..., seed=seed + i) for i in range(n_envs)])
venv = VecNormalize(venv, norm_obs=False, norm_reward=True,
                    clip_reward=5.0, gamma=GAMMA)
```

三个细节：

- **`seed + i`**：每个 worker 拿不同地图，否则 8 个 worker 跑同一张图，
  梯度是 8 份重复样本。验收第 4 项就是查这个：3 个 worker 的地图种子
  必须是 `[850, 473, 837]` 这种互不相同的值。
- **`norm_obs=False`**：观测已经归一化到 [0,1]，再标准化会破坏
  「0 表示空、1 表示占」的语义。
- **`norm_reward=True`**：奖励尺度在 −10 到 +15 之间跳，
  不归一化会让价值损失抖；`clip_reward=5.0` 防止单个终端奖励
  把 running mean 拉爆。

### 2.2 Windows 上的 `WinError 1455`

第一次用 14 个 worker 时，训练起不来：

```text
OSError: [WinError 1455] 页面文件太小，无法完成操作。
```

根因不是内存不够，是 **`spawn` 的重新 import**：
每个子进程启动时要重新 import 主模块；如果主模块顶层
`import torch` / `from stable_baselines3 import PPO`，
14 个 worker 会各自加载一遍 CUDA DLL，把页面文件打满。

修法有三条，缺一不可：

1. 把 `HealthLog` 从 `train.py` 拆到 `health.py`——回调模块不 import torch；
2. `train.py` / `vec.py` 顶层只 import 轻量模块，SB3 与 torch
   放在函数内部**延迟 import**；
3. worker 数降到 **8**（这台机器的实际上限），不要再往上加。

验收第 11 项查的是 `HealthLog` 的 CSV 列与 fps；
它能在子进程里跑，正是因为 `health.py` 不依赖 torch。

### 2.3 吞吐：300 步/秒是门槛

验收第 13 项用 `process_time` 测单环境吞吐，5 段 × 100 步，取最好：

```text
最好 582 步/秒（门槛 300）
中位 457–582 步/秒（随负载变；三次 457 / 533 / 582）
5 段：冷启动 43–50，其余 427–582
```

第一段 43–50 步/秒是冷启动（import、第一次 reset、地图生成），
第二段起稳定在 420–582。**看吞吐要看「最好」而不是「平均」**，
否则冷启动会把结论拉低一半。

对比训练日志：v8 的 `train_fps=550.2`（8 worker、含 PPO 更新），
v4 是 608.1、v6 是 583.4。PPO 更新占比不高，瓶颈在环境步进。

---

## 3. 奖励与势函数：PBRS 的正确表述

### 3.1 奖励的五个部分

`stage6_env/reward.py` 里，一步奖励是：

```text
r = progress + step + action_rate + clearance + terminal
```

| 项 | 公式 | 量级 | 作用 |
|----|------|------|------|
| progress | `k·(γφ' − φ)`，默认 γ=1 | ±0.02/步 | 靠近目标 |
| step | `R_STEP = −0.01` | −0.01/步 | 催促 |
| action_rate | `−0.02·‖Δa‖²` | 0 到 −0.08 | 抑制抖舵 |
| clearance | `−0.05·max(0, 0.30−d_min)/0.30` | 0 到 −0.05 | 离墙远一点 |
| terminal | 到达 +15 / 碰撞 −10 / 超时或卡死 −5 | 一次性 | 结局 |

终端奖励是**稀疏**的：一个 600 步回合里，只有最后一步有 ±15/−10/−5。
PPO 能把稀疏终端信号传回前 600 步，靠的是价值网络 + GAE；
塑形项只是加速，不是替代。

### 3.2 PBRS 到底保证了什么

势函数塑形（potential-based reward shaping）的标准形式是：

```text
F(s, s') = γ · Φ(s') − Φ(s)
```

定理说：对**任意** Φ，加上 F 后的最优策略与原 MDP 相同。
证明的关键是「 telescoping 」：沿一条轨迹把 F 求和，

```text
Σ_t γ^t F(s_t, s_{t+1}) = γ^T Φ(s_T) − Φ(s_0)
```

中间项全部相消，只剩端点。端点与策略无关，所以策略排序不变。

但定理有两个前提：

1. **精确的值函数/回报**：相消是逐项精确的，不能有近似；
2. **Φ 只依赖状态**：不能依赖动作，也不能依赖「还剩多少步」。

阶段 6 的实现两个前提都踩了：

- 用 γ=0.99 的**折扣**去乘 Φ(s')，但 Φ 本身又是「距离的线性函数」；
  在函数近似下，`(1−γ)Φ` 这一项不会被完全相消，而是变成
  每步的常数偏置；
- Φ 在 30 m 处被截断（`min(d, 30)`），远处梯度为 0，
  势函数不再提供「靠近」的信号——这是另一个独立的问题。

### 3.3 折扣陷阱的完整推导

设 `Φ(d) = −d/30`，`d` 是到目标的距离。旧实现：

```text
F = k(γΦ(d') − Φ(d))
```

不动（d'=d）：

```text
F_stay = k(γ−1)Φ(d) = k(1−γ)·d/30
```

代入 k=10、γ=0.99：`F_stay = 0.00333·d`。
d=20 → +0.0667/步；d=30 → +0.100/步。

前进（d'=d−0.06）：

```text
F_fwd = k(γΦ(d−0.06) − Φ(d))
      = k(γ(Φ(d) + 0.06/30) − Φ(d))
      = F_stay + k·γ·0.06/30
      = F_stay + 0.0198
```

所以「前进 − 不动」恒等于 **+0.0198**，与 d 无关。
这个边际收益是正的，但它**买不到年金**：不动可以领 600 步，
到达只能领 334 步，而且到达后年金归零。

把「年金」写成公式：

```text
V_linger ≈ 600 · (F_stay − 0.01) − 5
V_reach  ≈ 334 · (F_stay + 0.0198 − 0.01) + 15
```

d=20 时分别是 +29.00 与 +29.40。差 0.4，在价值网络的估计误差之内。

修成 `R_PROGRESS_GAMMA=1.0` 之后：

```text
F_stay = 0
F_fwd  = k·0.06/30 = +0.020
V_linger = 600·(−0.01) − 5 = −11.0
V_reach  = 10·(20/30) + 334·(−0.01) + 15 = +18.33
```

差 29.3，方向明确。

### 3.4 代码走读

`stage6_env/reward.py` 的 `potential` 与 `progress`：

```python
def potential(distance: float, *, cap: float = PHI_DISTANCE_CAP) -> float:
    d = min(max(distance, 0.0), cap)
    return -d / cap


def progress(prev_distance: float, new_distance: float, *,
             gamma: float = R_PROGRESS_GAMMA) -> float:
    return R_PROGRESS_SCALE * (
        gamma * potential(new_distance) - potential(prev_distance)
    )
```

`gamma` 的默认值是 `R_PROGRESS_GAMMA`（现在是 1.0），**不是** `GAMMA`。
这两个常量必须分开：训练折扣控制「未来多重要」，
塑形折扣控制「势差打不打折」。把它们绑在一起，就是 bug 1。

作业 hwk 1 会让你把这张表手算一遍；答案里的终端输出与本节数字逐位一致。

---

## 4. 行为克隆预热：先让 DWA 当老师

### 4.1 采集：60,000 步，95% 到达

`imitation.py` 的 `collect_demonstrations` 直接让 `DwaPolicy` 在
easy 图上跑，把 `(obs, act)` 原样存进 `runs/bc_demos.npz`：

```python
def collect_demonstrations(steps=BC_STEPS, *, difficulty="easy",
                           seed=TRAIN_SEED, verbose=True) -> dict:
    ...
```

实测（`runs/bc_collect.log`）：

```text
60,000 步 / 264 回合 / 到达 250 次（95%）/ 192.5 s / 311.7 步/秒
```

264 回合里只有 14 次没到达，大多是窄缝里 DWA 自己也卡住。
这 14 次也被存进数据集——**老师的失败样本也是数据**，
只是占比很小，不影响 BC 的均值。

为什么是 60,000 步而不是 600,000？

- 123 维观测、2 维动作，网络只有 3 层；6 万样本已经能覆盖
  easy 图的主要状态；
- 采得越多，BC 越会复制 DWA 的「绕远」习惯；
- 训练时间 9 秒，允许你反复试网络宽度与 epoch。

### 4.2 网络：123→128→128→2，32,642 参数

```python
def build_bc_net(*, hidden=BC_HIDDEN) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(OBS_DIM, hidden[0]), nn.Tanh(),
        nn.Linear(hidden[0], hidden[1]), nn.Tanh(),
        nn.Linear(hidden[1], ACTION_DIM), nn.Tanh(),
    )
```

参数量：

```text
(123×128 + 128) + (128×128 + 128) + (128×2 + 2)
= 15,872 + 16,512 + 258
= 32,642
```

最后一层是 `Tanh`，所以输出天然在 [−1,1]，不需要额外 clip；
`BCPolicy.predict` 仍然 clip 一次，是防御性写法。

为什么用 `Tanh` 而不是 `ReLU`？

- 动作有正负，`Tanh` 的输出范围与动作空间一致；
- 3 层小网络，`Tanh` 的平滑梯度足够；`ReLU` 也能跑，
  但最后一层要换成 `Tanh`，不如统一。

### 4.3 训练：30 epoch，9 秒，val MSE 0.004946

`train_bc` 用 90/10 划分，MSE 损失，Adam，`lr=1e-3`，`batch=256`：

```text
30 epoch / 8.99 s / val_mse 0.004946
动作 MAE：v 0.0207、ω 0.0262
```

这两个 MAE 看起来很好：平均每个动作只差 0.02（归一化单位）。
但 4.4 节会看到，**验证 MSE 小不等于闭环能跑**。

### 4.4 闭环评测：40% 到达，60% 撞墙

用 `evaluate.evaluate` 在 20 张 test 图（seed 2000–2019）上跑
`BCPolicy`：

```text
成功 40%（8/20），SPL 1.010
失败分类：collision 60%，timeout 0%，stuck 0%
```

SPL > 1 是因为 BC 会切内角，实际路径比参考长度短；
这不算作弊，但说明「SPL 高」不等于「更安全」。

为什么验证 MSE 0.005、闭环却撞 60%？

- 验证集的状态是**DWA 踩出来的**，测试时的状态是**BC 自己踩出来的**；
- 一步偏 2 cm，十步偏 20 cm，三十步就进了 DWA 没走过的走廊；
- 走廊里的观测落在训练分布之外，BC 的输出没有保证；
- 这就是分布漂移（covariate shift）。hwk 5 把它量化成
  「撞墙回合平均偏离是成功回合的 3.08 倍」。

### 4.5 为什么不做 DAgger

DAgger 的正确做法是：让**当前策略**跑，再由专家在它踩到的状态上
打标签，把「学生分布」并进训练集。理论上能解决分布漂移，
但代价是要多轮采集 + 多轮询问专家。

本项目没做 DAgger，原因有三：

1. DWA 在窄缝里也会卡，专家的标签并不总是对的；
2. 多轮采集会把 40 分钟的预算翻倍；
3. 阶段 7 的目标是「PPO 能不能学」，不是「BC 的上限在哪」。

DAgger 留成 hwk 5 的讨论题：如果给你 30 分钟，你会选哪些状态问专家？

---

## 5. 温启动 PPO：把 BC 的均值搬进去

### 5.1 搬哪几层

`warm_start_ppo` 不做「重新初始化」，而是逐层复制：

```python
def warm_start_ppo(model, *, path=BC_PATH, verbose=True) -> dict:
    ...
```

映射关系：

| BC 网络 | PPO 策略网络 |
|---------|--------------|
| `net[0]` Linear(123,128) | `policy.mlp_extractor.policy_net[0]` |
| `net[2]` Linear(128,128) | `policy.mlp_extractor.policy_net[2]` |
| `net[4]` Linear(128,2) | `policy.action_net` |

验收第 9 项逐位比较第一层，最大差 **0.0e+00**；
第 10 项构造一个只有 1 层的 BC 权重，要求抛 `RuntimeError`，
不能静默跳过——静默跳过会让「温启动成功」变成一句空话。

### 5.2 三个超参必须一起改

只搬权重不够，还要改三件事：

1. **学习率 1e-4**：BC 已经在一个不错的局部最优附近，
   3e-4 会把均值冲掉（见 `train_bc_ppo.log` 的 80k 归零）；
2. **`log_std_init=−1.5`**：σ=0.223，让探索在 BC 均值附近，
   而不是整条 [−1,1]；
3. **`net_arch=dict(pi=[128,128], vf=[128,128])`**：与 BC 的
   两层 128 对齐，否则搬不进去。

`train.py` 的 `build_model` 把这三件事写死在一个地方：

```python
PPO("MlpPolicy", vec, seed=seed, device=device,
    learning_rate=lr,
    n_steps=PPO_N_STEPS, batch_size=PPO_BATCH_SIZE,
    n_epochs=PPO_N_EPOCHS, gamma=GAMMA, gae_lambda=PPO_GAE_LAMBDA,
    clip_range=PPO_CLIP_RANGE, ent_coef=PPO_ENT_COEF,
    vf_coef=PPO_VF_COEF, max_grad_norm=PPO_MAX_GRAD_NORM,
    policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128]),
                       log_std_init=PPO_LOG_STD_INIT))
```

### 5.3 v8 的训练轨迹

```text
温启动完成：搬了 2 层 policy_net + 1 层 action_net
20k 步   67%
200k 步  83%
260k 步  100%（5 张 val 图全到）
280k 步  50%
...
1.2M 步  50%
```

1.2M 步、8 worker、seed 0、easy，墙钟 **2,181.1 s**，
`train_fps=550.2`。训练曲线见 `stage7_curves.png`。

注意 260k 的 100% 是 **5 张 val 图**，一张图 = 20 个点；
换成 30 张图，同一版只有 56.7%（见 §6.3）。不要拿 5 张图的 100% 当结论。

---

## 6. 训练曲线怎么读

### 6.1 三条曲线

`stage7_curves.png` 画了两栏：

- 左：`ep_rew_mean`（回合奖励）；
- 右：`val_success`（5 张 val 图的成功率）。

三条线：

| 版本 | 步数 | 塑形 γ | log_std_init | lr | 结果 |
|------|------|--------|--------------|----|------|
| v4 | 400k | 0.99（bug） | 0（bug） | 3e-4 | 15%（20 test） |
| v6 | 1.5M | 0.99（bug） | 0（bug） | 3e-4 | 40%（20 test） |
| v8 | 1.2M | 1.0（修） | −1.5（修） | 1e-4 | val 70% / test 40% |

v4 的奖励从 −6.1 涨到 +24.4，成功率却从 0 到 33%；
v6 的奖励涨到 +28.1，成功率 40%。**奖励涨不等于学会**：
「少扣分」比「多得分」容易，策略可以靠不撞墙、不前进把回报刷上去。

### 6.2 熵项：v8 没有「熵塌」

v8 的 `entropy_loss` 从 **+0.1416** 走到 **−0.2765**。
如果把它当熵，会得出「熵变成负数、塌了」的结论；实际上：

```text
H = −entropy_loss
H = 2·lnσ + ln(2πe)          # 2 维高斯
σ = exp((−entropy_loss − 2.837877) / 2)
```

换算结果：

```text
20k 步：+0.1416 → σ = 0.2254
1.2M 步：−0.2765 → σ = 0.2778
全程 σ ∈ [0.2254, 0.2778]，极差 0.0524
```

σ 不但没塌，还略有上升。真正「塌」的是成功率：
260k 的 100% 之后，它在 33%–67% 之间来回震荡，最后落到 50%。
这是策略在几条几乎等价的绕行路线之间换，不是「不探索」。

对照 v4：首行 σ=1.0043，末行 0.755——那是探索在收缩，
但它收缩得太晚，成功率没跟上。

### 6.3 val 抖动：5 张图，一张 20 个点

`HealthLog` 每 20k 步在 **5 张** val 图上跑 5 局：

```python
seeds = [SPLITS["val"][0] + 7 * i for i in range(5)]
```

一张图翻转 = 20 个百分点。v8 的 `val_success` 序列里，
相邻两行从 0.667 跳到 0.167 再跳回 0.833，都是这个量级的抖动。

所以：

- 训练期曲线只用来看「趋势」，不要拿单点做决策；
- 真正的 checkpoint 选择要用 **30 张** val 图（§6.4）；
- 报告任何百分比都要带样本量与 Wilson 区间
  （`EvalSummary.describe()` 已经这么做了）。

### 6.4 checkpoint 选择：500k 是冠军，但只赢 1 张图

`runs/v8_sweep.json` 是 12 个 checkpoint 在 30 张 val 图上的成绩：

| 步数 | 成功率 | Wilson 95% | 宽度 | SPL |
|------|--------|------------|------|-----|
| 100k | 50.0% | [0.332, 0.668] | 0.337 | 0.635 |
| 200k | 60.0% | [0.423, 0.754] | 0.331 | 0.747 |
| 300k | 56.7% | [0.392, 0.726] | 0.334 | 0.800 |
| 400k | 50.0% | [0.332, 0.668] | 0.337 | 0.852 |
| **500k** | **70.0%** | **[0.521, 0.833]** | **0.312** | **0.752** |
| 600k | 66.7% | [0.488, 0.808] | 0.320 | 0.767 |
| 700k | 60.0% | [0.423, 0.754] | 0.331 | 0.782 |
| 800k | 60.0% | [0.423, 0.754] | 0.331 | 0.749 |
| 900k | 46.7% | [0.302, 0.639] | 0.336 | 0.732 |
| 1.0M | 60.0% | [0.423, 0.754] | 0.331 | 0.727 |
| 1.1M | 53.3% | [0.361, 0.698] | 0.336 | 0.774 |
| 1.2M | 53.3% | [0.361, 0.698] | 0.336 | 0.706 |

> 表里只有 12 个数字步数。`runs/v8_sweep.json` 还多一行 `steps: "easy"`——
> 扫描脚本把模型文件名当步数了；读 JSON 时先过滤 `steps` 不是数字的行。

读法：

- 500k 的 70% 与 600k 的 66.7% 只差 **1 张图**；区间宽 0.312，
  是差距的 9.4 倍。这个「冠军」在统计上并不稳。
- 12 个候选、每个 30 张图，取最大值本身就有偏。模拟显示：
  12 个真·50% 的候选，各测 30 张，取最大值的期望是 **0.647**。
  也就是说，即使所有 checkpoint 一样好，你也会「测出」一个 65% 的冠军。
- 正确做法：**用没参与选择的留出集报数**。500k 在 20 张 test 上
  只有 **40%（8/20）**，1.2M 最后一版是 45%（9/20）。
  两者只差 1 张图，但「70%」不能直接对外报。

### 6.5 为什么最终选 500k

三个理由，按重要性排序：

1. **val 30 张最高**（21/30），且 SPL 0.752 不差；
2. **下界最高**（0.521），比 600k 的 0.488 稳；
3. **训练中期**的 checkpoint 比最后一版更少过拟合训练地图。

但必须同时承认：test 上 500k（40%）并不比 1.2M（45%）好。
「选 500k」是 val 上的决策，不是 test 上的结论。

---

## 7. 验收：14 项

### 7.1 怎么跑

```powershell
$env:PYTHONIOENCODING='utf-8'
python -m stage7_ppo.verify_stage7
```

14 项全 PASS，报告写入 `stage7_ppo/outputs/stage7_report.txt`。

**一个容易踩的坑**：`stage7_ppo/__init__.py` 里也导出了一个叫 `evaluate`
的**函数**（顶层便捷入口）。如果验收脚本写 `from stage7_ppo import evaluate as E`，
拿到的会是函数而不是模块，调用 `E.evaluate(...)` 就抛
`AttributeError: 'function' object has no attribute 'evaluate'`。
正确写法是按模块名取：`importlib.import_module("stage7_ppo.evaluate")`。

### 7.2 14 项表

| # | 检查项 | 判据 | 实测 |
|---|--------|------|------|
| 1 | `make_env` 单环境 | obs `(123,)` float32、值域 [0,1] | `(123,)`、float32、`[0.000, 1.000]` |
| 2 | `make_vec_env` 批量 | 2 个环境的 obs `(2,123)` | `(2,123)`、float32 |
| 3 | 同种子复现 | 两个 VecEnv 初始观测逐位相同 | 最大差 `0.0e+00` |
| 4 | 每环境不同地图 | 3 个 worker 的地图种子互不相同 | `[850, 473, 837]` |
| 5 | 零动作基线 | 结局在枚举里、成功率 0% | n=2、`['collision']`、0%、1.5–2.0 s |
| 6 | 参考长度 | `optimal_length ≥` 直线距离 | 直线 9.053 m、参考 9.226 m（+0.173） |
| 7 | BC 网络 | 参数量 32,642、输出 `(4,2)` | 32,642、`(4,2)` |
| 8 | BCPolicy 确定性 | 同一观测两次预测逐位相同 | 动作 `[-0.9178, 0.0196]` |
| 9 | 温启动 | 第一层与 BC 逐位相同 | 最大差 `0.0e+00`、`{'layers': 2.0}` |
| 10 | 层数不符 | 抛 `RuntimeError`，不静默跳过 | 确实抛了 `RuntimeError` |
| 11 | HealthLog | CSV 15 列、至少 1 行、fps>0 | 2 行 × 15 列、fps 165–196 |
| 12 | Checkpoint | 训练中途真的落盘 | 2 个文件：`smoke_256_steps.zip`、`smoke_512_steps.zip` |
| 13 | 吞吐 | 单环境 ≥ 300 步/秒（5 段取最好） | 最好 582、中位 457–582（门槛 300） |
| 14 | 产物 | 两张图都写出且非空 | `stage7_curves.png` 139 KB、`stage7_bc.png` 110 KB |

报告末行还有 BC 残差：`bc_mae=0.0220、bc_sigma=0.0517`。

### 7.3 三个数字要读懂

**(1) 检查 3 的 `0.0e+00` 不是「差不多」，是「逐位相同」。**
同一个 seed 下，两个 VecEnv 的地图、初始位姿、观测噪声必须完全一致；
否则「同种子可复现」就是假的，调参时你无法区分「策略变了」
和「这张图恰好更难」。

**(2) 检查 6 的 +0.173 m 是「参考长度 − 直线距离」。**
A* 的路径要绕开障碍，所以一定比直线长；+0.173 说明这张图的
障碍只让路径弯了一点点。如果参考长度比直线还短，说明
`optimal_length` 的平滑把路径「切」进了障碍里，是 bug。

**(3) 检查 13 的 43 步/秒不要当结论。**
5 段里的第一段是冷启动（import、第一次 reset、地图生成），
把它算进平均会把吞吐拉低一半。判据用「最好」是对的，
但你要知道为什么。

---

## 8. 坑表

| # | 坑 | 症状 | 根因 | 修法 |
|---|----|------|------|------|
| 1 | 折扣塑形 | 奖励涨、成功率不涨；stuck 上升 | `k(γφ'−φ)` 的不动项是正年金 | `R_PROGRESS_GAMMA=1.0` |
| 2 | 默认探索噪声 | 温启动后成功率归零 | `log_std_init=0` → σ=1.0 | `PPO_LOG_STD_INIT=−1.5` |
| 3 | 温启动用 3e-4 | 20k 67% → 80k 0% | PPO 梯度把 BC 均值冲掉 | 温启动自动 lr=1e-4 |
| 4 | spawn 重复 import | `WinError 1455`，14 worker 起不来 | 每个子进程加载 torch/CUDA DLL | 拆 `health.py`、延迟 import、8 worker |
| 5 | 只看最后一版 | 1.2M 只有 53.3% | 训练后期过拟合/震荡 | 用 val 扫 checkpoint |
| 6 | 5 张 val 当结论 | 成功率 17%↔83% 乱跳 | 一张图 20 个点 | 30 张 val + Wilson |
| 7 | val 选完直接报 | val 70%、test 40% | 选择偏差 + 地图分布差 | 留出 test，只跑一次 |
| 8 | VecNormalize 不存 | 评测时动作尺度不对 | 奖励归一化统计量没落盘 | `save_vecnormalize=True` |
| 9 | 信 BC 的 val MSE | MSE 0.005，闭环撞 60% | 分布漂移（老师状态 ≠ 学生状态） | 闭环评测 / DAgger |
| 10 | 把 entropy_loss 当熵 | 误判「熵塌到 0」 | SB3 记的是 −H | `H=−loss`，反推 σ |
| 11 | 用 test 调参 | test 数字越调越高 | test 被看过就不再是留出集 | test 只在最后跑一次 |
| 12 | 不看零动作基线 | 15% 被当成「学到一点」 | 零动作也是 0%，碰撞 100% | 先立基线再谈提升 |

**最贵的一课**：排名前四的坑都不是「代码写错」，而是
「指标看起来对，但测量的东西不对」。阶段 7 的验收之所以查
形状、种子、逐位相同、层数不匹配，就是因为这些错误**不会让程序崩**，
只会让结论悄悄变假。

---

## 9. 作业

六道题都不训练 PPO；数据来自 `runs/` 与 `models/`，最慢的 hwk 5 约 40 秒。

| # | 文件 | 难度 | 主题 | 对应章节 |
|---|------|------|------|----------|
| 1 | [hw1_shaping_bias.py](homework/hw1_shaping_bias.py) | ★★★ | 塑形折扣：不动 vs 前进的年金 | §1.1、§3.3 |
| 2 | [hw2_gae_by_hand.py](homework/hw2_gae_by_hand.py) | ★★★ | 手算 GAE(λ=0.95) 与两个端点 | §5.2、附录 A |
| 3 | [hw3_entropy_std.py](homework/hw3_entropy_std.py) | ★★☆ | 从 entropy_loss 反推 σ | §6.2 |
| 4 | [hw4_bc_dataset.py](homework/hw4_bc_dataset.py) | ★★☆ | 示范动作的饱和、长尾、转弯减速 | §4.1 |
| 5 | [hw5_distribution_shift.py](homework/hw5_distribution_shift.py) | ★★★ | BC 偏离专家轨迹多远（DAgger 动机） | §4.4 |
| 6 | [hw6_checkpoint_select.py](homework/hw6_checkpoint_select.py) | ★★☆ | Wilson 区间与 checkpoint 选择偏差 | §6.4 |

先读 [homework/README.md](homework/README.md) 的规矩与顺序，卡住看
[HW7_提示.md](homework/HW7_提示.md)，写完对照 [答案.md](homework/答案.md)。

---

## 10. 下一步：阶段 8

阶段 7 的策略只在**静态** easy 图上训练。阶段 8 会把行人放进来：

- **动态障碍**：行人按社会力模型走，`EMREnv` 的 obs 增加
  `n_peds / min_ped_dist / hit_pedestrian`；
- **社会性策略**：`SocialDwaPolicy` 在 DWA 的代价函数里加
  「离人太近」的惩罚，作为新的老师；
- **DAgger**：用阶段 7 的 BC 策略先跑，再让老师在学生踩到的状态上
  打标签，解决 §4.4 的分布漂移；
- **课程**：easy → mixed → hard，行人数从 0 加到 8；
- **评测**：除了成功率，还要看「最小人距」「急停次数」
  和「社会合规」（从人前方 0.5 m 内穿过算违规）。

阶段 7 留下的两个口子正好是阶段 8 的入口：**test 只有 40%**，
说明策略没有真正泛化，阶段 8 用更多验证图 + 课程学习而不是继续调超参；
**BC 会撞墙**，说明「模仿均值」不够，需要 DAgger 或在线修正。

---

## 附录 A · 术语表

| 术语 | 一句话解释 | 在本项目里的位置 |
|------|------------|------------------|
| **PPO** | 近端策略优化：用 clip 限制每次更新的策略变化，避免一步走崩 | `train.build_model` |
| **GAE** | 广义优势估计：`A_t=δ_t+γλA_{t+1}`，λ 控制偏差-方差 | `PPO_GAE_LAMBDA=0.95`，hwk 2 |
| **clip** | 把 `ratio` 夹在 `[1−ε, 1+ε]`，ε=0.2 | `PPO_CLIP_RANGE` |
| **熵** | 策略的随机程度；高斯策略 `H=2lnσ+ln(2πe)` | `entropy_loss`，hwk 3 |
| **VecNormalize** | 对奖励（可选观测）做 running mean/std 归一化 | `vec.make_vec_env` |
| **SubprocVecEnv** | 多进程向量化环境；Windows 用 `spawn` | `vec.make_vec_env`，§2.2 |
| **BC** | 行为克隆：监督学习 `(obs, act)`，不碰奖励 | `imitation.train_bc` |
| **DAgger** | 让学生跑、专家在学生状态上打标签，迭代扩数据集 | 阶段 8，hwk 5 讨论 |
| **warm start** | 用 BC 权重初始化 PPO 策略，而不是随机初始化 | `imitation.warm_start_ppo` |
| **SPL** | 成功加权路径长度：`optimal/travelled`，只对成功回合算 | `evaluate.EvalRow.spl` |
| **Wilson** | 二项比例的得分区间，小样本比正态近似稳 | hwk 6，`stage10_eval/stats.py` |

## 附录 B · 文件树、常量与复现

### B.1 本阶段新增/修改的文件

```text
stage7_ppo/
├── __init__.py
├── vec.py
├── evaluate.py
├── health.py
├── imitation.py
├── train.py
├── verify_stage7.py
├── README.md                 # 本文件
├── outputs/
│   ├── stage7_report.txt
│   ├── stage7_curves.png
│   ├── stage7_bc.png
│   ├── stage7_model_eval.json
│   └── stage7_checkpoint_val_test.json
└── homework/
    ├── README.md
    ├── HW7_提示.md
    ├── 答案.md
    ├── hw1_shaping_bias.py
    ├── hw2_gae_by_hand.py
    ├── hw3_entropy_std.py
    ├── hw4_bc_dataset.py
    ├── hw5_distribution_shift.py
    └── hw6_checkpoint_select.py

runs/
├── bc_demos.npz
├── bc_report.json
├── bc_collect.log
├── ppo_easy_v4.csv
├── ppo_easy_v6.csv
├── ppo_easy_v8.csv
├── v8_sweep.json
├── sweep_v8.log
├── train_v8.log
├── train_bc_ppo.log
└── train_v7.log

models/
├── bc_policy.pt
├── ppo_easy_v4.zip
├── ppo_easy_v6.zip
├── ppo_easy_v8.zip
├── ppo_best.zip              # = checkpoints/ppo_easy_v9_1400000_steps.zip
└── checkpoints/
    ├── ppo_easy_v8_100000_steps.zip
    ├── ...
    └── ppo_easy_v8_1200000_steps.zip
```

### B.2 新增常量（`stage0_env/config.py`）

| 常量 | 值 | 作用 |
|------|-----|------|
| `PPO_LR` | `3e-4` | 纯 PPO 学习率；温启动默认改 1e-4 |
| `PPO_N_STEPS` | `2048` | 每个 worker 每次采样步数 |
| `PPO_BATCH_SIZE` | `512` | 小批量大小 |
| `PPO_ENT_COEF` | `0.01` | 熵正则系数 |
| `PPO_LOG_STD_INIT` | `−1.5` | 初始 σ=0.2231 |
| `PPO_GAE_LAMBDA` | `0.95` | GAE 的 λ |
| `PPO_CLIP_RANGE` | `0.2` | PPO clip 的 ε |
| `R_PROGRESS_GAMMA` | `1.0` | 塑形自己的折扣（与 GAMMA 解耦） |
| `BC_HIDDEN` | `(128, 128)` | BC 两层隐层宽度 |
| `BC_STEPS` | `60000` | 演示步数 |
| `BC_EPOCHS` | `30` | BC 训练轮数 |
| `BC_BATCH` | `256` | BC 批大小 |
| `BC_LR` | `1e-3` | BC 学习率 |
| `TOTAL_TIMESTEPS_QUICK` | `600_000` | `--preset quick` |
| `TOTAL_TIMESTEPS_FULL` | `2_000_000` | `--preset full` |

### B.3 三条复现命令

```powershell
# 1) 采演示 + 训 BC（约 3.5 分钟；已存在时会覆盖）
python -m stage7_ppo.imitation --collect --train --evaluate --n 20

# 2) 温启动 PPO（quick = 600k 步，8 worker，约 18 分钟）
python -m stage7_ppo.train --preset quick --warm-start --n-envs 8 \
    --out models/ppo_easy_v8.zip --lr 1e-4

# 3) 只评测 BC（不训练；20 张 test 图，约 30 秒）
python -m stage7_ppo.imitation --evaluate --n 20
```
