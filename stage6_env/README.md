# 阶段 6：把五个模块拧成一台机器 —— 20 项检查钉死 123 维观测与 ±20 的奖励

> **前置**：阶段 0（配置与运动学）、阶段 1（地图与渲染）、阶段 2（激光与语义）、阶段 3（控制）、阶段 4（A\*）、阶段 5（DWA）。行人层借的是 `stage8_dynamic.pedestrian`（本项目先写了它，阶段 6 直接拿来跑）。
> 这一阶段不再学新算法，只做一件事：把前五个阶段拼成一个**能被强化学习直接吃掉**的环境。
>
> **产物**：`stage6_env/`（6 个源文件 + 20 项验收 + 2 张图）、`outputs/stage6_report.txt`、6 道作业。
>
> **时间**：读完 60–80 分钟；自己跑一遍验收 15 分钟；六道作业 4–6 小时。

## 学完这一阶段你会做到

1. 说清楚一个 `step()` 里**按什么顺序**发生了哪 11 件事，以及为什么顺序不能换（碰撞要在**新位姿**上判、行人**先动**、结局要在**奖励之前**分类）。
2. 把「0.10 s 的控制周期」拆成 **5 个 0.02 s 的物理子步**，并解释为什么电机滞后模型必须用完整的 0.10 s、不能拆成 5 份。
3. 手算五项奖励中的任意一项，并解释 `progress = 10·(γφ' − φ)` 里那个 `γ` 少写会怎样（实测 `bias = −1.521789`）。
4. 分清 `terminated` 与 `truncated`，说出一条真实后果（bootstrap 没了、价值估计系统性偏低）。
5. 指着 123 维观测的任意一维说出它是什么、从哪来、怎么归一化（12 段，覆盖 `0`–`122` 一次不多一次不少）。
6. 用 `gymnasium.utils.env_checker.check_env` 跑通自己的环境，并知道它能抓什么、抓不到什么。
7. 用阶段 4 的 A\* + 阶段 5 的 DWA **驱动**这个环境跑完一个 168 拍的回合，而不是用随机动作。

**预计时间**：读完 60–80 分钟，动手 4–6 小时（含作业）。

---

## 0. 先看清楚我们在哪儿

前五个阶段每个都是「一个能单独跑、能单独验的东西」。这一阶段把它们**接起来**，接缝就是本阶段全部的工作量。

```text
   stage0_env/config.py ──────────────────────────────┐  所有常数只在这里
        │                                             │
        ├─ kinematics.limit_twist  ─┐                 │
        └─ kinematics.rk4_step     ─┴─► dynamics.py   │  动作 → 位姿
                                          │           │
   stage1_maps: make_map / GridMap ───────┼──► emr_env.py
        │  clearance(x, y)                 │      │    │
        │                                  │      │    └─► episode.py  回合账本
   stage2_perception:                     │      │           │
        ├─ lidar.scan        ─► _scan()  ─┤      │           │
        ├─ lidar.to_bins     ─┐           │      │           │
        ├─ lidar.wedge_clearance ─┐       │      │           │
        ├─ camera.render_semantic ─┼─► observation.ObservationBuilder ─► obs(123,)
        └─ camera.sem_ratio  ─┘   │       │      │
                                  │       │      └─► reward.py   五项奖励
   stage4_astar.plan / smooth_path ─┐     │
   stage5_dwa.DwaController ────────┴─► verify_stage6.py 的 drive_to_goal()
   stage8_dynamic.pedestrian ─► step_all / hits_pedestrian ─► emr_env.py 的行人层
```

读这张图的顺序是**从下往上**：`config` 是唯一的常数来源；`dynamics`/`episode`/`reward` 是三个互不知道对方存在的小模块；`emr_env` 是唯一把它们串起来的地方；`verify_stage6` 是唯一允许「作弊」（直接改 `_state`）的地方。

| 阶段 | 给了什么 | 阶段 6 拿它做什么 | 接不上的后果 |
|---|---|---|---|
| 0 | `limit_twist`、`rk4_step`、全部常量 | `dynamics.execute()` 的每一步 | 动作能「瞬移」，策略学会作弊 |
| 1 | `GridMap`、`clearance()`、`make_map` | 碰撞判定、抽地图 | 车能穿墙，或撞了不报 |
| 2 | 360 束扫描、`to_bins`、语义图 | 观测的 108 + 3 + 1 维 | 观测维度对不上，`check_env` 立刻红 |
| 3 | PID / 纯追踪 / 安全盾 | 只作对照，不当控制器 | —— |
| 4 | A\* + 路径平滑 | 验收里的「会开车的司机」 | 只能用随机动作，永远到不了终点 |
| 5 | DWA | 同上，且是作业 4/5 的驱动器 | 到达回合要跑 800 拍还到不了 |
| 8 | `stage8_dynamic.pedestrian`（先写的） | 每拍先动行人，再判「撞人」 | 行人是贴图，撞了不报 |
| **6** | **`EMREnv`** | **给阶段 7 的 PPO 吃** | **训练脚本第一行就崩** |

**这一阶段的验收不是「算法对不对」，而是「契约对不对」。** 20 项里没有一项在算新东西，全部在问同一个问题：*你给出去的那 123 个数、那个 `(obs, r, terminated, truncated, info)` 五元组，是不是别人以为的那个东西。*

---

## 1. 为什么「各自都能跑」还不够

五个模块各自的 `verify_stageN.py` 都是绿的。把它们接起来，第一天就撞了四个问题——这四个问题都不是算法错，是**契约没写清楚**。

### 1.1 接口契约：三种「没说清楚」

**第一种：单位。** `to_bins()` 返回的是**归一化到 [0,1] 的距离**，不是米。作业 5 里如果不看源码直接拿它当米用，窄缝 `0.45 m` 会算出 `0.009` 这种数字，然后你会以为「车能过」。

**第二种：坐标系与符号。** `act_twist(v, w)` 把 `v ∈ [0, V_MAX]` 映射到 `[-1, 1]`：`a0 = 2v/V_MAX − 1`。所以 `a0 = −1` 是**停车**，不是倒车。写反了不会报错，只会让车一直往前蹭。

**第三种：时机。** 碰撞在**旧位姿**上判还是**新位姿**上判？`step()` 里的顺序是：先 `execute()` 出新位姿，再在新位姿上 `collides()`。如果在旧位姿上判，车会「撞进墙里一拍之后才报碰撞」，那一拍的奖励与观测全是错的。

### 1.2 `terminated` 与 `truncated`：一条真实的代价

Gymnasium 5 元组里的这两个布尔**不是同义词**，它们的区别只有一句话：

> `terminated=True` 表示「这个状态之后再怎么走都没意义了」（撞了、到了）；
> `truncated=True` 表示「不是结束，只是我们不等了」（超时、卡死）。

为什么必须分开？因为**自举（bootstrap）**。

价值函数的更新式是

```text
   目标 = r + γ · (1 − done) · V(s')
```

- `terminated` 的时候，`s'` 之后确实没有未来，`V(s')` 应当乘 0；
- `truncated` 的时候，`s'` 之后**还有**未来（车还好好的，只是我们掐了表），`V(s')` 必须保留。

把 `truncated` 当成 `terminated` 用，等于对每一个超时回合说「你之后一分钱也拿不到」。而超时回合的真实回报通常是「还没到，但已经在半路上」——这会让价值网络**系统性低估**所有「接近目标但没进圈」的状态。症状很隐蔽：训练不报错、奖励也在涨，但策略学会「在 55 秒时主动放弃」，因为再往前开也没有未来。

本阶段的做法写在 `emr_env.step()` 里，只有三行：

```python
outcome, terminated = self._tracker.classify(collided=collided, reached=reached)
truncated = outcome in ("timeout", "stuck")
if truncated:
    terminated = False
```

`classify()` 只回答「结局是什么、是不是真终止」；「是不是截断」由环境自己按结局名判定。两个布尔**永远互斥**，这就是契约。

### 1.3 还有一个更隐蔽的：谁能看地图真值

`obs` 里**没有任何一维**来自 `grid.dist`（距离场）。激光是「打出来的」，语义图是「拍出来的」，两者都带噪声、都可能漏。为什么不用干净的距离场？因为真机上没有距离场——真机只有激光。用真值训练出来的策略一上真机就废，而这个错误在训练曲线上**完全看不出来**（训练集上指标漂亮得很）。

所以本阶段写死了一条：**观测只能来自 `state` + 历史帧 + 传感器**。这也是作业 1 要你手算 `obs` 的原因——手算一遍，你就知道每一维都不是「从上帝视角抄来的」。

---

## 2. 动作 → 位姿：一条 `cmd_vel` 走 0.10 s

### 2.1 为什么动作是速度，不是加速度

`action_space` 是 `Box(-1, 1, (2,), float32)`，两维分别是 `a_v`（线速度）与 `a_w`（角速度）。`act_twist()` 把它变成物理量：

```python
a0 = 2.0 * v / V_MAX - 1.0        # v ∈ [0, 0.60] → a0 ∈ [-1, 1]
a1 = w / W_MAX                    # w ∈ [-1.20, 1.20] → a1 ∈ [-1, 1]
```

为什么不把动作定义成加速度？因为我们**量过**：这台车的电机在 0.10 s 内能跟踪上速度指令，时间常数 `MOTOR_TAU = 0.08 s`。也就是说，策略说「0.6 m/s」，车在下一拍就基本是 0.6 m/s 了。定义成加速度只会让策略多学一层积分，没有任何好处。

但「基本」不是「立刻」。`limit_twist()` 干的就是这件事：

```text
   a_des  = (v_cmd − v) / τ              τ = MOTOR_TAU = 0.08 s
   a      = clip(a_des, −A_MAX, +A_MAX)  A_MAX = 1.5 m/s²
   v_new  = v + a · dt                   dt = CONTROL_DT = 0.10 s
   （角速度同理，α 上限 ALPHA_MAX = 3.0 rad/s²）
   最后硬裁：v_new ∈ [0, V_MAX]，w_new ∈ [−W_MAX, +W_MAX]
```

这个滞后**必须存在**。没有它，策略可以在一拍之内从 0 冲到 0.6 m/s、再一拍之内停下——那是一个物理上不存在的「瞬移式」动作，学出来的策略在真机上一定抖。有了它，「急刹」要花 2–3 拍，「起步」也一样。

### 2.2 为什么是 5 个 RK4 子步

`execute()` 的签名把三个时间尺度全暴露出来了：

```python
def execute(state, action, *, dt=CONTROL_DT, repeat=ACTION_REPEAT, substep=SIM_DT)
```

- `CONTROL_DT = 0.10` —— 控制周期，10 Hz，策略每 0.1 s 出一次动作；
- `SIM_DT = 0.02` —— 物理步长，50 Hz；
- `ACTION_REPEAT = 5` —— 一拍控制 = 5 个物理子步。

所以一个 `step()` 里真正发生的是：

```text
   1. v, w ← limit_twist(上一拍的速度, 动作, dt=0.10)      ← 只算一次！
   2. 重复 5 次：state ← rk4_step(state, v, w, 0.02)
   3. state[3], state[4] ← v, w                          ← 速度写回
```

**注意第 1 步只算一次。** 电机滞后模型描述的是「0.10 s 内跟得上多少」，所以它必须吃完整的 `dt = 0.10`；如果把 `limit_twist` 塞进子步循环、用 `dt = 0.02` 算 5 次，等于把惯性算小了 5 倍——车会变得「一点就着」，`A_MAX` 形同虚设。这是本阶段第一个真踩到的坑，`dynamics.py` 的 docstring 里专门写了一行。

那为什么位姿要用 RK4 而不是欧拉？因为 0.10 s 的转弯里，欧拉积分会让圆弧走成折线：`w = 1.2 rad/s` 时，一拍的转角是 0.12 rad ≈ 6.9°，欧拉误差在厘米级；RK4 在 0.02 s 子步下把误差压到 `1e-6` 量级，比地图分辨率（0.05 m）小两个数量级。换句话说：**位姿误差不该成为这个项目的不确定度来源**。

### 2.3 四个频率，为什么会出现 `SEM_EVERY = 2`

`config.py` 里有四个频率，它们不是随便写的：

| 量 | 频率 | 周期 | 为什么是这个数 |
|---|---|---|---|
| 控制（策略出动作） | 10 Hz | 0.10 s | 决策频率；再快策略来不及反应，再慢转弯会画折线 |
| 物理（RK4 积分） | 50 Hz | 0.02 s | 位姿误差压到 1e-6，见上 |
| 激光 | 10 Hz | 0.10 s | 与控制在同一个 10 Hz 雷达帧上，一拍一帧，不插值 |
| 相机 / 语义 | 5 Hz | 0.20 s | 相机比雷达慢一倍；BEV 渲染也比一次扫描贵 10 倍 |

激光正好和控制同频，所以每一拍都重扫，`SEM_EVERY` 不用管它。相机是 5 Hz，而控制是 10 Hz —— 每两拍才有一张新语义图。于是：

```python
SEM_EVERY = max(1, int(round((1.0 / CONTROL_DT) / CAMERA_HZ)))   # = 2
```

`step()` 里的用法是「**第 2、4、6… 拍重算，奇数拍复用上一张**」：

```python
self._n_sem_ticks += 1
if self._n_sem_ticks % SEM_EVERY == 0:
    self._sem = render_semantic(...)
```

验收第 15 项就是在钉这个：4 拍的换帧情况必须是 `[False, True, False, True]`。**为什么不能每拍都渲染？** 因为 `render_semantic()` 一次约 0.10 ms，而扫描是 1.56 ms——每拍渲染会让语义占比这一维变成「每拍都变」的高频信号，模型会去拟合渲染抖动；而且真机上相机就是 5 Hz，你给它 10 Hz 的语义图，等于喂了一个真机拿不到的特征。

### 2.4 一拍最多走多远

```python
MAX_STEP_DISTANCE = V_MAX * CONTROL_DT = 0.60 * 0.10 = 0.06 m
```

这个数有两个用处：一是任何「一跳 3 米」的 bug 都能被它抓出来（`verify` 里就有这类断言式的比较）；二是它给了碰撞检测一个下界——**一拍最多移动 6 cm，而车半径 22 cm**，所以不可能「跳过」一堵 20 cm 厚的墙。如果哪天有人把 `V_MAX` 调到 3.0，这句话立刻不成立，碰撞就会漏判。这也是为什么改 `V_MAX` 必须重跑全部验收。

---

## 3. 奖励五项：把「到达」拆成每一步都能算的数

`reward_terms()` 返回一个冻结的 `RewardTerms`，五个分项加一个 `total`：

```text
   progress    = R_PROGRESS_SCALE · (γ·φ(d') − φ(d))     ← 势函数塑形
   step        = R_STEP = −0.01                          ← 活着就要付的租金
   action_rate = −R_ACTION_RATE · ‖a − a_prev‖²          ← 抖动税
   clearance   = −R_CLEARANCE · max(0, SAFE − margin) / SAFE
   terminal    = +15（到达） / −10（碰撞） / 0（其它）
   total       = clip(五项之和, ±REWARD_CLIP=±20)
```

### 3.1 势函数：欧氏势兜底，路径势默认

它把「离目标多远」压到 `[−1, 0]`：`φ(0) = 0`、`φ(10) = −0.333`、`φ(20) = −0.667`、`φ(30) = −1`，30 m 之外全部饱和到 −1。

**但环境里真正跑的往往不是这个欧氏势。** `EMREnv.reset()` 会用阶段 4 的 A* 从起点规划到目标，成功的话就把势换成 `stage6_env/potential.py` 里的 `PathPotential`：

```text
    φ(xy) = −(s + |lateral|) / L      s = 沿路径的弧长，lateral = 到路径的横向偏差，L = 路径总长
```

它和 `−d/30` 一样落在 `[−1, 0]`，也一样「离成功越近越接近 0」——但梯度指向**路径的下一点**，不是「到目标的那条直线」。为什么必须换：目标被墙隔开时，欧氏势的梯度**指错方向**，策略会贴着墙走、走到墙角就卡死。`potential.py` 的 docstring 记着实测：用欧氏势训 20 万步，成功率 `0%–20%`，`d₀ > 12 m` 的图**全部超时**。

`|lateral|` 那一项不是装饰：只算弧长 `s` 的话，「蹭着墙走」和「走在走廊中间」得分一模一样，策略会学会蹭墙；加上横向偏差，走廊中间才是最优。取 `s + |lateral|` 还有个工程原因——路径自交时 `project()` 可能跳到另一段，绝对值让分数在跳变处仍然连续。

欧氏势仍然留在 `reward.potential()` 里，当**没有可行路径时的兜底**（A* 失败，或你自己写脚本直接调 `reward_terms()`）。验收报告第 7、9 两项测的就是它：纯函数，可以脱离环境单独验。

**为什么上限是 30 m 而不是 12 m？** 因为地图是 20×20 m，对角线 `28.3 m`。上限 12 m 的时候，起点离目标 14 m 以上的那些图，**整个开局的 progress 都是 0**——策略得不到任何「往哪走」的信号，于是它学会了原地绕圈直到卡死。阶段 7 第一次训练里，一半以上的回合是这么废掉的。把上限抬到 30 m（`PHI_DISTANCE_CAP`，同时把观测里的 `OBS_DG_SCALE` 也抬到 30.0，保持同一个尺度），保证**开局第一拍就有梯度**。

**为什么饱和是可以接受的？** 因为 30 m 之外的绝对距离没有信息量——反正都得先往目标方向走。真正的信息在最后 5 米，那里 φ 是线性的。

### 3.2 `progress = 10·(γφ' − φ)`：那个 `γ` 和那个 `10`

**先说 γ。** 这一项是 Ng、Harada、Russell 1999 那篇的结论：把奖励写成 `F = γφ(s') − φ(s)`，则整条轨迹的折扣和**只由端点决定**：

```text
   Σ_t γ^t F_t = γ^T φ_T − φ_0
```

中间怎么绕、绕多远，全被对消掉了。这就是「塑形不改变最优策略」的数学内容——也是作业 4 要你亲手数值验证的东西。

**如果少写那个 γ**，多出来的一项是 `(1−γ)·Σ γ^k φ_{k+1}`，它**与路径有关**。实测（作业 4，`T = 216` 拍）：`bias = −1.521789`，正好是正确写法的回报的一半。也就是说，少一个 γ，进度项的总量差 50%，而且**绕远路会被额外扣分**——塑形的保证当场失效。

**再说那个 10。** `R_PROGRESS_SCALE = 10.0`，这不是「调参调出来的」，是被 `R_STEP` 逼出来的：

```text
   一拍全速前进 0.06 m，φ 的变化 = 0.06/30 = 0.002
   乘 k=1  → progress = +0.002，而 step = −0.01  → 前进净收益 −0.008
   原地绕圈        → progress ≈ 0，      step = −0.01  → 净收益 −0.010
```

看出问题了吗？**「前进」比「绕圈」好不了多少**，因为 0.002 和 0.01 是同一个量级。策略很快就学到「绕圈更省事」——阶段 7 的第一版就是这么废的：卡死率 40%–80%，成功率 20%。乘 10 之后：

```text
   k=10 → progress = +0.02，加 step −0.01 → 前进净收益 +0.01/步
```

**为什么乘常数不破坏保证？** 因为 `10·(γφ' − φ)` 等价于把势函数换成 `10φ`，Ng 的结论对任意势函数成立，恒等式两边同时乘 10。它改变的是**回报的量级与学习难度**，不是**哪个策略最优**。

### 3.3 步惩罚、动作速率、净空

- **`step = −0.01`**：活着就要付租金。它的作用是给「拖时间」定价——没有它，一个永不结束的回合和 5 拍到达的回合回报一样。
- **`action_rate = −0.02·‖Δa‖²`**：注意是**平方**不是绝对值。`‖Δa‖²` 罚的是「忽左忽右」（同样的幅度下，反向变化的平方和是正向的两倍），这正是要罚的抖动；`|Δa|` 会和「匀速前进」一样贵，罚不出想要的东西。本阶段实测上限 `−0.16`（两维都从 +1 跳到 −1）。
- **`clearance = −0.05·max(0, 0.30 − margin)/0.30`**，其中 `margin = min_range − ROBOT_RADIUS`。也就是说：车离障碍**净空**小于 0.30 m 才开始罚，贴到 0.22 m（车半径）时罚满 `−0.05`。它是一条「软引导」，**不能替代碰撞检测**——碰撞是硬约束，撞了直接 −10 并结束。

### 3.4 终局与裁剪

- 到达 `+15`、碰撞 `−10`。**碰撞优先于到达**：同一拍既进圈又撞墙，判碰撞（`reward_terms` 里 `if collided` 写在最前面）。理由是「擦着墙冲进目标圈」在真机上就是一次撞击，不能算成功。
- **超时/卡死 `−5`**（`R_TRUNCATED_FAIL`）：截断在 RL 里不该算「死了」，但**这一拍**确实是一个失败的结局，所以给一个比碰撞轻一半的终局罚。它同时是「拖到 60 s 不如早点认输」的定价——没有它，绕场转 600 拍只付 6 块租金，比撞一次还便宜。
- `total = clip(raw, ±20)`。为什么要裁？因为价值网络的输出目标就是这个数；一个 60 s 的回合如果连续项累到 −50，`value_loss` 会被这一条样本主导，训练直接崩。裁到 ±20 之后，单条样本最多贡献 400 的平方误差，量级可控。

### 3.5 五个数怎么读

| 回合类型 | progress | step | action_rate | clearance | terminal | total |
|---|---|---|---|---|---|---|
| 普通一拍（前进） | `+1.0067` | `−0.01` | `0` | `0` | `0` | `+0.977` |
| 到达那一拍 | `+0.0670` | `−0.01` | `0` | `0` | `+15` | `+15.037` |
| 碰撞那一拍 | 少量 | `−0.01` | `0` | `−0.050` | `−10` | `−10.044` |
| 超时/卡死那一拍 | 少量 | `−0.01` | `0` | `0` | `−5` | `−5` + 连续项 |
| 3 m → 2 m（作业 2） | `+0.3400` | — | — | — | — | — |
| 2 m → 3 m（作业 2） | `−0.3233` | — | — | — | — | — |

最后两行的不对称（`0.3400` vs `−0.3233`）全部来自那个 `γ = 0.99`：`γφ(2) − φ(3) = 0.99·(−0.0667) − (−0.1) = +0.034`，乘 10 得 `+0.34`；反向是 `0.99·(−0.1) − (−0.0667) = −0.0323`，乘 10 得 `−0.323`。**同一个距离变化，靠近比远离「值钱」1%**——这就是折扣因子在奖励里的样子。

> 这张表的 progress 全是**欧氏势**算的（验收第 8、9 项直接调 `reward_terms()`，不经过环境）；环境里跑的时候用的是路径势，同一拍的数字会不同——但 `step`、`action_rate`、`clearance`、`terminal` 四项一模一样。

---

## 4. 回合账本：六种结局与判定顺序

`episode.py` 里的 `EpisodeTracker` 是一个「账本」：它记时间、记步数、记走了多远、记最小净空、记最近回波，然后回答一个问题——**这一拍结束了吗？怎么结束的？**

### 4.1 五种失败 + 一种成功

| 结局 | 判据 | `terminated` | `truncated` | 为什么这么定 |
|---|---|---|---|---|
| `reached` | 到目标中心 ≤ `GOAL_RADIUS = 0.25 m` | `True` | `False` | 唯一的成功；且必须**没撞过** |
| `collision` | 车圆（半径 0.22）与障碍相交 | `True` | `False` | 硬约束，撞了就结束 |
| `out_of_bounds` | 车心出地图边界 > `OOB_MARGIN = 1.0 m` | `True` | `False` | 逻辑上不该发生 → 说明有 bug |
| `timeout` | `t ≥ EPISODE_T_MAX = 60 s` | `False` | `True` | 不是结束，是「不等了」 |
| `stuck` | 4 s 窗口内净位移 < 0.10 m | `False` | `True` | 同上 |
| `running` | 以上都不是 | `False` | `False` | 继续 |

`classify()` 里的顺序是**写死**的，而且不是随便排的：

```python
if collided:        return "collision", True
if reached:         return "reached", True
if out_of_bounds(): return "out_of_bounds", True
if timeout():       return "timeout", False
if stuck():         return "stuck", False
return "running", False
```

为什么碰撞在到达前面？因为「擦墙进圈」不算成功（见 3.4）。为什么出界在超时前面？因为出界是 bug，而 bug 应该报得越早越好——如果先报超时，你会以为「这回合只是开太久了」，永远查不到那个把车送出地图的 bug。

### 4.2 为什么 `stuck` 用净位移，不用速度

这是本阶段第二个想清楚的问题。速度为零意味着什么？**两种完全不同的情况**：

1. 车停在目标圈里（好）；
2. 车在墙前空转、轮子打滑，或者原地画圈（坏）。

所以「速度为 0」这个判据本身没有信息量。而**净位移**能分辨：

```python
def stuck(self) -> bool:
    if self.t < STUCK_WINDOW:          # 4.0 s
        return False
    # 找 4 秒前的那条历史记录，比较「现在」与「那时」的直线距离
    for tt, px, py in self._history:
        if tt >= self.t - STUCK_WINDOW:
            return math.hypot(x - px, y - py) < STUCK_DISP   # 0.10 m
    return False
```

注意两点：

- **用「净位移」而不是「路程」**：原地画圈的路程可以很大，净位移是 0。这正是要抓的。
- **是 `<` 不是 `<=`**：净位移正好 0.10 m **不算**卡死。作业 3 的 14 个用例里专门有一个卡在这个边界上。

为什么窗口是 4 s？因为 DWA 的卡死检测用的是 2 s（`DWA_STUCK_TIME`），环境要比控制器**更宽容**：控制器认为「我卡了、我要倒车」的时候，环境不该已经判你死了。4 s 给了两次「倒车—再试」的机会。

### 4.3 一个必须写下来的坑：地图外不是碰撞

`collides()` 只有两行：

```python
def collides(grid, x, y) -> bool:
    if not grid.in_bounds_xy(x, y):
        return False                      # ← 地图外不算碰撞
    return float(grid.clearance(x, y)) < ROBOT_RADIUS
```

为什么地图外不算碰撞？因为 `grid.clearance()` 在越界时会把索引**夹到边界格子**，而边界格子是墙，距离场读数是一个很小的数——于是「车飞出地图」会被报成「撞墙」。真相是：出界由 `out_of_bounds` 管（超过 1.0 m 才报），碰撞由 `collides()` 管，两者**不能互相冒充**。

这个坑在开发的第 3 天出现过：一张图上验尸报告写着「collision at (24.6, 10.2)」，而地图只有 20×20。修法就是上面那两行——一处判断，两个调用方（`env.step()` 和 `tracker.collided()`）都走它。

---

## 5. 观测 123 维：逐段解释

`config.py` 把每一段的起始下标都定义成常量（`OBS_IDX_DG`、`OBS_IDX_SEM_RATIO`…），`observation.py` 里的 `OBS_SLICES` 把「名字 → 切片」写成一张表。**任何硬编码的 `obs[7:115]` 都是 bug**，因为这张表会被 `describe_obs()` 打印出来对照。

### 5.1 12 段，覆盖 0–122

| 切片 | 维度 | 名字 | 内容 | 归一化 |
|---|---|---|---|---|
| `[0, 1)` | 1 | 目标距离 | `min(d_g / 30, 1)` | ÷ `OBS_DG_SCALE = 30` |
| `[1, 3)` | 2 | 目标方位 | `sin θ_g, cos θ_g` | 天然 ∈ [−1,1] |
| `[3, 5)` | 2 | 自身速度 | `v/V_MAX, w/W_MAX` | 各自上限 |
| `[5, 7)` | 2 | 上一步动作 | `a_prev` 原样 | 已经是 [−1,1] |
| `[7, 43)` | 36 | 激光帧 1（最旧） | 36 个扇区的最小距离 | ÷ `LIDAR_R_MAX = 8` |
| `[43, 79)` | 36 | 激光帧 2 | 同上 | 同上 |
| `[79, 115)` | 36 | 激光帧 3（最新） | 同上 | 同上 |
| `[115, 118)` | 3 | 前向净空 | 正前/左前/右前 30° 楔形最小距离 | ÷ `OBS_CLEARANCE_REF = 1.0`（会裁到 1） |
| `[118, 119)` | 1 | 语义占比 | 家具+行人的像素占比 | 天然 ∈ [0,1] |
| `[119, 120)` | 1 | 行人数 | `min(n/5, 1)` | ÷ `OBS_PED_COUNT_SCALE = 5` |
| `[120, 122)` | 2 | 行人方位 | `sin, cos`（最近的 5 个的平均） | 天然 ∈ [−1,1] |
| `[122, 123)` | 1 | 最近距离 | 本帧最小回波 | ÷ 1.0（会裁到 1） |

`1 + 2 + 2 + 2 + 36×3 + 3 + 1 + 1 + 2 + 1 = 123`。作业 1 要求你把这 12 段全部列出来，并验证**覆盖 `0..122` 恰好一次**——这是一个能一行代码写错、但错了以后维度仍然「看起来对」的地方。

**行人那几维现在是真的会动的**：`emr_env.step()` 每拍先调 `stage8_dynamic.pedestrian.step_all()` 把行人往前推 0.1 s，再判 `hits_pedestrian()`（撞人 ⇒ `collided=True`、`hit_pedestrian=True`）。`easy / medium / hard` 三档的 `n_ped=0`，只有 `dynamic` 档有 4 个人，所以**本阶段的验收数字全部跑在没有行人的图上**——这是刻意的：先把静态契约钉死，再让世界动起来。

### 5.2 为什么历史帧要在 `reset()` 时用当前帧填满

`ObservationBuilder.reset(ranges)` 里没有把三帧清零，而是：

```python
frame = to_bins(ranges)                 # 当前这一帧
self._hist = [frame] * OBS_HISTORY      # 三帧都是它
```

**如果填 0 会怎样？** 0 在归一化之后表示「距离 0 m」，也就是**贴脸**。于是回合的第一拍，策略看到的是一张「三面都是墙、最近距离 0」的图——它会立刻学会「开局先倒车」。这个 bug 的表现是「训练前期成功率极低、但一旦动起来就正常」，非常难查。

填当前帧的语义是**「过去两拍我没动过」**，这是事实（reset 的时候车确实没动），也和第一拍 `step()` 之后的真实历史连续。这是本阶段第三个真踩到的坑。

### 5.3 36 个扇区为什么够用

360 束 ÷ 36 扇区 = 每扇区 10 束，扇区角宽 10°。前向净空用的三个楔形是 ±15°（`CLEARANCE_WEDGE_DEG = 30`，半角 15），左右两个楔形与正前**不重叠**：角度表是 `-π + i·2π/n`，楔形筛选 `d = (ang − center + 180) % 360 − 180`，区间 **左闭右开** `[-15, 15)`。

为什么强调左闭右开？因为闭区间会让 `+15°` 那一束**同时属于两个楔形**，而两个楔形的中心差 30°——实测出现过「左边 1.00 m 被读成 0.50 m」，就是把右前楔形的近点算进了左前。这类错误在图上完全看不出来，只有对着数字才抓得到。

---

## 6. Gymnasium 契约：`reset` / `step` / `info`

### 6.1 `reset()` 必须做的事

```python
obs, info = env.reset(seed=0)
```

`reset(seed=...)` 里按顺序做了 9 件事：

1. `super().reset(seed=seed)`（Gymnasium 要求）；
2. 如果给了 `seed`：重建 `self._rng = default_rng(seed)`，并且——**如果地图不是「钉住的」——清掉 `self.map_seed`**；
3. 抽地图（或沿用上一张）；
4. 位姿 = `[start_x, start_y, wrap_angle(start_yaw), 0, 0]`；
5. `self._prev_action = zeros(2)`；
6. 扫一帧激光，`self._ranges = scan(...)`，然后用它 `_builder.reset(ranges)`；
7. 渲染语义图，`_n_sem_ticks = 0`；
8. 建账本 `EpisodeTracker(...)` 并 `reset(state)`；
9. **建路径势**：`plan(grid, start, goal)` → 成功就 `PathPotential.from_path(smooth_path(plan.path, grid))`，
   并把 `self._phi` 记成起点的 φ；规划失败则 `self._potential = None`，退回欧氏势。返回 `obs, info={map_seed, difficulty, start, goal, distance}`。

**第 2 步里那个「钉住」是本阶段第四个坑。** 最初的写法是「给了 seed 就换地图」。结果：同一个 seed 连调两次 `reset()`，第一次抽到地图 A 并消耗了 RNG；第二次因为 `self.map_seed` 已经被写上 A，`_pick_map()` 直接沿用它、**不再消耗随机数**——于是后面激光噪声的随机序列整体错位，两次的观测不一样。验收第 4 项就是抓这个的。

修法是在构造函数里记一个 `self._map_pinned = (map_seed is not None)`：**构造时/`set_map()` 指定的地图是钉住的**（不许换），**只有 `reset(seed=)` 抽出来的那张不钉住**（下次给了 seed 就重抽，让 RNG 序列重新对齐）。`set_map()` 里会把它置回 `True`。

### 6.2 `step()` 里的 11 步顺序

```text
   ① a = clip_action(action)                     越界动作裁到 ±1，不报错
   ② prev_distance ← 当前距离
   ③ new_state = execute(prev_state, a, dt=0.10)
   ④ collided = collides(grid, new_state[0], new_state[1])     ← 新位姿！
   ⑤ state ← new_state
   ⑥ 行人先动：peds = step_all(peds, grid, new_state[:2], dt=0.10, rng=self._ped_rng)
      collided |= hits_pedestrian(...)           ← 撞人和撞墙是同一类事故
   ⑦ new_distance；reached = (new_distance ≤ 0.25)
   ⑧ ranges ← scan(...)（10 Hz，每拍都扫）；min_range
   ⑨ tracker.observe(new_state, min_range, 0.10)  ← 记时间、路程、净空
   ⑩ outcome, terminated = tracker.classify(...)；truncated = outcome in ("timeout","stuck")
      terms = reward_terms(..., truncated_fail=truncated, phi_prev=…, phi_new=…)
   ⑪ 每 2 拍重算语义图 → 拼观测 → 填 info → 返回五元组
```

四个顺序不能换：

- **④ 必须在 ③ 之后**：在新位姿上判碰撞，否则「撞进墙」要晚一拍才报；
- **⑥ 必须在 ④ 之后、⑦ 之前**：行人在这一拍里也要走 0.1 s，撞人要在「人已经挪完」之后再判；
- **⑨ 必须在 ⑦ 之后**：`observe()` 记的是新位姿与新的 `min_range`；
- **⑩ 必须在 ⑨ 之后**：奖励要用 `tracker` 记下的 `min_range`，而 `truncated` 又要先算出来才能给 `−5`——**先分类、再算奖励**，否则超时/卡死那拍的终局罚记不进去。

### 6.3 `info` 的 19 个字段（验收只钉 11 个必需项）

`info` 不是给策略看的，是给人看的。它每拍都带：

```text
   outcome / success / failure / hit_pedestrian / t / distance / travelled
   min_clearance / min_range / n_peds / min_ped_dist / v / w
   map_seed / difficulty / reward_terms / sem_ratio / clearance（三楔形） / bins（36 扇区）
```

`verify` 第 16 项只要求「**11 个必需字段**齐全，`failure ∈ FAILURE_MODES ∪ {None}`」——行人那四个（`n_peds` / `min_ped_dist` / `hit_pedestrian` / 语义里的行人像素）是后加的，加字段不改契约，所以检查器不拦。**为什么 `failure` 只能是那五个值？** 因为统计失败原因时，任何 `UNKNOWN` 都会让「哪一类失败最多」这个问题失去意义——这是《写作规范》里那条「失败必须归类，不许 UNKNOWN」的来源。

回合结束时，`info` 里会多一个 `result`（`EpisodeResult`），带 `outcome / success / t / steps / travelled / min_clearance / distance / map_seed / difficulty`，可以直接写成一行 CSV。

### 6.4 `check_env` 抓到了什么

`gymnasium.utils.env_checker.check_env(env, skip_render_check=True)` 是本阶段唯一一个「第三方裁判」。它检查：

- 观测/动作空间的 `shape`、`dtype` 与 `reset()`/`step()` 返回的是否一致；
- `obs` 是否在 `observation_space` 的界内（本阶段是 [−1, 1]，实测范围 `[0.000, 1.000]`）；
- `reset(seed=...)` 之后 `np_random` 是否被正确设置；
- `step()` 返回的是不是 5 元组、`terminated`/`truncated` 是不是 `bool`；
- `info` 是不是 `dict`。

它**抓不到**的：数值对不对（`obs[0]` 是不是真的目标距离）、奖励设计好不好、终止条件合不合理。所以后面还有 19 项自己写的检查。

> 一个小事实：`verify_stage6.py` 的 docstring 里写的是「16 项检查」，而实际跑出来是 20 项。这是一个真实的文档漂移——**验收报告里的数字永远是命令跑出来的那个**，docstring 只是注释。

---

## 7. 完整流程：一次 `reset → step → terminate` 的 215 拍

这一节用 `stage6_env/outputs/stage6_episode_trace.png` 里那个真实回合，把一拍一拍拆开。回合由阶段 4 的 A\* 规划 + 阶段 5 的 DWA 驱动（`drive_to_goal()`），**不是随机动作**——随机动作 160 拍也到不了终点，这是第五个坑。

### 7.1 开局：`reset(seed=...)`

```text
   map_seed = 2000（test 区）       difficulty = easy
   起点 (11.775, 10.225) 朝向 101.7°      目标 (12.025, 1.175)
   d_g ≈ 12.2 m（图上蓝线起点）
   三帧激光历史 = 当前帧 ×3（见 5.2）
   语义图渲染一次，_n_sem_ticks = 0
```

### 7.2 每 0.1 s 发生什么

| 拍 | t (s) | 图上能看到 | 内部发生了什么 |
|---|---|---|---|
| 1 | 0.1 | `d_g` 12.3 → 12.2 | `limit_twist` 把 v 从 0 拉到 0.1 左右（滞后 0.08 s） |
| 2 | 0.2 | 语义图**第一次换新**（`_n_sem_ticks % 2 == 0`） | `SEM_EVERY=2` 生效 |
| ~18–22 | 1.8–2.2 | 前沿净空 8.0 → **4.4** 再回 8.0 | 穿过门洞；`min_range` 掉到 4.4，clearance 项仍为 0（margin > 0.30） |
| ~40 | 4.0 | 最近障碍 2.5 → 3.5 | 走廊变宽；`progress` 每拍 `+0.02` 左右 |
| ~90 | 9.0 | 最近障碍掉到 **1.0** | 第一次贴墙；clearance 开始罚（`margin = 1.0 − 0.22 = 0.78 > 0.30`，还没罚） |
| ~130 | 13.0 | 最近障碍 2.6，d_g ≈ 4.0 | 拐过第二个弯；DWA 局部目标在换 |
| ~200 | 20.0 | 前沿净空 → 1.0，d_g → 0.5 | 目标圈前最后一次减速 |
| 215 | 21.5 | `d_g` → 0.2 | `reached`：`d ≤ 0.25` |

### 7.3 最后一拍：奖励与终止

```text
   ① a = clip(action)                          DWA 给的 (v, w) → 动作
   ③ new_state = execute(...)                  车心进到目标圈里
   ④ collided = collides(grid, x, y)           False（净空 0.29 m > 0.22）
   ⑦ reached = (d ≤ 0.25) → True
   ⑩ classify → ("reached", True)；truncated = False
      reward_terms(..., reached_goal=True, collided=False, truncated_fail=False)
        progress = 10·(0.99·φ' − φ)            路径势，末段一拍只有零点几分
        step     = −0.01
        terminal = +15.0
        total    = +15.037（验收第 8 项实测）
   → 返回 (obs, +15.037, True, False, info)
```

**这一拍的 `total` 和 `+15` 差多少？** 差的就是 `progress + step`——`+0.03 − 0.01 = +0.02`。验收第 8 项把这件事钉成数字：`到达：terminal=+15.0、progress=+0.0670、总计=+15.037`。

> 手算坑：如果你算「到达 = 15 − 0.01 − 0.05 = 14.94」对不上 `15.037`，八成是忘了 progress，或者把 clearance 当成了必扣项（净空够大时它是 0）。

### 7.4 整条回合的账

| 量 | 值 | 怎么来的 |
|---|---|---|
| 拍数 | 215 | `tracker.steps` |
| 时长 | 21.5 s | `steps × CONTROL_DT` |
| 连续奖励合计 | **+17.89** | 五项里除 `terminal` 之外的累加 |
| 终局奖励 | **+15** | 一次给 |
| 总回报 | **+32.89** | `+17.89 + 15` |
| 结局 | `reached` | `tracker.summary()` |

**注意 `+17.89` 与 `+15` 是同一个量级**——连续项不是「零钱」，它才是主要信号，这正是下面 8.3 第一个数字要讲的事。

---

## 8. 验收：20 项，全过

### 8.1 怎么跑

```powershell
$env:PYTHONIOENCODING='utf-8'; [Console]::OutputEncoding=[Text.Encoding]::UTF8
D:\Miniconda3\envs\emr\python.exe -m stage6_env.verify_stage6
```

跑完会写 `stage6_env/outputs/stage6_report.txt`（47 行）与两张图。本机最近一次：

```text
检查项 20，通过 20，失败 0
总耗时 9.7 s
单步耗时：均值 2.53 ms、P95 3.08 ms、吞吐 395 步/秒
```

### 8.2 20 项检查

| # | 检查项 | 判据（含数字阈值） | 实测 |
|---|---|---|---|
| 1 | 第三方检查器 | `check_env` 不抛异常 | 无异常（0.41 s），观测空间 (123,)，动作空间 (2,) |
| 2 | 观测空间 | shape `(123,)`、`float32`、全有限、∈[−1,1] | 范围 `[0.000, 1.000]` |
| 3 | 观测前 7 维 | 与解析值逐位比，最大差 < `1e-6` | `9.05e-09`；`d_g=21.694 m`、`θ_g=+52.4°` |
| 4 | `reset` 复现 | 同 seed 逐位相同；四个 seed 抽出四张图 | `map_seed=133` 逐位相同；`[133, 612, 895, 150]` |
| 5 | 动作裁剪 | `a=(−5,5)` 与 `a=(−1,1)` 走出同一状态 | 逐位相同，`v=0.000 ω=0.300` |
| 6 | 奖励自洽 | `r` 等于五项之和再裁剪，差 < `1e-9` | 60 步最大差 `0.00e+00`；`|r| ≤ 20.0` |
| 7 | 势函数 | `φ` 值域 [−1,0] 且单调，`φ(30)=−1` | `φ(0)=−0.000`、`φ(20)=−0.667`、`φ(30)=−1.000` |
| 8 | 终局项 | 到达 `+15`、碰撞 `−10`，二者覆盖连续项 | 到达 `+15.0`/总 `+15.037`；碰撞 `−10.0`/总 `−10.044`；普通步 `+0.977` |
| 9 | 进度符号 | 靠近为正、远离为负 | 3→2 m `+0.3400`，2→3 m `−0.3233` |
| 10 | 到达终止 | `terminated=True`、`truncated=False`、`outcome=reached` | 16.8 s、168 步 |
| 11 | 碰撞终止 | `terminated=True`、`outcome=collision` | 4.6 s，最小净空 `0.200 m`（车半径 0.22） |
| 12 | 卡死截断 | `truncated=True`、`outcome=stuck` | 4.0 s 后触发，`t=4.0 s` |
| 13 | 超时截断 | `truncated=True`、`t≈60`（±0.11） | `t=60.00 s`、600 步、墙钟 1.69 s |
| 14 | 出界终止 | 放到地图外 → `out_of_bounds`、`terminated=True` | `x=25.0 m`（地图宽 20.0 m） |
| 15 | 相机节拍 | 4 拍的换帧情况 = `[F,T,F,T]` | `SEM_EVERY=2`，实测一致 |
| 16 | `info` 契约 | 11 个必需字段齐全，`failure ∈ FAILURE_MODES ∪ {None}` | 齐全，`failure=None`，`outcome='running'` |
| 17 | 动作接口往返 | 200 组 `(v,ω)` → 动作 → 回读，最大差 < `1e-6` | `3.57e-08` |
| 18 | 确定性 | 同 seed + 同动作 → 观测与奖励逐位相同 | 60 步逐位相同，累计奖励 `+5.545` |
| 19 | 起始位姿 | 车头朝向目标 ≤ 60° | 20 张图最大偏角 `58.6°` |
| 20 | 吞吐 | 进程 CPU 时间、5 轮中位数 ≥ `300 步/秒` | 中位数 `400 步/秒`（2.50 ms/步）；五轮 CPU `400, 400, 427, 356, 376`；墙钟 `382, 416, 432, 341, 397`；8 并行约 `3200 步/秒` |

20 项里有 6 项是**跨模块**的（第 1、3、9、15、17、20），这是《写作规范》要求的「至少一项跨实现对照」的落地：不是自己跟自己比，而是拿 `config` 的公式、拿 `lidar` 的函数、拿 `gymnasium` 的检查器来对照。

### 8.3 三个数字要读懂

**① `+17.89` vs `+15` —— 连续项与终局项同量级：塑形项才是主信号，终局项是一次性确认。**

一个 215 拍的回合，连续项累加 `+17.89`，最后一下再给 `+15`。`+17.89` 里绝大部分是进度项：换成路径势之后，满速一拍大约拿 `10 × 0.06/9.23 ≈ +0.065`，215 拍就是十几——**塑形项承担了「往哪儿走」的全部日常信号**，终局项只负责「到了」。

这也是为什么图和文档会打架：那张图的下栏标题还写着「所以曲线平到看不见」，那是 `R_PROGRESS_SCALE` 还是 5、势还是 `−d/12` 的版本；现在蓝线一路爬到 20。**数字变了，结论也要跟着改**——这类「图注与曲线矛盾」正是最该被读出来的一种漂移。

机制上有两层：第一层是**折扣**，`γ^t` 让越早的奖励越不值钱，215 拍的 `γ^215 ≈ 0.116`，所以早段的 progress 打了 1 折；第二层是**设计**，终局项必须比「磨蹭到 60 s 的所有连续项之和」更大，否则策略会学会「不结束、慢慢磨」。粗算：60 s 全是普通步，连续项最多 `60 × (+0.01)` 量级，`+15` 稳稳压住。

**② `1.6–1.7 ms` 是空载参考，`2.50 ms` 是本机实测 —— 中间差的是「机器在忙 + reset 变贵了」，不是「代码退化」。**

`__init__.py` 里写的 `1.6–1.7 ms`（激光 1.4 + 观测 0.08 + 语义 0.06/拍 + 物理 0.05）是空载时的分解，对应 `590–640 步/秒`；验收报告里这次跑出来是 `2.50 ms`、`400 步/秒`，因为这台机器上同时跑着文档、编辑器和别的 Python 进程。另外自 15:25 起 `reset()` 里多了「A* 规划 + 路径平滑 + 建 PathPotential」，那笔开销按每回合摊进单步，也把均值抬高了一截。

所以第 20 项的判据写的是「**进程 CPU 时间、5 轮中位数、门槛 300**」，而不是「墙钟 500」。墙钟在 `341–432` 之间跳，CPU 中位数是 `400`——**中位数是对抖动的答案，CPU 时间是对「别人抢我 CPU」的答案**。同一份代码我今天在这台机器上跑了几次，中位数在 `337–457` 之间跳——数字在动，判据不动。最早一次测出 `327 步/秒`，差一点就去改代码了，其实只是机器忙。

**③ 检查器把 `timeout` 与 `stuck` 都算 `truncated` —— 第 12、13 项钉的是同一件事的两面。**

第 12 项（卡死）与第 13 项（超时）判据不一样（一个是 `t=4.0`，一个是 `t=60.00`），但都要求 `truncated=True` 且 `terminated=False`。这不是「顺手写的」，而是 1.2 节那条 bootstrap 契约的验收：**如果哪天有人把 `stuck` 也算成 `terminated`，第 12 项立刻红**。换句话说，20 项检查里有一项是在保护「阶段 7 的价值估计不会系统性偏低」这件事——它跟「车能不能到终点」看起来毫无关系。

### 8.4 图里必须看出来的三个东西

`outputs/stage6_episode_trace.png` 上两栏、四组曲线：

1. **蓝线（`d_g`）几乎单调下降，但绿线（前沿净空）在 2 s 处有一个 8.0 → 4.4 的坑**——那是门洞。蓝线不管门洞，绿线管；两条线一起看才知道「为什么绕了一下」。
2. **红线（最近障碍）在 9 s 与 13 s 各有一个极小值**——那是两次贴墙。看 `clearance` 曲线（下栏绿线，一直贴在 0）就知道：这两次净空都还在 0.30 m 以上，所以没罚。
3. **下栏的累计曲线：蓝线（progress）爬到 `+20` 左右，终局那一竖是 `+15`**——两条线第一次成了同一个量级（这就是 8.3 ① 的图形版，也是图注还写着「平到看不见」的讽刺）。灰色线（`-0.01`/步）与蓝线方向相反，说明「租金」一直在扣，只是被 progress 盖住了。

`outputs/stage6_outcomes.png` 是 2×2：左上/右上是一张 easy 图的全局与放大（结局 `reached`），左下/右下是一张 hard 图的全局与放大（结局 `collision`）。**放大图里的车体圆是手画的**——`draw_map(show_robot=True)` 画的是**起点位姿**，不是当前位姿，这是第六个坑。

### 8.5 诚实边界

- **这个环境比真机干净得多**：激光只有 0.2° 抖动 + 1 cm 噪声 + 0.5% 丢点，没有反光板、没有玻璃、没有动态遮挡；语义图是完美 BEV 渲染，没有分割误差。所以阶段 7 训出来的策略只能说明「在理想感知下能学会」。
- **行人只有 4 个、策略是脚本式的**（`dynamic` 难度），不是真人行为模型。动态避障的结论不能外推。
- **单环境 400 步/秒**意味着 8 个并行环境约 `3200 步/秒`；一个 100 万步的训练要跑约 6 分钟纯采样——加上更新，实际是小时级。这是「为什么阶段 7 要先跑 quick preset」的原因。
- **没有做「部分可观测」的严格化**：历史 3 帧是手工定的，没有验证 3 帧够不够（作业 6 只测了耗时，没测信息量）。

---

## 9. 常见坑速查表

| 症状 | 原因 | 改法 |
|---|---|---|
| 同 seed 两次 `reset()` 观测不一致 | `map_seed` 被上一次 reset 钉住，第二次没消耗随机数 | 加 `_map_pinned`；`reset(seed=)` 时若地图不是钉住的就清掉 `map_seed` 重抽 |
| 车跑出地图却报 `collision` | `collides()` 对地图外也查距离场，索引被夹到边界（边界是墙） | 越界交给 `out_of_bounds`；`collides()` 先判 `in_bounds_xy`，越界直接返回 `False` |
| 手算终局 `17−0.01−0.02=16.97` 对不上 `15.037` | 忘了 `progress`（`+0.0670`），也把 clearance 当成了必扣项 | 五项逐项打印 `reward_terms.describe()`，别心算 |
| 吞吐测出 `327 步/秒`，以为代码退化了 | 机器上有别的进程；墙钟读数被抢占污染 | 用 CPU 时间 + 5 轮中位数，门槛留余量（300）；墙钟只作参考 |
| 放大图里车画在起点 | `draw_map(show_robot=True)` 画的是 `spec.start`，不是当前位姿 | 放大图用 `show_robot=False`，自己 `plt.Circle((x,y), ROBOT_RADIUS)` |
| 随机动作跑 160 拍拿不到「到达」结局 | 随机动作在 20×20 m 的图里几乎不可能撞进 0.25 m 的圈 | 用阶段 4 的 A\* + 阶段 5 的 DWA 驱动（`drive_to_goal()`） |
| 累计奖励曲线与图注对不上 | 连续项从 `+5.95` 变成 `+17.89`（改 k、改势），图注却没跟着改 | 分开画；跑完 verify 先读 `outputs/*.png` 的标题，再抄数字 |
| `info` 里 `to_bins`/`wedge_clearance` 每拍都重算 | 它们不在 `step()` 的缓存里，是 1.56 ms 之外的**固定开销** | 知道就好：这是「给人类看的字段」的代价，别在训练循环里读它 |
| 手算 progress 与 `info` 差 `0.135`，别的四项都对 | 环境有 A* 路径时用的是 `PathPotential`，你按 `−d/30` 算的 | 取 `env._potential.value(env.state[:2])` 在 `step` 前后各一次，当 `phi_prev`/`phi_new` 传进去（hw2 就是这么对的） |
| 卡死判得太早，DWA 一倒车就被判死 | 用了 DWA 的 2 s 窗口，而环境窗口是 4 s | 环境必须比控制器宽容；`STUCK_WINDOW=4.0` |
| 历史帧 reset 时填 0，开局就倒车 | 0 归一化后表示「贴脸」，策略以为三面是墙 | `ObservationBuilder.reset()` 用当前帧填满三帧 |
| `obs` 里混进了 `grid.dist` | 图省事直接查距离场（上帝视角） | 观测只能来自 `state` + 历史 + 传感器；真机没有距离场 |

**一句教训：这 12 行里没有一行是「算法写错」，全部是「约定、时机或视角没想清楚」。** 强化学习的调试之所以难，就是因为这类错误不会崩、只会让曲线难看一点——所以这一阶段宁可写 20 项检查，也不肯靠「看着还行」。

---

## 10. 作业

六道题，全部只依赖 `numpy` + 本项目模块，答案在 `homework/答案.md`。

| # | 文件 | 难度 | 一句话 |
|---|---|---|---|
| 1 | `hw1_obs_layout.py` | ★★☆ | 手算 123 维观测的前 7 维与 118–122 维，与 `env.step()` 逐位对比 |
| 2 | `hw2_reward_breakdown.py` | ★★☆ | 自己实现五项奖励，随机 40 步验到手算与 `info["reward_terms"]` 差 < `1e-9` |
| 3 | `hw3_terminate_or_truncate.py` | ★★☆ | 从五元组判 `(outcome, terminated, truncated)`，覆盖五种失败 + `reached` + `running` |
| 4 | `hw4_potential_shaping.py` | ★★★ | 数值验证两条望远镜恒等式，量出「少写一个 γ」的偏差 |
| 5 | `hw5_scan_to_features.py` | ★★☆ | 从 360 束算 36 扇区、三楔形、最近距离，再用 0.45 m 窄缝说明「单帧够转向、碰撞要看整段」 |
| 6 | `hw6_step_cost.py` | ★★★ | 把一步拆成五块计时，再解释「为什么减半束数不省时间、为什么阶段 6 不动它」 |

详见 `stage6_env/homework/README.md`。

---

## 11. 下一步：阶段 7

| 阶段 6 给出去的 | 阶段 7 怎么用 |
|---|---|
| `EMREnv`（Gymnasium 接口） | `make_vec_env(..., n_envs=8)` 直接包起来 |
| `terminated` / `truncated` 分开 | SB3 的 `VecEnv` 会自动区分 `done` 与 `truncated`，PPO 的 GAE 才算得对 |
| 123 维观测、2 维动作的 `Box` 空间 | 直接喂给 MLP 策略，不需要改一行 |
| `info["reward_terms"]` | 训练日志里分项记录，能看出「是进度项没学到，还是净空罚太重」 |
| `map_seed` / `difficulty` | 训练用 `train` 区（0–999），验证用 `val` 区（1000–1999），测试区只在最后跑一次 |
| 400 步/秒（单环境） | 8 并行 ≈ 3200 步/秒；100 万步约 5 分钟纯采样 |

**为什么要 8 个并行环境？** 因为 PPO 是 on-policy：每批数据用完就丢，采样速度直接决定墙钟时间。单环境 400 步/秒时，`n_steps=2048` 要 5 s 才凑一批；8 个环境并行后 0.7 s 一批，同样的墙钟能多跑 8 倍的更新。

**为什么先跑 quick preset？** 因为「环境对不对」和「超参对不对」是两个问题。quick preset（小网络、`n_steps` 小、几千步就停）能在 1 分钟内回答第一个问题：奖励在不在涨、`ep_len_mean` 是不是 200 左右、`info` 里的 `outcome` 分布是不是合理。如果 quick 都跑不出「奖励上升」，调超参是浪费时间。

---

## 附录 A 术语表

| 术语 | 一句话解释 | 本阶段的数字 |
|---|---|---|
| 回合 / episode | 从 `reset()` 到 `terminated or truncated` 的一段 | 上限 60 s = 600 拍 |
| 截断 / `truncated` | 不是结束，只是不等了；**仍然要 bootstrap** | 超时、卡死 |
| 终止 / `terminated` | 这个状态之后没有未来 | 到达、碰撞、出界 |
| 自举 / bootstrap | 用 `V(s')` 估计「还没发生的事」 | `truncated` 时必须保留 |
| 势函数 / potential | 把「离目标多远」映射成 `[−1,0]` 的数 | `φ(d) = −min(d,30)/30` |
| 势函数塑形 | `F = γφ' − φ`，整条轨迹的和只由端点决定 | `k=10`，`γ=0.99` |
| 动作重复 | 一拍控制 = 几个物理子步 | 5 个子步 × 0.02 s |
| 语义图 | 俯视视角的类别图（空/墙/家具/行人/目标） | 5 类，128×128 |
| 扇区 / bin | 把 360 束压成 36 个数（每 10 束取最小） | 36 扇区 × 3 帧 = 108 维 |
| 楔形净空 | 正前/左前/右前 ±15° 内的最小距离 | 3 维，米制，裁到 1 m |
| 净空 / clearance | 车心到最近障碍的距离**减去车半径** | `CLEARANCE_SAFE = 0.30 m` |
| 卡死 / stuck | 4 s 内净位移 < 0.10 m | 判 `truncated` |

## 附录 B 本阶段新增文件

```text
   stage6_env/
   ├── __init__.py            模块地图 + 三条语义 + 实测开销（65 行）
   ├── dynamics.py            动作 → 位姿：limit_twist + 5×RK4（111 行）
   ├── reward.py              五项奖励 + 欧氏势兜底（170 行）
   ├── episode.py             回合账本：六种结局与判定顺序（163 行）
   ├── potential.py           路径势：A* 路径 → φ = −(弧长 + |横向|)/L（90 行）
   ├── emr_env.py             Gymnasium 环境：reset/step/info 的全部接线（477 行）
   ├── verify_stage6.py       20 项检查 + 两张图（611 行）
   ├── ../stage8_dynamic/
   │   └── pedestrian.py      行人：出生、避让、每拍步进（326 行，本阶段借用）
   ├── homework/              6 道题 + 提示 + 答案（README/提示/6 骨架/答案）
   └── outputs/
       ├── stage6_report.txt  47 行验收报告
       ├── stage6_episode_trace.png
       └── stage6_outcomes.png
```

本阶段用到的「新」常量（全部在 `stage0_env/config.py`，一行都不许在脚本里写死）：

```text
   # 奖励（阶段 6 新增/调整）
   R_PROGRESS_SCALE    = 10.0     进度倍率，被 R_STEP 逼出来的
   PHI_DISTANCE_CAP    = 30.0     势函数饱和距离（= 地图对角线 28.3 m 之上）
   R_STEP              = -0.01    每步租金
   R_GOAL              = 15.0     到达
   R_COLLISION         = -10.0    碰撞
   R_TRUNCATED_FAIL    = -5.0     超时/卡死（截断）也要付的结局罚
   R_ACTION_RATE       = 0.02     动作速率惩罚系数
   R_CLEARANCE         = 0.05     净空惩罚系数
   CLEARANCE_SAFE      = 0.30     净空安全距离（米）
   REWARD_CLIP         = 20.0     单步奖励裁剪
   # 观测（阶段 6 调整）
   OBS_DG_SCALE        = 30.0     与 PHI_DISTANCE_CAP 同一个尺度
   # 回合账本（阶段 6 新增）
   EPISODE_T_MAX       = 60.0     回合上限（秒）
   STUCK_WINDOW        = 4.0      卡死判定窗口（秒）
   STUCK_DISP          = 0.10     卡死判定净位移（米）
   OOB_MARGIN          = 1.0      出界判定余量（米）
   FAILURE_MODES       = ("collision", "timeout", "stuck", "out_of_bounds", "error")
   # 节拍
   SEM_EVERY           = 2        由 CONTROL_DT 与 CAMERA_HZ 推出来
```

三条复现命令：

```powershell
# 1. 20 项验收（会写 outputs/stage6_report.txt 与两张图）
$env:PYTHONIOENCODING='utf-8'; [Console]::OutputEncoding=[Text.Encoding]::UTF8
D:\Miniconda3\envs\emr\python.exe -m stage6_env.verify_stage6

# 2. 手跑一个回合：A* 规划 + DWA 驱动，看 info 里的分项奖励
$env:PYTHONIOENCODING='utf-8'; [Console]::OutputEncoding=[Text.Encoding]::UTF8
D:\Miniconda3\envs\emr\python.exe -c "from stage6_env import EMREnv; from stage6_env.emr_env import act_twist; from stage4_astar.astar import plan, smooth_path; from stage5_dwa.dwa import DwaController; e=EMREnv(map_seed=2000); o,i=e.reset(seed=0); p=smooth_path(plan(e.grid, e.state[:2], e.goal).path, e.grid); c=DwaController(); n=0
while n<800:
    cmd=c.step(e.state,p,e.grid,e.goal); o,r,te,tr,info=e.step(act_twist(cmd.v,cmd.w)); n+=1
    if te or tr: break
print(n, info['outcome'], round(info['t'],1), 's')"

# 3. 作业（先跑空骨架看它怎么 FAIL，再填函数）
D:\Miniconda3\envs\emr\python.exe stage6_env\homework\hw1_obs_layout.py; echo "EXIT=$LASTEXITCODE"
```
