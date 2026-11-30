# 阶段 8：让路上有人 —— 撞人 20% → 0%，失败从一句话变成九类

> **前置**：阶段 6（`emr_env` 的接口契约）与阶段 7（价值型 agent）都跑通过；能指着 `emr_env.step` 说出「撞墙」是哪一行判的；知道 `DwaController.step` 的候选轨迹怎么采样。
> **产物**：`pedestrian.py`（491 行，四种行人策略）、`failure.py`（312 行，九个失败细类）、`policies.py`（239 行，六个对照策略）、`stress.py`（230 行，六场景 + 扫描）、`verify_stage8.py`（516 行，15 项检查 + 3 张图），加六道作业。
> **时间**：读完 70–90 分钟；自己跑一遍验收 1 分钟（实测 46.1 s）；六道作业 4–6 小时。

前面七个阶段的车，一直开在一个**没有人**的世界里。墙不动、家具不动、门洞不动，
唯一的意外是「撞上去」。这一阶段只加了一样东西：**人**。

就这一样东西，把整条流水线从头到尾改了一遍：观测多了 3 维，判定多了一个布尔，奖励多了一次事故，
验收多了 10 项检查，失败诊断从一个字符串变成九类。原因很朴素——墙是死的，人是活的。

## 学完这一阶段你会做到

1. 说清「撞墙」与「撞人」在代码里分叉的三处：**谁在动**、**判定阈值**（`0.22` 对 `0.22 + 0.25 = 0.47 m`）、**责任**（墙没有责任，人会让）。
2. 画出 social 行人的决策链：A* 绕墙 → 弧长前视 → 社交切线偏置 → 排斥叠加 → 个人空间环 → 硬分离，并逐层说出「删掉这层会看到什么」。
3. 给定一条 `EpisodeTrace`，用五个特征加四条阈值把它分进九个细类之一，并说出这个类名对应的**改法**。
4. 解释「离人近」**不能**写成硬约束：6 人走廊一条候选都不剩，`crowded` 成功率 100% → 40%；并改成「真撞否决 + 舒适扣分」（`ped_margin = 0`）。
5. 指出一个测试**没有区分度**（`crowded` 里人会躲，两个策略都 0% 撞人），并造出有区分度的那一版（`crossing`）。
6. 复现 15 项验收与 3 张图，并把 `0.57 m` 从 `0.22 + 0.25 + 0.10` 推出来。

**预计时间**：读完 70–90 分钟，动手 4–6 小时（含作业）。

---

## 0. 先看清楚我们在哪儿

阶段 6 结束时的世界是这样的：

```
grid.free ──► collides() ──► outcome="collision"
   ▲              ▲
   │              │
静态地图      机器人位姿（世界里只有这一样东西在动）
```

于是三句话成立：观测是「环境的函数」`obs = f(state, goal, ranges, sem)`；同 `(seed, 动作序列)`
跑两遍逐位相同；「失败」只有四个词（`collision / timeout / stuck / out_of_bounds`）。

阶段 8 放进第二个能动的东西，三句话全失效：

1. 观测变成 `f(state, 行人的历史)`——行人只由**帧数**决定，但你的位置决定了「哪个行人在我旁边」；
2. 行人不撞墙，却会**挡在候选轨迹上**，还会走到你下一步想去的地方；
3. 「失败」不再是一件事：一个 `stuck` 底下藏着三种完全不同的病。

### 0.1 为什么「撞墙」和「撞人」不是一回事

| | 撞墙 | 撞人 |
|---|---|---|
| 谁在动 | 只有车 | 车 + 人 |
| 判定半径 | `ROBOT_RADIUS = 0.22 m`（车心到墙面） | `0.22 + PED_RADIUS = 0.47 m`（两个圆心） |
| 对方会让吗 | 不会 | **social 会**，让到 0.57 m 的个人空间 |
| 责任 | 你全责 | 五五开 |

第三行是全部难点。墙不会因为你要过来而挪开，所以「离墙 5 cm 蹭过去」合法；人会**让**，
但只让到 0.57 m（`0.22 + 0.25 + 0.10`）。如果这个数也成了你的硬下限，两个人就站在同一个圆的
两侧互相谦让——谁都不动。

### 0.2 这一阶段多出来的东西

```
stage8_dynamic/
    pedestrian.py ──► 行人怎么走（四种 policy + A* 绕墙 + 社交避让 + 硬分离）
          ▲  spawn / step_all / hits_pedestrian
    stage6_env/emr_env.py ──► 行人先动、再判撞、写进 info
          ▲  run_trace / run_scenario
    failure.py ──► 一集一条轨迹 ──► 五个特征 ──► 九个细类
    policies.py ──► 六个对照策略（含 SocialDWA 的 obstacles= / social_weight=）
    stress.py ──► 六场景 × N 策略 ──► 压测总表 + 密度×速度扫描
```

`emr_env` 里**没有新模块**，只有十几行改动（撒人、行人先行、撞人判定、info 三字段）；
新逻辑全压在 `pedestrian.py`，靠一个 `n_ped` 选项开关。阶段 6 的契约一个字没改，只加了键。

---

## 1. 为什么最朴素的做法不够

三个真失败，都是这一阶段真撞过的，不是「假如」。

### 1.1 失败一：行人从机器人身上穿过去

第一版的签名是 `step_all(peds, grid, *, dt, rng=None)`——没有 `robot_xy`。于是行人的世界里
根本没有车，它只看得见墙和别的行人，然后笔直从车体中心走过去。更糟的是**你也不知道**：
`emr_env.step` 里没有 `hits_pedestrian`，行人穿过车体时 `collides()` 返回 `False`，回合继续，
日志干干净净。

这个 bug 不会让任何旧验收变红，因为它根本不产生「事故」。它只会让撞人率永远等于 0，
然后你得出一个漂亮的结论：**我的车很安全**。

修法有两半，缺一不可：`robot_xy` 变成必填关键字参数（不传就报错，让「忘记告诉行人车在哪」
在第一次调用时炸掉，而不是在报告里骗你）；环境侧补一条**独立**的判定 `hits_pedestrian`。
验收第 10 项钉的就是后者：正前方 1.2 m 放一个 `static` 行人，直行 40 拍必须 `collision`
且 `hit_pedestrian=True`。用 `static` 是故意的——它不躲，撞不到只可能是链路错了。

### 1.2 失败二：两个行人挤成一团

给每个行人都写上「朝目标走 + 躲别人」之后，出现了第二种事故：**相向而行的两个 social 行人重叠**。

原因是**对称**。A、B 迎面走来，各自用叉积定侧，算出的切线**互为相反数**；于是 A 往左让 0.5 m、
B 往右让 0.5 m。走廊只有 1.1 m 宽时，两边都是墙，两个「让」都不可行 → 退回原方向 → 继续顶 →
两个圆叠在一起。这是**局部博弈**的典型死法：每个人都在做对自己最优的决策，合起来是死锁。

工业界的解法是协商（social force 原文、ORCA 的半平面），代价是优先级与通信。本阶段选了便宜
十倍的办法：**事后硬分离**。

```python
def _separate(peds, grid, *, target):
    """最多 4 轮：找最近的一对，谁都不许让，各退一步。"""
    for _ in range(4):
        i, j, d = _closest_pair(peds)
        if d >= target:
            break
        push = 0.5 * (target - d)                      # 各退一半，正好补到 target
        for k, sign in ((i, -1.0), (j, +1.0)):
            cand = peds[k].pos + sign * push * unit
            if grid.in_bounds_xy(*cand) and grid.clearance(*cand) >= peds[k].radius:
                peds[k] = peds[k].with_pos(cand, ...)  # 会进墙就这一轮不动
```

三点值得记：**只在净空够时接受**（被推进墙比重叠更糟——穿墙是永远的视觉 bug，重叠只是难看）；
**`target = 2 × PED_RADIUS + 0.02 = 0.52 m`**，比「不重叠」的 0.50 m 多 2 cm，给下一拍留余量；
**4 轮**，一轮只处理最近的一对，6 人最多 15 对，够了——实测 300 拍最近两人 `0.519 m`，
重叠 0 次（判定阈值 0.45 m）。

### 1.3 失败三：社交行人被顶死在 0.57 m

第三个失败最贵，因为它不在行人模块里，而在**车的决策**里。

social 行人有一条个人空间规则：与车的距离不得小于 `0.22 + 0.25 + 0.10 = 0.57 m`，进了这个圈
就沿径向 + 切向退到环上。而车的 DWA 最初把「离人近」写成了**硬约束**：

```python
valid &= d_obs >= (ped_radius + ROBOT_RADIUS + social_gap)   # 0.47 + 0.30 = 0.77 m 禁入
```

6 个人挤在 1.1 m 宽的走廊里，这一条筛完**一条候选都不剩**（`n_valid == 0`）→ 控制器返回
`(v=0, ω=0)` → 车停死；车不动，行人也不动（它已退到 0.57 m 的环上，再退就撞墙）→ 双双超时。
实测 `crowded`（6 人）成功率 **100% → 40%**。这不是「保守一点」，这是**把车钉在地上**。

正确的写法在 `stage5_dwa/dwa.py:166`，注释就是那次事故留下的：

```python
# 行人当作圆：**真撞**（轨迹离圆心小于「车半径 + 行人半径」）才否决；
# 「靠得太近」改成扣分 —— 硬否决会让 6 个人的走廊一条候选都不剩，
# 车就停死在那里（阶段 8 的 crowded 场景实测过：成功率掉到 40%）。
valid &= d_obs >= (float(orad.max()) + self.radius)                    # 0.47 m，硬
desired = max(orad) + self.radius + social_gap                         # 0.77 m，软
total = total - social_weight * np.clip((desired - d_obs) / max(desired, 1e-6), 0.0, 1.0)
```

一句话：**安全约束必须是硬的（真撞才否决），舒适偏好必须是软的（近了扣分）**。
`SocialDwaPolicy` 的 `ped_margin` 默认就是 **0**，`social_weight = 0.8` 全用来扣分。§5.3 展开。

---

## 2. 行人模型

### 2.1 四种 policy：四种「人」

`spawn_pedestrians(..., policy=...)` 只认四个字符串。它们决定的是**目标怎么来**，不是「怎么走」——
后者四种策略共用同一套（A* + 前视 + 避让）。这样对照实验才有意义：换的只是人的意图，不是能力。

| policy | 目标怎么定 | 会躲车吗 | 用在哪 | 一句话 |
|---|---|---|---|---|
| `static` | 站着（速度 0） | 不会 | 对照组、hw1 | 「柱子」，用来证明「撞不到」不是运气 |
| `linear` | 两端点往返（`waypoints`） | 不会 | `queue` | 「通勤者」：只走直线，撞上算你倒霉 |
| `social` | 随机自由点，到了再抽 | **会**（切线 + 个人空间） | `sparse/crowded/fast` | 「正常人」：给你让那 0.57 m |
| `crossing` | 沿「起点—目标」的**法向**横穿 | 不会 | `crossing` | 「不看路的人」：横穿你的必经之路 |

后三种里只有 `social` 看车。这不是偷懒，是为了区分度（§5.4）：如果所有人都会躲，
撞人率永远测不出策略差别——车怎么开都没人撞上来。

### 2.2 A* 绕墙 + 弧长前视

行人没有 DWA，也没有学习，导航只有两步：

```python
ped.path = _plan_for(grid, ped.pos, ped.goal)                 # A*，radius=PED_RADIUS, margin=0.02
target, k = _path_target(ped.path, ped.pos, PED_LOOKAHEAD)    # 弧长前视 0.60 m
```

第一行就是阶段 4 的 `plan()` 原样复用，只把半径换成 `PED_RADIUS`。行人慢（0.3–1.4 m/s），
不做轨迹优化，A* 的折线已经够顺。

**为什么不能「朝目标直线走」**？因为墙。全向直线在拐角处把人顶进墙角，然后它开始抖：
直走、被挡、转向、再直走。`_path_target` 干的是「在折线上按**弧长**往前走 0.60 m」：

```python
s = project(path, xy)                    # 当前位置投影到折线，得到弧长坐标
s_t = min(s + lookahead, cum[-1])        # 前视点，但不许越过终点
k = searchsorted(cum, s_t) - 1           # 落在第 k 段
frac = (s_t - cum[k]) / (cum[k + 1] - cum[k])
return path[k] + frac * (path[k + 1] - path[k]), k
```

用弧长而不是「第 k 个点」，是因为 `smooth_path` 拉直后点距**不均匀**：按索引取，你会在直道上
跑 3 m、在拐角处 0.1 m 就换目标。前视也不是常数，而是**三级** `(0.60, 0.35, 0.20)`：

```python
for look in (PED_LOOKAHEAD, 0.35, 0.20):
    cand = ...                               # 用这一级前视算出的候选点
    if not _blocked(grid, cand, radius=ped.radius):
        break
```

为什么要有后两级——这是 bug ④（§7.4）的产物：0.60 m 的前视点在窄走廊里可能落在墙里，
于是这一拍判「无路可走」。三级退让让它在「只差 5 cm」的局面里仍能迈出去。

### 2.3 只有 social 会让人

```python
u = to_robot / d_robot                                  # 行人 → 车 的单位向量
if d_robot < PED_AVOID_RANGE and dot(base, u) > 0.2:    # 车在前进方向 ±78° 的扇形里
    side = 1.0 if cross(base, u) >= 0.0 else -1.0       # 叉积定侧：车在左就从右边让
    tang = np.array([-u[1] * side, u[0] * side])        # 与 u 垂直的切线
    blend = np.clip((PED_AVOID_RANGE - d_robot) / 0.80, 0.0, 1.0)
    cand = (1 - blend) * base + blend * (tang + 0.30 * base)
```

四个细节各有理由：

1. **`dot(base, u) > 0.2`**：只让「朝自己走过来」的车。`dot = 0.2` 对应 ±78.5°，车在侧后方时
   躲开毫无意义，反而会把人带进墙。
2. **叉积定侧**：`cross(base, u)` 的符号告诉你车在左还是右，往**反方向**让，两人从同一侧通过。
   若都往中间让，就会撞上。
3. **`blend` 随距离线性上升**：1.5 m 处 0，0.70 m 处 1。这个 0.80 m 的过渡带让「开始让」是连续的，
   否则车一进 1.5 m，人就横跳 0.3 m，看起来像瞬移。
4. **`+ 0.30 * base`**：切向里掺 30% 的「继续前进」。纯切向等于原地横移，人会停着打转；
   掺一点前进，让路的同时还在走——这是**让路**，不是让位。

之后叠一层软排斥：`w = 0.85 × (1 − d/1.5)²`，`push = −(diff/d) × w`，距离越近推得越狠。

### 2.4 个人空间：0.57 m 的环

切线解决「迎面」，解决不了「已经贴上了」。所以还有一层事后修正：

```python
if d_new < ROBOT_RADIUS + ped.radius + PED_PERSONAL_SPACE:      # < 0.57 m
    for deg in (50.0, 30.0, 0.0):                               # 先斜着退，再直着退
        ring = robot_xy + rotate(unit, ±deg) * (0.22 + 0.25 + 0.10)
        if free(ring):
            new_pos = ring
            break
```

环半径 `0.57 m` 不是拍的：前两项是「两圆刚好相切」，第三项 0.10 是人的心理余量（一个手掌）。
三个角度**从斜到正**：先试斜的，因为斜退还能保持前进方向，直退等于倒退走；`0°` 是窄走廊的兜底。
只在 `social` 里生效——其余三种的设定就是「不让」。

只沿径向推（不试切向）会怎样？车正对着人开，人就沿轴线一直退，退到墙根被顶死——这正是
「只能径向推开」那一版的实测结果：`crowded` 成功率 40%。加上 50°/30° 两个斜向候选之后，
人才能从车的侧面溜出去。

### 2.5 `with_pos` 为什么返回副本

`Pedestrian.with_pos(...)` 用 `dataclasses.replace` 出新的，不就地改。唯一原因：**回放**。
`run_trace` 把每拍的行人位置攒进 `meta["ped_tracks"]`（`(T, M, 2)`）；就地改的话存下来的全是同一个
对象，图里所有点都落在最后一拍——一个经典的「画出来是一堆重叠的点」。代价是每拍多分配 N 个小对象，
实测 4 人单拍 `0.464 ms`（预算 1.0 ms），不值得为这点开销换成深拷贝。

---

## 3. 环境集成

`emr_env` 只改了十几行，但顺序很讲究。

### 3.1 行人先行，再判撞

```python
new_state = execute(prev_state, a, dt=CONTROL_DT)              # 1. 车动
collided = collides(self.grid, new_state[0], new_state[1])     # 2. 撞墙？
hit_pedestrian = False
# 行人先动，再看有没有撞上：撞行人与撞墙是同一类事故，一次都不许有。
if self.peds:
    self.peds = step_all(self.peds, self.grid, new_state[:2], dt=CONTROL_DT, rng=self._ped_rng)
if hits_pedestrian(self.peds, new_state[:2], robot_radius=ROBOT_RADIUS):
    collided = True
    hit_pedestrian = True
```

**为什么行人先动**？「撞」是一个瞬时事件，需要明确的先后。先判撞再让人走，就会出现
「车开到人身上、人下一拍躲开」被判成没撞——车可以合法穿过人。反过来（人先走、再判）
等价于「这一拍结束时两个圆的距离」，只要有任何一拍重叠就判撞。物理上更保守，工程上更简单：
**先走到这一拍的终态，再问一句「有没有重叠」**。

还有个细节：`step_all` 传的是**新位姿**。行人在这一拍里看到的是「车已经开到了哪」，于是朝车的
未来位置让；用旧位姿会让让路总慢半拍，在 1.4 m/s 的 `fast` 场景里直接撞上。

### 3.2 `hits_pedestrian`：0.47 m 的硬阈值

```python
def hits_pedestrian(peds, xy, *, robot_radius):
    d = nearest_pedestrian_distance(peds, xy)
    return d < robot_radius + PED_RADIUS            # 0.22 + 0.25 = 0.47 m
```

严格小于：0.47 m 是「两圆相切」，相切不算撞，重叠才算。这个数不能调大（0.60 会把擦身而过
也算事故，成功率直接塌），也不能调小（0.40 等于允许 7 cm 重叠，图上看得出来）。注意它**没有**用
`grid.clearance()`——行人不在栅格里，用 `clearance` 查行人是这一阶段最容易犯的错（§8 第 3 行）。

### 3.3 `info` 的三个新字段

```python
info["n_peds"]         = len(self.peds)                                  # 4（dynamic 默认）
info["min_ped_dist"]   = nearest_pedestrian_distance(self.peds, new_state[:2])   # 米
info["hit_pedestrian"] = hit_pedestrian                                  # 必须是 bool
```

`hit_pedestrian` 要用 `bool` 而不是 `np.bool_`：`json.dumps` 不认后者，而 `result()` 要把整条
info 落盘。`min_ped_dist` 是**这一步结束时**的最近距离，不是整集最小值——整集最小值在
`run_trace` 里攒进 `trace.min_ped_dist`。一个是信号，一个是统计，第三张图用的是后者。

### 3.4 观测：119、120、121 三格

`OBS_DIM = 123`，十段：

| 区间 | 内容 | 维数 |
|---|---|---|
| `[0, 1)` | `d_g` | 1 |
| `[1, 3)` | 目标方位 `sin/cos` | 2 |
| `[3, 5)` | `v/V_MAX`、`ω/W_MAX` | 2 |
| `[5, 7)` | 上一步动作 | 2 |
| `[7, 115)` | 激光 3 帧 × 36 扇区 | 108 |
| `[115, 118)` | 前向净空 3 档 | 3 |
| `[118, 119)` | 语义占比 | 1 |
| `[119, 120)` | **行人数 / 5** | 1 |
| `[120, 122)` | **最近行人方位 `sin/cos`** | 2 |
| `[122, 123)` | 最近障碍距离 | 1 |

第 119 维是 `min(n_peds / OBS_PED_COUNT_SCALE, 1.0)`，`OBS_PED_COUNT_SCALE = 5.0`。
**为什么除以 5**：`PED_MAX = 6`，但 5 人已经「很挤」，第 6 人再给 1.2 只是噪声；除以 5 让
0–5 人铺满 `[0, 1]`，6 人截断在 1.0。验收第 8 项钉的就是它：`n_peds = 4` → `obs[119] = 0.80`。

第 120、121 维是最近行人在**机体系**下的 `sin/cos` 方位（`bearing = atan2(dy, dx) − heading`）。
用 `sin/cos` 而不是角度，因为角度在 ±π 处不连续：`+179°` 与 `−179°` 是同一方向，数字却差 358，
MLP 会把它们学成两个完全不同的输入。验收第 9 项拿解析方位对这两格，误差 `1.6e-08`，
是 `float32` 的底噪。

> 只有最近的那一个行人进观测。6 个全塞进去是 12 维，但 DWA 需要的是「哪个人挡路」，
> 用最近的那个近似，代价是看不见「两侧夹击」。

### 3.5 可复现：一个种子决定所有行人

```python
self._ped_rng = np.random.default_rng([int(spec.seed), int(n_ped), 0x5EED])
```

用**列表**做种子，让「地图种子」和「行人数」都参与：同一张图换人数，行人也得换位置，
否则 2 人的位置永远是 6 人的子集，扫描实验会互相污染。`0x5EED` 的作用只是把行人流与地图流
岔开——共用一个种子会让「换地图」和「换行人」纠缠，调试时分不清是谁变了。行人的随机源只在
spawn 和「到点重抽」时用到，行走本身是确定性的，所以「同 seed + 同帧数 → 逐位相同」
（验收第 11 项：25 拍后 4 个行人位置最大差 `0.0e+00 m`）。

---

## 4. 失败分类学

### 4.1 九个细类

`LABELS` 十项（九类失败 + `reached`），每一条都有判据，不是靠人眼看图（按顺序判，先中先得）：

| 细类 | 中文 | 判据 |
|---|---|---|
| `reached` | 成功到达 | `outcome == "reached"` |
| `hit_pedestrian` | 撞到行人 | `collision` 且 `hit_pedestrian` |
| `hit_wall` | 撞墙 / 家具 | `collision` 且非撞人 |
| `out_of_bounds` | 跑出地图 | `outcome == "out_of_bounds"` |
| `timeout_blocked` | 超时·被堵住（贴障碍、几乎不动） | `frac_tight > 0.5` 且 `mean_v < 0.10` |
| `timeout_oscillating` | 超时·原地来回摆（局部极小值） | `mean_abs_w > 0.30` 且 `progress_ratio < 0.50` |
| `timeout_slow` | 超时·在走但太慢 | 其余 `timeout` |
| `stuck_spinning` | 卡死·原地转圈 | `stuck` 且 `mean_abs_w > 0.30` |
| `stuck_blocked` | 卡死·顶住不动 | 其余 `stuck` |
| `error` | 环境报错 | 兜底 |

为什么 `timeout` 要拆三个？因为它在日志里是同一行，改法却完全不同：`timeout_blocked` 是
**规划**问题（换更宽的路径、加大净空代价）；`timeout_oscillating` 是**控制器**问题（局部极小值，
要加记忆或换 DWA）；`timeout_slow` 只是**速度参数**。只有一个 `timeout` 时，你会去调速度——
而真正的病是局部极小值，调一辈子也调不好。

### 4.2 五个阈值

| 常量 | 值 | 含义 | 为什么是这个数 |
|---|---|---|---|
| `V_STILL` | `0.05 m/s` | 「几乎不动」 | `V_MAX / 12`：1 拍 5 mm，10 拍拍不满一格 |
| `W_SPIN` | `0.30 rad/s` | 「明显在转」 | `W_MAX / 4`：1 拍 1.7°，10 拍 17°，肉眼可见 |
| `CLEAR_TIGHT` | `0.30 m` | 「贴着走」 | 车半径 0.22 + 8 cm，再小就是蹭 |
| `OSCILLATION_RATIO` | `3.0` | `|Δψ| 总量 / 净转角` | 来回摆一次，总量至少是净转角的 3 倍 |
| `PROGRESS_RATIO` | `0.50` | 「走了一半都没到」 | 60 s 预算下慢车也能走完一半 |

最后一个要说清楚：它**定义在 `failure.py:50`，但现在的分类器没用它**。`classify()` 用的是
`mean_abs_w > W_SPIN` 加 `progress_ratio < PROGRESS_RATIO`——比「转角比值」更抗噪（比值在净转角
接近 0 时会炸）。常量留着是作**口径记录**：hw4 里你会自己算一遍，看到振荡轨迹上它确实 > 3，
正常轨迹上在 1.0 附近。一个没被用到的常量，只要它记录的口径还能被验证，就不是废代码；
但若口径与实现对不上，就该删——这是我们没删它的唯一理由。

### 4.3 为什么不允许 UNKNOWN

`LABELS` 是**闭集**，`classify()` 最后一行是 `return "error"`，不是 `"unknown"`：

- 未知类会让统计**失去分母**：报表里 23% 的 `unknown` 不知道该改什么，它可能是撞墙，
  也可能是没测到的新故障。
- `error` 是可行动的类：它意味着环境自己抛了异常，去看 traceback，而不是猜。
- 验收第 12 项检查的正是闭集：7 条合成轨迹全命中已登记标签，未登记 0 个。哪天有人加了
  `classify` 分支却忘了登记，这一项立刻红。

这是《写作规范》第 4 条的直接落地：**失败必须分类，不允许 UNKNOWN**。

### 4.4 报表怎么读

`describe()` 出三列（`细类 / 中文 / 数量 / 占比`），`signature(label)` 出每个类的**平均指纹**
（`mean_v / mean_abs_w / frac_still / clear_p5 / progress_ratio / final_distance`）。
指纹的用法是：把新出现的一集的五个特征和九类指纹比一遍，最近的那个就是它的病。

实测那一批（SocialDWA，动态 6 人，3 张图）只有 `reached 3 100.0%`——**没有失败可分类**。
这不是分类学没用，是这一批太顺。想看九类长什么样，得去 `crossing`（20% 撞人）或者拿合成轨迹
（验收第 12 项就是这么做的）。

---

## 5. 策略集合与压力测试

### 5.1 六个策略

| 策略 | 是什么 | 看行人吗 | 证明什么 |
|---|---|---|---|
| `AStarOraclePolicy` | A* 路径 + 恒速 0.30 m/s | 不 | 上界：地图没问题时「能到」 |
| `PurePursuitPolicy` | 纯追踪，`lookahead = 0.60` | 不 | 经典基线：直线快，拐角切内线 |
| `DwaPolicy` | 阶段 5 的 DWA，`obstacles=None` | **不** | 反面教材：根本没把行人算进碰撞检测 |
| `SocialDwaPolicy` | DWA + `obstacles=peds` + `social_weight=0.8` | 会 | 主角：真撞否决 + 舒适扣分 |
| `BrakePolicy` | 永远 `(0, 0)` | — | 下界：不动就不会撞，但也到不了 |
| `RandomPolicy(seed=0)` | 随机动作 | 不 | 噪声基线 |

`DwaPolicy` 与 `SocialDwaPolicy` 只差两行——`DwaController.step` 的 `obstacles=` 与
`social_weight=`。这就是阶段 5 留接口的价值：**同一份控制器，接不接行人是两个策略**。

```python
class SocialDwaPolicy(DwaPolicy):
    def __init__(self, env, *, social_weight=0.8, ped_margin=0.0):
        super().__init__(env)
        self.social_weight = social_weight
        self.ped_margin = ped_margin          # 默认 0！见 §5.3

    def obstacles(self):
        xy = ped_positions(self.env.peds)
        r = np.full(len(xy), PED_RADIUS + self.ped_margin)
        return np.column_stack([xy, r])
```

### 5.2 六个场景

| 场景 | 人数 | 速度 (m/s) | policy | 考什么 |
|---|---|---|---|---|
| `empty` | 0 | — | `static` | 对照组：加人之前的基线 |
| `sparse` | 2 | 0.3–0.6 | `social` | 稀疏：让路容易，不该有差别 |
| `crowded` | 6 | 0.5–1.0 | `social` | 拥挤：**所有人都让**，考察「不让死」 |
| `fast` | 3 | 1.0–1.4 | `social` | 快人：预测误差被放大 3 倍 |
| `crossing` | 3 | 0.4–0.8 | `crossing` | 横穿：**人不让**，考察「真撞」 |
| `queue` | 4 | 0.3–0.5 | `linear` | 对向人流：考察「夹缝里过」 |

六场景各 5 张图（`seeds = 2300..2304`），每个策略跑一遍，得到压测总表（§5.5）。

### 5.3 教学点①：硬否决 vs 软惩罚

**故事**：给 `SocialDwaPolicy` 加一条「安全距离」，写法有两种：

```python
# 写法 A（错）：把「离人近」变成硬约束
valid &= d_obs >= (ROBOT_RADIUS + PED_RADIUS + social_gap)   # 0.77 m 禁入
if n_valid == 0: return (0.0, 0.0)                           # ← 一条候选都不剩

# 写法 B（对）：真撞才否决，近了扣分
valid &= d_obs >= (ROBOT_RADIUS + PED_RADIUS)                # 0.47 m，只有重叠才否决
score -= social_weight * clip((0.77 - d_obs) / 0.77, 0.0, 1.0)
```

写法 A 在 `sparse` 里看不出问题（2 个人，总有别的方向）。到 `crowded`（6 人、1.1 m 走廊）就完了：
6 个 0.77 m 的禁入圈叠起来把走廊封死，**每条候选都穿过某人的圈**，`n_valid == 0`，控制器返回
`(0, 0)`。车不动 → 行人不退 → 死锁。实测 `crowded` 成功率 **100% → 40%**（5 张图里 2 张成功）。

这不是「保守」，是**崩溃**：一个「更安全」的约束让通过率腰斩，因为它把「可行」收得太紧，
紧到成了空集。写法 B 的哲学是：**约束与偏好必须分开**。硬约束只写物理上不允许的事——
重叠 = 撞，0.47 m 是几何事实，不能谈判；偏好写成连续扣分——越近越不舒服，但「不舒服」可以忍。
`ped_margin = 0` 就是写法 B 的落地：行人的硬半径是 0.25，否决边界正好 0.47 m，
`social_weight = 0.8` 才是「舒适」那部分。

§1.3 和这一节是同一件事的两种讲法：**一个人的个人空间，不能变成另一个人的硬下限**。
两个 0.57 m 的硬圈贴在一起，中间没有可行解。

### 5.4 教学点②：测试要有区分度

```text
场景       策略           n    成功率   碰撞率   撞行人   平均用时
crowded    DWA            5   100.0%    0.0%     0.0%     21.3 s
crowded    SocialDWA      5   100.0%    0.0%     0.0%     21.6 s
crossing   DWA            5    80.0%   20.0%    20.0%     20.4 s
crossing   SocialDWA      5   100.0%    0.0%     0.0%     21.4 s
```

看 `crowded` 两行：**都是 100% 成功、0% 撞人**。这一格测不出任何东西。因为 `crowded` 用 `social`
行人——**它们会躲**。车只要不硬顶，人自己让开，于是「车看不看行人」被「人会躲」掩盖了。
拿这一格证明 `SocialDWA` 更好，等于什么都没证明。

`crossing` 才有区分度：行人是 `crossing`，**只走自己的横穿线，绝不躲**。车必须自己解决，
不看行人的 `DWA` 立刻露馅——20% 撞人（5 张图里 1 张）；`SocialDWA` 把行人放进 `obstacles=`，0%。

**一个测试的价值不在于「能跑」，而在于「在错误实现上会红」**。`crowded` 是压力测试（考验不崩），
`crossing` 是区分测试（考验真本事）。两个都要有，但只有后者能用来比较策略。

数字口径要说清：`20%` 是 `1/5`，Wilson 95% 区间 `3.6%–62.4%`；`0%` 是 `0/5`，区间 `0%–43.4%`。
两个区间大量重叠——**这个实验统计上并不显著**。它的价值不在百分点，而在**机制**：`DWA` 的
`obstacles=None` 意味着它在数学上不可能看见行人，撞人是必然会发生的事件，只是这 5 张图里
恰好发生了 1 次。要谈概率，得把种子扩到 50 张（`dynamic50`，`2300–2349`）——那是下一步。

### 5.5 压测总表

```text
场景       策略           n    成功率   碰撞率   撞行人   平均用时
empty      SocialDWA      5   100.0%    0.0%     0.0%     21.3 s
crowded    DWA            5   100.0%    0.0%     0.0%     21.3 s
crowded    SocialDWA      5   100.0%    0.0%     0.0%     21.6 s
crossing   DWA            5    80.0%   20.0%    20.0%     20.4 s
crossing   SocialDWA      5   100.0%    0.0%     0.0%     21.4 s
```

三句话。① `empty` 与 `crowded` 用时一样（21.3 vs 21.6 s）：6 个人没让路变长，
`SocialDWA` 的代价是「绕」不是「等」。② `crossing` 的 `DWA` 比 `SocialDWA` **快 1 s**——
它是撞过去的，少绕了一段。**更快不等于更好**，这是自动驾驶里最贵的一课。
③ `crowded` 两行都是 100%，说明这一格只能证明「不崩」，不能证明「更好」。

---

## 6. 验收：15 项，全过

### 6.1 怎么跑

```powershell
cd D:\TheZe\复试项目\Embodied_Mobile_Robot
$env:PYTHONIOENCODING='utf-8'; [Console]::OutputEncoding=[Text.Encoding]::UTF8
& D:\Miniconda3\envs\emr\python.exe -m stage8_dynamic.verify_stage8
```

跑完在 `stage8_dynamic/outputs/` 留三张图和一个 `stage8_report.txt`。实测总耗时 **46.1 s**。
同一份报告在负载低时是 35.1 s——**两次只差三行时间，其余 12 行逐字相同**（检查 7 的单拍、
检查 14 的 6 格耗时、总计），这正是「结论看数字、不看秒表」的例子。

### 6.2 15 项

| # | 检查项 | 判据（必须含数字阈值） | 实测 |
|---|---|---|---|
| 1 | 行人：同 seed 逐位相同、换 seed 换位置 | 同 seed 位置差 = 0；换 seed 起点移动 > 0.5 m | 同 seed 最大差 `0.0e+00 m`，换 seed 移动 `14.55 m` |
| 2 | 行人：出生点离机器人 ≥1.5 m 且在可通行区 | 距离 ≥ `1.5 m`；净空 ≥ `0.25 m`；5 图 × 6 人 | 最近 `2.58 m`，贴墙 `0` 人 |
| 3 | 行人：走 200 拍不穿墙 | 每拍净空 ≥ `PED_RADIUS = 0.25 m`；3 图 × 4 人 × 200 拍 | 最小净空 `0.283 m`，越线 `0` 次 |
| 4 | 行人：彼此不会挤在一起 | 最近两人 ≥ `2 × PED_RADIUS = 0.50 m`；6 人 × 300 拍 | `0.519 m`（重叠判定 0.45），重叠 `0` 次 |
| 5 | 行人：social 会侧向让开机器人 | social 最近 ≥ `0.22 + 0.25 + 0.05 = 0.52 m` | social `0.57 m`，static 对照组停在 `11.98 m` |
| 6 | 行人：位移与设定速度一致 | 实际/理论 ∈ `[0.75, 1.25]`；4 人 × 100 拍 | `0.94, 0.98, 0.95, 0.99` |
| 7 | 行人：linear 往返换端点，且 ≤ 1 ms/拍 | 400 拍至少换 `2` 次端点；单拍 ≤ `1.0 ms` | 换 `2` 次；单拍 `0.464 ms` |
| 8 | 环境：dynamic 撒出行人，观测行人数正确 | `n_peds == 4`；`obs[119] == min(4/5, 1) = 0.80` | `n_peds=4`，`obs[119]=0.80` |
| 9 | 环境：最近行人的 sin/cos 方位与解析一致 | 观测 vs 解析误差 < `1e-6` | `4.36 m`、`+60.9°`，误差 `1.6e-08` |
| 10 | 环境：撞行人 → collision + hit_pedestrian | 正前 `1.2 m` 静止行人、直行 40 拍，必须两真 | 结局 `collision`，`hit_pedestrian=True` |
| 11 | 环境：同 seed 同动作 → 行人逐位相同 | 两次各 25 拍，位置最大差 < `1e-12` | 最大差 `0.0e+00 m` |
| 12 | 分类学：5 类失败各归其位、标签表无缺口 | 7 条合成轨迹全命中；未登记标签 = `0` | 错分 `0` 条，未登记标签 `无` |
| 13 | 压测：crossing 里 SocialDWA 撞人更少 | `soc.ped_hit < dwa.ped_hit` 且 `dwa.ped_hit > 0` | DWA `20%`/成功 `80%`；SocialDWA `0%`/`100%`（5 图） |
| 14 | 压测：密度 × 速度扫描，空载两列必须 100% | 形状 `(3, 2)`；`n_peds=0` 两列都 `1.0` | 形状 `(3, 2)`，`100% / 100%`，6 格 `12.0 s` |
| 15 | 压测：crowded 里 SocialDWA 不塌方 | `soc.success ≥ dwa.success − 0.20` | DWA `100%`；SocialDWA `100%`（5 图，6 人） |

15 项里有 4 项是**跨模块**对照（3、9、12、13）：拿 `grid.clearance()`、拿解析方位公式、拿
`LABELS` 的闭集、拿另一个策略来对照，不是自己跟自己比。这是《写作规范》「至少一项跨实现验证」的落地。

### 6.3 三个数字要读懂

**① `0.57 m` —— 行人的个人空间，也是余量归零的那一格。**

`0.22 + 0.25 + 0.10 = 0.57`。这个数在图里出现两次：crowded 那一集的标题（「最近人距 0.57 m」）
和热力图最紧的一格（6 人 / 1.0–1.4 m/s）。它不是「安全距离」，是**刚好不重叠 + 一个手掌**。

热力图里 6 人那两格是 `2.16 m` 和 `0.57 m`——同样 100% 成功，一个是「绕得开」，一个是
「贴着极限过」。**成功率 100%，余量 0**：说明这个场景还没把车逼到极限，不是「车很稳」。
想看失败，得把走廊收到 0.9 m，或者加人（`PED_MAX = 6` 会截断，得先改常量）。

**② `20%` → `0%` —— 5 张图里 1 张与 0 张，区别在机制不在百分比。**

`DWA` 撞人的那一次不是运气不好，而是 `obstacles=None`：它的评分里根本没有行人这一项，
撞人是**结构性**的，撞不撞得上只取决于行人何时走到哪。`SocialDWA` 把行人塞进 `obstacles=`
之后，0.47 m 的硬否决在数学上排除了所有「轨迹穿过人」的候选。

正确读法是「`0%` 是上界，`20%` 是漏网率」，不是「差 20 个点」。1/5 的 Wilson 区间
`3.6%–62.4%`，0/5 是 `0%–43.4%`，重叠得厉害——拿它做显著性检验会得出「没差别」。
要谈概率，扩到 50 张图。

**③ `0.283 m` 与 `0.464 ms` —— 行人模型既便宜又不穿墙，这才撑得起压测。**

最小净空 `0.283 m`，比 `PED_RADIUS = 0.25` 只多 3.3 cm：`_blocked()` 的 `radius + 0.02`
加上 5 cm 栅格量化的余量。**余量很薄**，所以 `_best_direction` 的 16 方向探针必须用
「一步长度」而不是 0.60 m（§7.4）。薄余量换来的是「人敢贴墙走」，不会在走廊中间莫名停住。

单拍 `0.464 ms`（4 人）对 1.0 ms 的预算：**行人只占 DWA 的 1/3 左右**。这解释了为什么 15 项
加 5 条压测能在 46.1 s 里跑完——若行人是 2 ms/拍，压测要 3 分钟，你就不会愿意每改一行都跑。

### 6.4 图里必须看出来的三个东西

1. **`stage8_crowded_run.png`**：橙线是车的轨迹，红线是 6 个行人的轨迹。车从左上斜穿到中下
   的绿色目标，在 (10, 10) 门洞附近**贴着 P4/P5 绕了一个弯**；P1 从右上横穿到右中，
   全程没碰过橙线——那就是 `0.57 m` 的最近距离。行人的红线**不是直线**：P2、P3 接近橙线时
   明显侧弯（切线让路），离开后又拐回原方向（让路但不停下）。
2. **`stage8_taxonomy.png`**：左栏 `DWA` 有一条红色的 20%，右栏 `SocialDWA` 是纯绿。
   两个子图标题分别写着「成功 80% / 撞人 20%」与「成功 100% / 撞人 0%」——**同一批 5 个种子**，
   差异只来自控制器看不看行人。
3. **`stage8_sweep.png`**：3 行（0/2/6 人）× 2 列（0.3–0.6 与 1.0–1.4 m/s）。六格成功率**全是
   100%**，颜色却从深绿（7.08 m）一路变到深红（0.57 m）——颜色是「离人最近多远」。
   `n_peds=0` 的两格是灰的，写「无行人」。

第三张信息量最大：它把「成功率」撑开成「成功率 × 余量」。只看成功率，六格全绿；看颜色，
才知道哪一格已经是极限。

### 6.5 诚实边界

- **5 张图不是统计结论**。所有 `%` 都是 `k/5`，Wilson 区间宽到 ±40 个点。它们的用途是抓 bug，
  不是估概率。
- **`crowded` 100% 不等于「不会撞人」**，只等于「这 5 张图里没撞」。模型里的让路比真人**更规范**：
  真人会犹豫、会突然折返、会看手机。
- **不是人群仿真**。没有 social force 的连续排斥，没有群体对流，没有排队。`_repulsion` 是
  二次衰减软场，`_separate` 是事后修补，两者都是工程近似。人数再多（> 8），近似会开始抖。
- **墙钟数不可跨机器比较**。`21.3 s` 是这台机器上 5 集的总时长，判据里从不用它做阈值。
- **`OSCILLATION_RATIO` 是死常量**（§4.2）：口径还能用，分类器不读它，别在报告里写
  「按 OSCILLATION_RATIO 判定」。

---

## 7. 本阶段的四个真 bug

四个都真撞过，按发现顺序。每个都是「现象 → 根因 → 改法」。

### 7.1 `astar_cells` 成功时 `reason == ""`，不是 `"ok"`

**现象**：所有 social 行人都站着不动。没有异常，`_plan_for` 一直返回 `None`，于是每拍都走
「无路径」分支（原地转向 + 迈一小步），看起来像在打转。

**根因**：

```python
res = plan(grid, start, goal, radius=PED_RADIUS, margin=0.02)
if not res.success or res.reason != "ok":        # ← 错在这里
    return None
```

`AStarResult.reason` 的默认值是 `""`，成功路径上 `astar_cells` 从不写 `"ok"`，只有失败才写
`"no_path"` 之类。所以 `reason != "ok"` 在**成功**时也成立，`_plan_for` 永远返回 `None`。
恶劣之处：`plan()` 的 `success` 是对的，你只要信它就没事；多写一句「顺便检查 reason」，
反而把正确的实现判死。

**改法**：只信 `success` 与路径形状。

```python
if not res.success or res.path is None or len(res.path) < 2:
    return None
```

`len < 2` 是必要的补充：起点与终点重合时 A* 返回单点路径，`_path_target` 会在后面除零。

**教训**：状态字段有默认值时，别拿它做正面判断。默认值是给「没设过」用的，不是给「成功」用的。

### 7.2 linear 换端点写反

**现象**：`queue` 里的 4 个 `linear` 行人走完一个来回后，全在端点原地踏步，过一会儿挤成一堆。

**根因**：

```python
if dist(ped.pos, tgt) <= PED_GOAL_TOL:              # 到端点了
    other = waypoints[1] if np.allclose(tgt, waypoints[0]) else waypoints[0]
    #        ↑ 到了 a 选 b，到了 b 还是选 b ← 写反
```

目标已是 `b` 时 `allclose(tgt, a)` 为假，于是又选了 `b`——自己朝自己走，`dist <= TOL` 恒成立，
每拍都在「换端点」，换完还在原地。

**改法**：`other = waypoints[0] if np.allclose(tgt, waypoints[1]) else waypoints[1]`。

**为什么难查**：不报错、不撞墙、不影响成功率（人不动，车绕过去就行），只在轨迹图上表现为
四条线贴着端点不动。验收里「400 拍换了 2 次端点」就是为它写的：`2` 是一个来回的理论值，
`0` 说明没换，`400` 说明在抽搐。

### 7.3 朝向不 wrap，日志出现 -1330.2°

**现象**：跑 200 拍后某个行人的 `heading` 是 `-1330.2°`（约 −23.2 rad）。模 2π 之后是 −0.8 rad，
数值本身没错，但「最短转向」的判定开始出问题，行人绕大圈。

**根因**：`step_pedestrian` 只把增量 `err` 裁到 ±π，没有对外层做 wrap：
`new_heading = ped.heading + err` 可以一直累加。

**改法**：每拍结束统一 wrap 一次，并注明原因。

```python
new_heading = (new_heading + math.pi) % (2.0 * math.pi) - math.pi
# 不 wrap 会累加成 -1330° 这种数：模 2π 之后是对的，但每一次「最短转向」
# 都在跟一个巨大的数做减法，浮点误差会把它判成反方向。
```

**教训**：角度是周期量，任何写入状态的地方都要归一到 `(-π, π]`。阶段 3 的运动学已经踩过一次
（`wrap_angle`），行人是第二次。凡是有 `heading` 的 dataclass，写入口就该 wrap。

### 7.4 前视 0.60 m 落在墙里，一步只有 0.05 m → 死锁

**现象**：`crowded` 某张图里一个行人在 `(5.84, 6.81)` 卡住，200 拍位移 0。

**根因**：那一格净空 `0.292 m`，贴着墙（`PED_RADIUS = 0.25`，余量 4 cm）。`_blocked()` 用
`PED_LOOKAHEAD = 0.60 m` 探候选点，四个方向各走一步（0.05 m）后净空全部掉到 `0.269 m`——
**探针比一步长 12 倍，它永远够到墙里**，于是每拍都判「无路可走」，走兜底分支：原地转向、
迈一步、再判无路……循环。

**改法**两级，缺一不可：① **三级前视** `(0.60, 0.35, 0.20)`——先问「一大步能不能走」，不行
问「半步」，再不行问「一小步」；0.60 m 在窄处会误判，但在宽处**必要**（只探 0.05 m 会让行人
贴着墙一路刮过去，因为每一步都「看起来」能走）。② **16 方向探针 + 一步长度兜底**——
`_best_direction` 在 16 个方向里按 `min(clear, 1.0) + 0.6 * cos(Δ)` 打分，探针用**本拍的实际步长**，
于是「只能走 5 cm」的局面里也能选出方向，而不是原地转。改完实测最小净空 `0.283 m`，越线 0 次。

**教训**：**探针长度必须与被探测的动作尺度挂钩**。规划用的 0.60 m 与迈步用的 0.05 m 是两个尺度，
用一个常数同时服务两者，必然在其中一端出错。

---

## 8. 常见坑速查表

| 症状 | 原因 | 改法 |
|---|---|---|
| 行人笔直穿过车体，日志里没有事故 | `step_pedestrian` 没收到 `robot_xy`，或环境没调 `hits_pedestrian` | 前者设为必填关键字；后者独立判一次 |
| 两个行人叠成一个圆点 | 只做了「躲」，没做「分离」；对称让路互相抵消 | `_separate(..., target=0.52)`，4 轮各退一半 |
| 行人被推到墙里，图上穿墙 | 分离时没检查净空 | 候选点必须 `in_bounds_xy` 且 `clearance >= radius` |
| crowded 里车停死不往前走 | 把「离人近」写成硬约束，`n_valid == 0` | 真撞（0.47 m）才否决，近了扣分；`ped_margin = 0` |
| 行人走到墙边就原地抖 | 前视点落在墙里，每拍都判无路 | 三级前视 `(0.60, 0.35, 0.20)` + 16 方向探针 |
| `heading` 越来越大，日志出现 −1330° | 写了没有 wrap 的角度 | 每拍 `(h + π) % 2π − π` |
| 所有 social 行人都站着不动 | 拿 `reason == "ok"` 判 A* 成功，而成功时是 `""` | 只信 `res.success` 与 `len(path) >= 2` |
| 两个策略在 crowded 里都 0% 撞人，比不出高低 | 测试没有区分度：social 行人会躲 | 换 `crossing`（行人不让路）再比 |
| 轨迹图上一堆重叠的点，看不出路径 | `with_pos` 就地改，`ped_tracks` 存的是同一对象 | `with_pos` 返回 `dataclasses.replace` 的副本 |
| 换个人数，行人位置没变 | 随机源只用了地图种子 | `default_rng([seed, n_ped, 0x5EED])` |
| 观测里行人数一直是 0 | 用了配置里的 `n_ped`，没管 `PED_MAX` 截断 | 用 `len(self.peds)` |
| 报表里出现 `unknown` | 分类器有兜底分支没登记进 `LABELS` | 闭集：兜底用 `error`，验收查「未登记 = 0」 |

---

## 9. 作业

六道题，在 `stage8_dynamic/homework/`：

| # | 文件 | 难度 | 一句话 |
|---|---|---|---|
| 1 | `hw1_pedestrian_tick.py` | ★☆☆ | 写「走一步」：撞墙原地、朝向 wrap，8 方向 100 拍不穿墙 |
| 2 | `hw2_separation.py` | ★★☆ | 写「硬分离」：各退一步、绕墙才接受，5 轮把 0.101 m 拉到 0.520 m |
| 3 | `hw3_social_yield.py` | ★★☆ | 写「让路方向」：叉积定侧、距离定 blend，迎面偏 73°、背对不动 |
| 4 | `hw4_failure_features.py` | ★★☆ | 写「失败分类」：五特征 + 阈值判九类，与 `classify()` 逐条对账 |
| 5 | `hw5_crossing_rate.py` | ★★☆ | 跑 `DWA` vs `SocialDWA` 在 crossing 上的撞人率，出对比表与结论 |
| 6 | `hw6_sweep_grid.py` | ★★☆ | 写「密度 × 速度」扫描，出成功率矩阵与最近人距矩阵 |

先自己写 20 分钟，再看 `HW8_提示.md`；`答案.md` 是对账用的，不是抄的。六题合计 4–6 小时，
hw4 与 hw6 各要 1.5 小时以上。

---

## 10. 下一步：阶段 9 —— 语义分割与视觉

这一阶段的观测里，行人只是「一个数 + 两个三角函数」：几个人、最近那个在哪。车**不知道**
那个人要去哪、是不是在看手机、会不会突然折返。

阶段 9 把相机接进来：从 RGB 图里分割「人 / 地面 / 墙 / 目标」，再压成几维特征塞进观测。
届时的失败分类学会多一类——「看见了但没看懂」：分割把人判成墙，车绕着「一堵会走的墙」开，
结果撞上去。它的判据不是速度或净空，而是**掩码与真值的 IoU**，属于感知层的指标。

一句话：这一阶段让世界「有人」，下一阶段让人「有意图」。

---

## 附录 A 术语表

| 术语 | 意思 |
|---|---|
| `policy`（行人） | 行人「怎么定目标」的策略名：`static/linear/social/crossing` |
| 弧长前视 | 把位置投影到折线得弧长 `s`，取 `s + lookahead` 处的点作目标 |
| 切线偏置 | 让路时沿「与连线垂直」的方向偏：`tang = [-u_y·side, u_x·side]` |
| 个人空间 | 行人不愿被侵入的半径，`0.22 + 0.25 + 0.10 = 0.57 m` |
| 硬否决 | 候选轨迹碰到约束就被删掉（`valid &= ...`），可能一条不剩 |
| 软惩罚 | 候选轨迹碰到偏好就被扣分（`score -= ...`），永远留可行解 |
| 硬分离 | 事后把重叠的一对行人各推开半步，只在净空够时接受 |
| 失败细类 | `LABELS` 十项之一，`classify()` 的输出，闭集 |
| 指纹 | 一个细类下所有轨迹的六个特征均值，用于给新轨迹找最近的类 |
| 区分度 | 测试在「错误实现」上会红的能力；`crossing` 有，`crowded` 没有 |
| 禁入圈 | 硬否决形成的不可通行圆，半径 = 车半径 + 行人半径 + margin |
| 个人空间环 | 行人被侵入时退到的圆周，半径 `0.57 m` |
| Wilson 区间 | 小样本比例的二项置信区间，`1/5` → `3.6%–62.4%` |
| 死锁 | 车等行人让、行人等车走，两边都不动 |
| 净空 `clearance` | 到最近障碍的距离（米），由 EDT 查表得到 |

## 附录 B 本阶段新增文件

```text
stage8_dynamic/
├── __init__.py            97 行   导出全部符号 + 两条教学点
├── pedestrian.py         491 行   四种 policy、A* 绕墙、弧长前视、社交切线、个人空间、硬分离
├── failure.py            312 行   九个细类、五个阈值、轨迹特征、失败报表
├── policies.py           239 行   六个策略 + SocialDWA 的 obstacles=/social_weight=
├── stress.py             230 行   六场景 + 压测总表 + 密度×速度扫描
├── verify_stage8.py      516 行   15 项检查 + 3 张图
├── outputs/
│   ├── stage8_report.txt          15 行实测 + 压测总表（数字口径的唯一来源）
│   ├── stage8_crowded_run.png     6 人走廊里的一集（最近 0.57 m）
│   ├── stage8_taxonomy.png        crossing 的失败构成对照
│   └── stage8_sweep.png           3×2 密度×速度热力图
└── homework/
    ├── README.md                  六题索引 + 五条规矩
    ├── HW8_提示.md                六题的思路与数字（不给代码）
    ├── 答案.md                    六题参考实现与真实终端输出
    ├── hw1_pedestrian_tick.py     ★☆☆ 走一步
    ├── hw2_separation.py          ★★☆ 硬分离
    ├── hw3_social_yield.py        ★★☆ 让路方向
    ├── hw4_failure_features.py    ★★☆ 失败分类
    ├── hw5_crossing_rate.py       ★★☆ 撞人率对比
    └── hw6_sweep_grid.py          ★★☆ 密度×速度扫描
```

新增常量（`PED_RADIUS / PED_MAX / PED_TURN_GAIN / PED_JITTER` 阶段 0 已有，不列）：

| 常量 | 值 | 在哪 | 含义 |
|---|---|---|---|
| `PED_AVOID_RANGE` | `1.50 m` | `pedestrian.py` | 开始让路 / 开始排斥的距离 |
| `PED_REPULSE_GAIN` | `0.85` | `pedestrian.py` | 排斥场强度 |
| `PED_PERSONAL_SPACE` | `0.10 m` | `pedestrian.py` | 个人空间的「心理余量」 |
| `PED_WALL_LOOKAHEAD` | `0.60 m` | `pedestrian.py` | 探墙前视（第一级） |
| `PED_LOOKAHEAD` | `0.60 m` | `pedestrian.py` | 沿路径取目标的前视长度 |
| `PED_GOAL_TOL` | `0.35 m` | `pedestrian.py` | 到点判据（比 `GOAL_RADIUS` 松） |
| `PED_RETARGET_MIN` | `3.00 m` | `pedestrian.py` | 重抽目标时离车的最小距离 |
| `PED_SEPARATION` | `0.50 m` | `pedestrian.py` | `2 × PED_RADIUS`，不重叠临界 |
| `V_STILL` | `0.05 m/s` | `failure.py` | 「几乎不动」 |
| `W_SPIN` | `0.30 rad/s` | `failure.py` | 「明显在转」 |
| `CLEAR_TIGHT` | `0.30 m` | `failure.py` | 「贴着走」 |
| `OSCILLATION_RATIO` | `3.0` | `failure.py` | 摆头比（口径记录，分类器未用） |
| `PROGRESS_RATIO` | `0.50` | `failure.py` | 「走了一半都没到」 |
| `OBS_IDX_PED_COUNT` | `119` | `config.py` | 行人数在观测里的下标 |
| `OBS_IDX_PED_BEARING` | `120` | `config.py` | 最近行人方位 `sin` 的下标（`121` 是 `cos`） |
| `OBS_PED_COUNT_SCALE` | `5.0` | `config.py` | 行人数归一化除数 |

三条复现命令（`46.1 s` 是验收报告里的实测，其余两条是墙钟估计）：

```powershell
# 1. 15 项验收 + 3 张图（约 35 s）
& D:\Miniconda3\envs\emr\python.exe -m stage8_dynamic.verify_stage8

# 2. 压测总表里的四行（约 65 s）
& D:\Miniconda3\envs\emr\python.exe -c "from stage8_dynamic.stress import run_scenario, table; from stage8_dynamic.policies import DwaPolicy, SocialDwaPolicy; rs=[run_scenario(s,p) for s,p in [('crowded',DwaPolicy),('crowded',SocialDwaPolicy),('crossing',DwaPolicy),('crossing',SocialDwaPolicy)]]; print(table(rs))"

# 3. 密度×速度扫描（3×2，约 9 s）
& D:\Miniconda3\envs\emr\python.exe -c "from stage8_dynamic.stress import density_sweep; from stage8_dynamic.policies import SocialDwaPolicy; print(density_sweep(SocialDwaPolicy, seeds=[2303,2304], n_peds=[0,2,6], speeds=[(0.3,0.6),(1.0,1.4)]).describe())"
```
