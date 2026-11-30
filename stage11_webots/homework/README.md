# 阶段 11 作业：五处接口，六道题

这一阶段的作业**不需要 Webots**。六道题全部是纯 Python + numpy，跑在
本机 `D:\Miniconda3\envs\emr\python.exe` 上，每题几秒。它们不考「会不会
用仿真器」，考的是「接口的边界条件有没有想清楚」：半束宽、端点合并、
单位换算、正则上下文、时间线相位。

## 怎么跑

```text
cd D:\TheZe\复试项目\Embodied_Mobile_Robot
$env:PYTHONIOENCODING='utf-8'
D:\Miniconda3\envs\emr\python.exe stage11_webots\homework\hw1_beam_order.py
```

没实现时脚本打印「还没做完：请先实现 xxx()」并 `exit 1`；实现后打印
各项实测数字，最后一行是 `[PASS] 判据：...`，退出码 0。**不要改 `main()`**，
它已经写好了调用顺序、判据和 SELF CHECK；你只需要填函数体。

期望的输出形状（以 hw3 为例，你的数字最后一位可以不同）：

```text
 1) 直行 v=0.60 m/s：左 0.600 / 右 0.600 m/s = 12.000 rad/s = 114.6 RPM
 3) 200 组随机 (v, ω) 往返：最大误差 3.3e-16

 [PASS] 判据：直行 12.000 rad/s、原地转 ±4.080 rad/s、114.6 RPM、...
```

跑完一遍全套（约 10 s）：

```text
Get-ChildItem stage11_webots\homework\hw*.py | ForEach-Object {
  & D:\Miniconda3\envs\emr\python.exe $_.FullName
  "EXIT=$LASTEXITCODE  $($_.Name)"
}
```

## 题目索引

| 题号 | 文件 | 一行描述 | 难度 | 预计 | 教程章节 | 怎么算通过 |
|---|---|---|---|---|---|---|
| hw1 | `hw1_beam_order.py` | 把 Webots 的 n 点束序映射到我们的 2π/n 束序 | ★★☆ | 40 min | §4.2 | 360°/270° 都与库逐束一致；270° 时 271 可见 / 89 盲区；最大误差 ≤ 半束宽 |
| hw2 | `hw2_rect_merge.py` | 逐行压段再按端点合并矩形 | ★★☆ | 45 min | §3 | 墙 13 + 家具 6；面积 8944 + 1270；逐格覆盖恰好 1 次、漏 0；人造图形 2 矩形 |
| hw3 | `hw3_wheel_units.py` | m/s ↔ rad/s ↔ RPM ↔ 两轮差速 | ★★☆ | 30 min | §4.4 | 直行 12.000 rad/s、原地转 ±4.080 rad/s、114.6 RPM；200 组往返 < 1e-12 |
| hw4 | `hw4_proto_parse.py` | 用定向正则从 PROTO 抠 8 个字段 | ★★☆ | 40 min | §2 | 8 字段相对差 ≤ 1e-12、2 轮 2 电机；改坏轮半径后相对差 20% |
| hw5 | `hw5_substeps.py` | 20 ms 仿真步 × 5 = 100 ms 决策 | ★★★ | 50 min | §4.3 | substeps=5 时 11 次策略 / 11 条新命令 / 39 帧 hold；决策帧以 0,4,9 开头 |
| hw6 | `hw6_contract_check.py` | 五处接口做成一张 PASS/FAIL 契约表 | ★★★ | 60 min | §4 | 5 行全 PASS；每行证据来自 `bridge.py` 的真实函数，不是自己重写 |

难度说明：★★☆ 是「想清楚边界就能写」，★★★ 是「要先读懂现有实现的时间线
或接口约定」。六题合计约 4.5 小时；如果只做四题，建议 hw1、hw2、hw3、hw6。

## 交作业前自检

- [ ] 六个文件都不改 `main()` 的结构，仍然只有一个 `except NotImplementedError`。
- [ ] 未实现时退出码 1，实现后退出码 0；`[PASS]` / `[FAIL]` 只由判据打印。
- [ ] hw1：360° 最大误差 0.501°，270° 时 271 束可见、89 束盲区，盲区是 `inf`。
- [ ] hw2：总面积 10214，矩形 19 个，`covered.max() == 1` 且漏格 0。
- [ ] hw3：直行 12.000 rad/s、原地转 ∓0.204 m/s（= ±4.080 rad/s）、114.6 RPM。
- [ ] hw4：8 个字段全 0.00e+00；把 0.05 改成 0.06 后能看到 20%。
- [ ] hw5：substeps 1/5/10 的计数分别是 50/50/0、11/11/39、6/6/44。
- [ ] hw6：5 行全 PASS；故意把 `bridge.WEBOTS_FOV` 改成 π 后至少 1 行 FAIL。
- [ ] SELF CHECK 三问用自己的话回答，不是「是 / 对 / 同上」。
- [ ] 没有改 `stage11_webots/` 下的源码、`stage0_env/config.py`、`verify_stage11.py`。
- [ ] 最后跑 `python -m stage11_webots.verify_stage11 --dry-run`，18/18 PASS。

## 卡住时的顺序

1. 先读题面 docstring 的「原理」四行，把公式手抄一遍；
2. 再看 `HW11_提示.md` 的「先想清楚这三个问题」，能答上来再动手；
3. 还写不出，按「卡住了看这里」的编号一步步做，每步都跑一次；
4. 最后才看 `答案.md`——看完把答案关掉，从空函数重写一遍。

## 提交什么

只交六个 `hwN_*.py`，不要交 `__pycache__`、`outputs/` 或临时脚本。答案在
`答案.md`，但请先自己写 20 分钟再看——这六题的坑都在「差一格 / 差半束 /
差一个符号」，看答案会觉得自己会了，合上还是写错。
