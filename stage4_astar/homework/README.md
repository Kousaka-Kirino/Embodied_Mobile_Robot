# 阶段 4 作业：六道题，把 A* 拆成零件看

> 前置：`stage4_astar/README.md` §1–§4｜产物：6 份可运行代码 + 6 组对照数字｜时间预算：4–6 小时（每题 40–60 分钟）

教程里 `astar.py` 一共 402 行，读一遍只要 20 分钟，但「读懂」和「能写」之间隔着一道坎。这六道题把 A* 拆成零件：启发式、膨胀、搜索、拉直、加权、顺序，一个零件一道题。每题都给骨架和判据，你只需要填 `NotImplementedError` 那几行。

## 题目索引

| # | 文件 | 难度 | 主题 | 对应教程 |
|---|---|---|---|---|
| 1 | `hw1_octile_heuristic.py` | ★★☆ | 三种启发式的不等式与展开数对比 | §2.2 |
| 2 | `hw2_inflation_by_bruteforce.py` | ★★☆ | 暴力圆盘膨胀 vs 距离变换 | §2.1 |
| 3 | `hw3_astar_by_hand.py` | ★★★ | 30×30 上手写 A*，与 `astar_cells` 对拍 | §2.3、§3 |
| 4 | `hw4_string_pulling.py` | ★★☆ | 自己实现 LOS + 贪心拉直 | §2.5 |
| 5 | `hw5_weighted_astar.py` | ★★☆ | w ∈ {1.0, 1.5, 3.0} 的交换比 | §2.2、§5.1 |
| 6 | `hw6_tie_breaking.py` | ★★☆ | 邻居顺序 → 路径，最优性不变 | §2.3、§4 |

## 五条规矩

1. **先自己写 20 分钟，再看提示。** 直接抄答案，下次面试手写 A* 还是会卡在 `closed` 上。
2. **只填 TODO，不改签名。** 六个骨架的函数名、参数、返回值都是判据的一部分；改了 `答案.md` 里的签名就对不上了。
3. **数字必须自己跑。** 答案里的 712 ms、1348 格、86.3% 都是真跑出来的，你的机器会有些差异，以你跑出来的为准。
4. **`[PASS]` 才算做完。** 骨架在未实现时退出码是 1、打印「还没做完」；实现后要退出码 0 且打印 `[PASS]`。
5. **作业只读，不改阶段代码。** `astar.py`、`verify_stage4.py` 是验收基准，作业代码只 import 不修改；跑完作业后再跑一遍验收确认 16/16。

## 怎么跑

```powershell
$env:PYTHONIOENCODING='utf-8'; [Console]::OutputEncoding=[Text.Encoding]::UTF8
D:\Miniconda3\envs\emr\python.exe stage4_astar/homework/hw1_octile_heuristic.py
echo EXIT=$LASTEXITCODE
```

第一次跑会看到 `还没做完：请先实现 xxx()` 和 `EXIT=1`，这是正常的。实现后重跑，看到 `[PASS]` 和 `EXIT=0` 才算过。

## 建议顺序

`hw1` → `hw3` → `hw4` → `hw2` → `hw5` → `hw6`。hw1 建立「h 决定展开数」的直觉，hw3 把它写成代码，hw4 解决「点太多」，hw2 回头补「膨胀为什么能快两个数量级」，hw5/hw6 是两个可以半小时收尾的小实验。

卡住了看 `HW4_提示.md`（只给思路，不给代码）；写完对照 `答案.md`（完整实现 + 终端原文 + 每题的三个关键数字）。

六道题全做完，你手里会有 6 份可复现的终端记录。把它们和 `stage4_astar/outputs/stage4_report.txt` 放在一起，就是「我不仅会调库，还自己写过一遍」的证据——面试时比简历上写「熟悉 A*」有说服力得多。
