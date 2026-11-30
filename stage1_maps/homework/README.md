# 阶段 1 作业 · 六道题，把「看懂」变成「写出来」

> **前置**：读完 [`../README.md`](../README.md)（尤其 §2 坐标系、§3 距离场、§5 连通性、§8 约束、§9 种子）。
> **产物**：6 个可直接运行的骨架文件 + 一份参考答案 + 一份提示。骨架**故意跑不通**（退出码 1），跑通就是做完。
> **预计时间**：★★☆ 的题各 30–50 分钟，★☆☆ 的 15 分钟。全做完 3–4 小时。

## 索引

| # | 文件 | 难度 | 主题 | 一句话目标 | 预计 | 对应验收项 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | [`hw1_grid_coords.py`](hw1_grid_coords.py) | ★☆☆ | 坐标系与格心 | 手写世界↔栅格换算，证明往返误差 ≤ 半格 25 mm | 15 min | 第 1 项（24.996 mm） |
| 2 | [`hw2_edt_by_floodfill.py`](hw2_edt_by_floodfill.py) | ★★☆ | 距离场 | 用 4 邻域 BFS 与 8 邻域倒角各写一遍距离场，量出与 `scipy` 的差距 | 40 min | 第 2 项（9.54e-08 m） |
| 3 | [`hw3_component_label.py`](hw3_component_label.py) | ★★☆ | 连通块 | 手写两遍扫描标记，说清 4 连通与 8 连通差在哪 | 35 min | 第 8 项（200 张全连通） |
| 4 | [`hw4_narrowest_corridor.py`](hw4_narrowest_corridor.py) | ★★☆ | 最窄通道 | 沿 Dijkstra 路径求宽度，解释阈值 2r+0.1 | 40 min | 第 9 项（70.9% 那行） |
| 5 | [`hw5_difficulty_stats.py`](hw5_difficulty_stats.py) | ★★☆ | 难度统计 | 四档画像 + 单调性判定，学会「哪两行不该拿来判难度」 | 45 min | 第 9 项（78.5→70.9） |
| 6 | [`hw6_seed_reproducibility.py`](hw6_seed_reproducibility.py) | ★★☆ | 种子与复现 | 跨进程对比 `hash(str)` 与 CRC32，解释 `PYTHONHASHSEED` | 30 min | 第 10 项 |

难度读法：★☆☆ = 照着定义写就行，坑在细节；★★☆ = 要先想清楚「为什么这样写」才对得上数字，没有 ★★★ —— 阶段 1 的难点是概念，不是代码量。

## 五条规矩

1. **先跑骨架，看它怎么失败。** 每个骨架第一次运行都会打印「还没做完：请先实现 xxx()」并以退出码 1 结束。这不是 bug，是给你留的接口。
2. **只改被布置的函数。** 骨架的 `main()`、常量、`SELF CHECK` 都不要动 —— 判据写在 `main()` 里，改了就等于自己给自己出题。
3. **不看答案先跑一次。** 哪怕全错，也要先有自己的数字，再和 `outputs/hw*_result.txt` 对。对不上时，先怀疑自己，再怀疑环境。
4. **每个数字都要能解释。** 作业里凡是出现 `[PASS]` 的地方，都要求你能说出「这个阈值为什么是这个数」。说不出来 = 没做完。
5. **`SELF CHECK` 要写答案，不能只写「是」。** 三道自检题是这道题的「理解验收」，答案写在注释里或直接打印出来都行。

## 建议顺序

```text
hw1（坐标，15 min）
 └─> hw3（连通块，35 min）      # 都要先会「格子的邻居是谁」
      └─> hw2（距离场，40 min）  # 连通块的 BFS 骨架直接改成多源 BFS
           └─> hw4（最窄通道，40 min）   # 用 hw2 的距离场 + 现成的 Dijkstra
                └─> hw5（难度统计，45 min）  # 只是把 hw4 的量批量跑 200 张
                     └─> hw6（种子复现，30 min）  # 独立，随时可做
```

如果时间只够做两道：做 **hw2** 和 **hw6**。前者让你真正理解「距离场是算出来的，不是查出来的」，后者是唯一一道会咬到「换台机器就复现不了」的题。

## 跑法

```powershell
# 每个新终端先设编码，否则中文输出乱码
$env:PYTHONIOENCODING='utf-8'; [Console]::OutputEncoding=[Text.Encoding]::UTF8
$env:PY = 'D:\Miniconda3\envs\emr\python.exe'

& $env:PY stage1_maps\homework\hw1_grid_coords.py
```

退出码：`0` = 判据通过，`1` = 还没做完或判据不通过。想批量看六个骨架的初始状态：

```powershell
Get-ChildItem stage1_maps\homework\hw*.py | ForEach-Object {
    & $env:PY $_.FullName | Out-Null
    "$($_.Name) -> EXIT=$LASTEXITCODE"
}
```

应该得到六行 `EXIT=1`。

## 相关文件

- [`HW1_提示.md`](HW1_提示.md) —— 六道题的思路提示与期望数字（不给代码）
- [`答案.md`](答案.md) —— 参考实现 + 真实终端输出 + 常见错法
- [`outputs/`](outputs/) —— 六份参考实现的实测输出 `hw{1..6}_result.txt`
