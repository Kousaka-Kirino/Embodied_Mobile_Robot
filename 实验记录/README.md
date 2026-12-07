# 实验记录（原始数据的存档）

这里放的是**跑出来的原始文件**，不是总结。仓库根目录的 `REPORT.md` 里每个 PPO 数字都能在这里找到出处；
`runs/` 与 `models/` 整个目录不入库（体积与可重跑性），所以把关键几份复制到这里，让读代码的人不必先训 51 分钟。

| 文件 | 是什么 | 谁在读它 |
| --- | --- | --- |
| `train_v9.log` | 满额 200 万步训练的完整 stdout（每 20k 一行：回报、成功率、熵、fps） | `REPORT.md` §4.8、§6 |
| `ppo_easy_v9.csv` | 同一轮的 CSV（`HealthLog` 写的，16 列） | `REPORT.md` §4.8 的曲线表 |
| `v9_sweep.json` | 20 个 checkpoint + final 在 **val** 30 张图上的成绩 | `REPORT.md` §4.8 的「val 扫描」小表 |
| `v8_sweep.json` | 上一版（v8）同样的扫描，用来对照 | `REPORT.md` §4.8 的对照行 |
| `stage7_v9_eval.json` | 在 **test** easy 20 张上的留出评测（v8_best / v9_1400k / v9_final 三行） | `REPORT.md` §4.8 的「三段误差」 |
| `bench_main.json` | 主表 560 回合的逐回合记录（7 策略 × 4 档 × 20 张） | `REPORT.md` §3 全部数字 |
| `bench_ppo_v9.log` | 换 v9 权重后重测 `ppo`/`ppo_shield` 两行的日志（160 回合 / 175 s） | `REPORT.md` §3 的表注 |
| `verify_all.log` | 13 个阶段验收的全量输出 | `RUNBOOK.md` §2 |
| `bc_report.json` | 行为克隆训练报告（val MSE、参数量、耗时） | `REPORT.md` §5.3、`stage7_ppo/README.md` |
| `grounding.json` | CLIP 区域接地：dev（3000–3011）/ holdout（3020–3031）× 原型 1/2/3/5 张的识别率、零样本对照、九条指令解析 | `stage12_language/README.md` §4.8、`REPORT.md` §4.9 |

## 怎么复核

```powershell
# 1) 只看主表（按策略统计成功回合）
python -c "import json,collections;c=json.load(open('实验记录/bench_main.json',encoding='utf-8'))['cases'];s=collections.Counter();n=collections.Counter();[ (s.update([x['policy']]) if x['outcome']=='reached' else None) or n.update([x['policy']]) for x in c];print({k:f'{s[k]}/{n[k]}' for k in sorted(n)})"

# 2) 重跑同一份权重的 easy 20 张（应与 stage7_v9_eval.json 的 v9_1400k 一致）
python tools/eval_ppo_holdout.py --model models/ppo_best.zip --name v9_best --suite easy50 --n 20
```

## 两条口径（别混）

1. **val 与 test 分开**：`v9_sweep.json` 只用来挑 checkpoint（val 种子 1000–1029），`stage7_v9_eval.json`
   与 `bench_main.json` 才是对外数字（test 种子 2000+）。80% 和 43.8% 不是同一件事。
2. **墙钟会漂**：`train_v9.log` 里的 fps 与 `REPORT.md` §6 的 51 分钟来自同一次运行；换负载会差 5–15%，
   所以报告里耗时段落写区间。

生成这些文件的命令都在 `REPORT.md` §8 与 `RUNBOOK.md` §4。

## 一点点加工

日志与 JSON 里原本会带出运行机器的绝对路径（存档时训练脚本还不知道项目会被挂到哪个目录）。
入库前把 `train_v9.log` 最后两行的 `models\...` / `runs\...` 改成了相对路径，其余一个字节没动；
`verify_all.log`、`bench_*.log`、各阶段 `outputs/*.txt` 里本来就只有相对路径或纯数字。
## CLIP 接地怎么复核

```powershell
python tools/eval_grounding.py
```

一条命令重算（默认写到 `runs/grounding.json`，与 `实验记录/grounding.json` 逐项对照）：dev 与 holdout 各 12 张图（48 块区域）、原型 1/2/3/5 张的对照、
零样本对照、九条指令的解析结果。首次运行要加载 CLIP 权重（约 13 s，之后走磁盘缓存）。
**注意不要用 test 种子（2000+）调原型数量**——那是主表用的地图。
