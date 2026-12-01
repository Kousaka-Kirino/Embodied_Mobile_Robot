# 环境存档（自动生成，不要手改）

> 由 `python env_check.py` 生成。换机器后重跑一次，所有数字都会更新。
> 生成时间：2026-12-01 21:58

## 1. Python

- 版本：**3.11.11**
- 依赖清单：`requirements.txt`
- 平台：Windows-10-10.0.26100-SP0
- 仓库状态：bfa2766（有未提交改动）

## 2. 依赖

| 包 | 版本 | 哪个阶段开始需要 |
| --- | --- | --- |
| numpy | 2.2.4 | 0（全程） |
| scipy | 1.15.2 | 1（距离场 / 连通块） |
| matplotlib | 3.10.1 | 0（出图） |
| pandas | 2.2.3 | 10（结果表） |
| opencv-python | 5.1.0.95 | 12（演示图） |
| gymnasium | 1.2.1 | 6（Gym 环境） |
| stable-baselines3 | 2.7.1 | 7（PPO） |
| torch | 2.11.0+cu128 | 7（PPO / 9 分割） |
| pyyaml | 6.0.4 | 0（配置导出） |
| tqdm | 4.67.1 | 7（训练进度） |
| pytest | 9.2.0 | 0（可选） |
| imageio | 2.37.0 | 12（GIF） |
| pillow | 11.1.0 | 9（图像） |

## 3. 硬件

- CPU：13th Gen Intel(R) Core(TM) i9-13905H
- 内存：**31.7 GB**
- GPU：NVIDIA GeForce RTX 4060 Laptop GPU, 8188 MiB, 572.83

说明：本项目**全部阶段都不需要 GPU**。阶段 7 的 PPO 用 CPU 训练（单环境 470–550 步/秒，8 个并行约 4000–4400）；阶段 9 的分割网络只有 10 万参数，CPU 上 20 个 epoch 约 60 秒。GPU 只在你想加速微调时有用。

## 4. 契约常量指纹

- `stage0_env/config.py` 里 153 个全大写常量，排序后 SHA-256 前 16 位：`8c86593387445669`

> 这个指纹变了，说明有人改了契约（轮距、雷达量程、奖励权重……）。
> 教程里所有数字都基于上表的环境 + 这个指纹，两者任一改变都要重跑验收。

## 5. 复现命令

```powershell
# 1) 建环境（约 3 分钟；conda / venv 任选）
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Windows；Linux/macOS 用 source .venv/bin/activate
pip install -r requirements.txt

# 2) 一次跑完全部 13 个阶段的验收（约 4 分钟）
python verify_all.py

# 3) 三分钟演示
python -m emr demo --seed 2001
```
