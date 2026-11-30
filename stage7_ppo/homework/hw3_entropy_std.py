"""
============================================================================
阶段 7 · 作业 3：熵项穿过 0，不等于策略「不探索了」
============================================================================
目标
----
训练日志里有一列 ``entropy_loss``，值从 v8 开局的 +0.1416 一路走到
收尾的 −0.2765。第一次看到「熵损失为负」的人很容易得出两个错误结论：

- 「熵塌到 0 了，策略完全不探索」；
- 「熵是负的，说明代码写错了」。

这道题让你把 ``entropy_loss`` 换算成高斯策略的**动作标准差 σ**，
再回头看 v8 的 1.2M 步到底发生了什么。你会看到：

    σ 从 0.2254 只涨到 0.2778，全程在 0.22–0.28 之间；
    穿过 0 的是 −H（熵的相反数），不是熵本身。

公式（2 维对角高斯，SB3 的 ``entropy_loss`` = −H）
----------------------------------------------------
    每个维度的微分熵：h = ln σ + 0.5·ln(2πe)
    两个维度相加：    H = 2·ln σ + ln(2πe) = 2·ln σ + 2.837877
    所以：            σ = exp((H − 2.837877) / 2)
    而 H = −entropy_loss

数据
----
    runs/ppo_easy_v8.csv   61 行，20k 一步，warm start + γ 修正 + std 0.22
    runs/ppo_easy_v4.csv   20 行，纯 PPO 400k，std 默认 1.0

运行
----
    python stage7_ppo/homework/hw3_entropy_std.py

产出
----
    终端：
      1) 换算公式与两个 sanity check（v8 首行 ≈ 0.225；v4 首行 ≈ 1.004）
      2) v8 每 100k 的 σ 与 val_success 表
      3) 四等分趋势 + [PASS]/[FAIL] 判据

提示
----
- CSV 用标准库 ``csv.DictReader`` 读，不要引入 pandas。
- 先确认 ``entropy_loss`` 的符号：SB3 的 loss 是 ``−entropy.mean()``。
- ``math.log(2 * math.pi * math.e)`` 就是 2.837877…，别手抄。
- v8 的 20k 那行 σ 是 0.2254，比 ``exp(−1.5)=0.2231`` 略大：
  因为第一步更新已经把 log_std 抬高了一点。
============================================================================
"""
from __future__ import annotations

import csv
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]   # homework 是两级
sys.path.insert(0, str(ROOT))

from stage0_env.config import ACTION_DIM, PPO_LOG_STD_INIT

#: 2 维高斯的熵常数：ln(2πe) = 2.8378770664093453。
LOG_2PI_E = math.log(2.0 * math.pi * math.e)

#: 日志位置。
CSV_V8 = ROOT / "runs" / "ppo_easy_v8.csv"
CSV_V4 = ROOT / "runs" / "ppo_easy_v4.csv"

#: 打印表格时抽样的步数间隔。
PRINT_EVERY = 100_000


# ============================================================================
# 1. 换算
# ============================================================================
def sigma_from_entropy_loss(entropy_loss: float, *, action_dim: int = ACTION_DIM) -> float:
    """把 SB3 的 ``entropy_loss`` 换算成对角高斯的动作标准差 σ。

    要求
    ----
    - ``H = −entropy_loss``（SB3 的 loss 是负熵）；
    - 每个维度 ``h = ln σ + 0.5·ln(2πe)``，``action_dim`` 个维度相加；
    - 返回 ``σ = exp((H − action_dim·0.5·ln(2πe)) / action_dim)``；
    - ``entropy_loss`` 是 nan 时返回 ``nan``（不要抛错，日志里真的会出现）。

    提示：``action_dim`` 默认取 ``ACTION_DIM``，不要写死 2；
    但本题的动作确实是 2 维，所以分母会是 2。
    """
    raise NotImplementedError("请先实现 sigma_from_entropy_loss()")


def read_curve(path: pathlib.Path) -> list[dict[str, float]]:
    """读 ``health.py`` 写出的 CSV，返回按 timesteps 升序的记录。

    要求
    ----
    - 用 ``csv.DictReader``，只保留 ``timesteps``、``entropy_loss``、
      ``val_success``、``ep_len_mean`` 四列；
    - 空字符串 / ``"nan"`` 统一转成 ``float("nan")``；
    - 按 ``timesteps`` 排序后返回；
    - 文件不存在时抛 ``FileNotFoundError``，并带上路径。

    提示：``int(row["timesteps"])`` 之前先 ``strip()``。
    """
    raise NotImplementedError("请先实现 read_curve()")


def quarter_trend(
    rows: list[dict[str, float]],
    *,
    n_bins: int = 4,
) -> list[tuple[int, int, float, float]]:
    """把整条曲线按时间四等分，返回每段的 ``(首步, 末步, 平均 σ, 平均成功率)``。

    要求
    ----
    - 丢弃 ``entropy_loss`` 或 ``val_success`` 为 nan 的行再分桶；
    - 桶边界用「行数」均分，不要求步数严格等距；
    - 每段返回四个值：首步、末步、σ 均值、成功率均值；
    - 行数少于 ``n_bins`` 时抛 ``ValueError``。

    提示：这一问是让你看「σ 的趋势」而不是「某一行的偶然值」；
    单个 20k 点的 val_success 只有 5 张图，抖动 ±30 个点是正常的。
    """
    raise NotImplementedError("请先实现 quarter_trend()")


# ============================================================================
# 2. 主流程
# ============================================================================
def main() -> int:
    print("=" * 78)
    print(" 作业 3：把 entropy_loss 换算成 σ —— v8 的熵项到底发生了什么")
    print("=" * 78)
    print(f" 公式：H = {ACTION_DIM}·ln σ + ln(2πe)，ln(2πe) = {LOG_2PI_E:.6f}")
    print(f"      σ = exp((−entropy_loss − {ACTION_DIM}·ln(2πe)/2) / {ACTION_DIM})")
    print(f" 参照：PPO_LOG_STD_INIT={PPO_LOG_STD_INIT:g} → σ0 = "
          f"{math.exp(PPO_LOG_STD_INIT):.4f}")

    try:
        curve = read_curve(CSV_V8)
        v4 = read_curve(CSV_V4)
        s_v8_first = sigma_from_entropy_loss(curve[0]["entropy_loss"])
        s_v8_last = sigma_from_entropy_loss(curve[-1]["entropy_loss"])
        s_v4_first = sigma_from_entropy_loss(v4[0]["entropy_loss"])
        trend = quarter_trend(curve)
    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        return 1

    print()
    print(" 1. 两个 sanity check")
    print(f"    v8 首行（{curve[0]['timesteps']:.0f} 步）entropy_loss="
          f"{curve[0]['entropy_loss']:+.4f} → σ={s_v8_first:.4f}"
          "（≈ exp(−1.5)，温启动的初值）")
    print(f"    v4 首行（{v4[0]['timesteps']:.0f} 步）entropy_loss="
          f"{v4[0]['entropy_loss']:+.4f} → σ={s_v4_first:.4f}"
          "（≈ 1.0，log_std_init 默认 0 的后果）")
    print(f"    v4 用的是纯 PPO：动作是 [−1,1]，σ=1 等于每步在整条动作区间上乱撞。")

    print()
    print(f" 2. v8 每 {PRINT_EVERY // 1000}k 步的 σ 与验证成功率")
    print(f"    {'步数':>9}{'entropy_loss':>15}{'σ':>10}{'val_success':>13}"
          f"{'ep_len_mean':>13}")
    print("    " + "-" * 60)
    shown = 0
    for row in curve:
        if row["timesteps"] % PRINT_EVERY == 0 or row is curve[0] or row is curve[-1]:
            sigma = sigma_from_entropy_loss(row["entropy_loss"])
            print(f"    {row['timesteps']:>9.0f}{row['entropy_loss']:>+15.4f}"
                  f"{sigma:>10.4f}{row['val_success']:>13.3f}"
                  f"{row['ep_len_mean']:>13.1f}")
            shown += 1
    print(f"    （共 {len(curve)} 行，打印 {shown} 行）")

    print()
    print(" 3. 四等分趋势")
    print(f"    {'区间':<22}{'平均 σ':>10}{'平均成功率':>13}")
    print("    " + "-" * 45)
    for lo, hi, sigma, success in trend:
        print(f"    {lo:>9.0f}–{hi:<10.0f}{sigma:>10.4f}{success:>13.3f}")

    sigmas = [sigma_from_entropy_loss(r["entropy_loss"]) for r in curve]
    s_min, s_max = min(sigmas), max(sigmas)
    ok = (
        abs(s_v8_first - 0.2254) < 0.002
        and abs(s_v4_first - 1.0) < 0.02
        and 0.22 <= s_v8_first <= 0.23
        and 0.27 <= s_v8_last <= 0.285
        and (s_max - s_min) < 0.06
        and all(s > 0.2 for s in sigmas)
    )

    print()
    print(" 4. 结论")
    print(f"    σ 全程在 [{s_min:.4f}, {s_max:.4f}]，极差 {s_max - s_min:.4f}；"
          "根本没有「塌到 0」。")
    print(f"    entropy_loss 穿过 0 只说明 H < 0：σ<1 的高斯熵本来就是负的，")
    print(f"    因为微分熵可以为负（离散熵才非负）。")
    print(f"    真正塌的是成功率：v8 在 260k 到过 100%，之后一路震荡到 50%；"
          "这不是「不探索」，")
    print(f"    是策略在几条几乎等价的绕行路线之间来回换，验证集只有 5 张图，"
          "分辨不出来。")
    print(f"    对照组：v4 的 σ 从 {s_v4_first:.3f} 缓慢降到 "
          f"{sigma_from_entropy_loss(v4[-1]['entropy_loss']):.3f}，"
          "那才是「探索收缩」的样子。")

    print()
    print(" SELF CHECK（答案写在这里，别只写「是」）")
    print("  1. 为什么高斯策略的微分熵可以是负的，而离散分布的熵永远 ≥ 0？")
    print("  2. entropy_loss 从 +0.14 到 −0.28，σ 只从 0.225 到 0.278，")
    print("     为什么「熵损失变了 0.42」只对应「σ 变了 0.05」？")
    print("  3. 如果 σ 没有塌，v8 后期成功率震荡还能用「探索不足」解释吗？")
    print()
    print(f" [{'PASS' if ok else 'FAIL'}] 判据：v8 首行 σ≈0.225、末行 σ∈[0.27,0.285]；"
          f"全程 σ>0.2 且极差<0.06；v4 首行 σ≈1.0")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
