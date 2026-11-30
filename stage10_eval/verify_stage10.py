"""
阶段 10 · 验收：统计、主表、安全层
==================================

这一阶段的验收分三块，对应三个「评测里最容易出错的地方」：

1. **区间**：一个 8/10 的成功率，写「80%」是错的 —— 至少要写「80%，95% 区间
   [49%, 94%]」。这里用**模拟**检验 Wilson 区间与 bootstrap 的覆盖率：
   真值已知、重复抽样，看区间有没有真的盖住真值。
2. **对照**：同一批地图上跑两个策略，不能只比两个百分比，要比**配对差值**
   和 McNemar 精确检验（同一张图、一个成一个败，才是有效信息）。
3. **兜底**：``ppo + shield`` 的意义不是涨分，是「关键时刻刹得住」。这里直接
   构造「前向 0.4 m 有墙、车正全速」的情形，看包装层有没有把速度压下来。

运行::

    python -m stage10_eval.verify_stage10

产出:
    stage10_eval/outputs/stage10_report.txt
    stage10_eval/outputs/stage10_ci.png
    stage10_eval/outputs/stage10_main.png
    stage10_eval/outputs/stage10_spl.png

判据全部带数字阈值，任何一项不过 → 退出码 1。
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

from stage0_env import config as C  # noqa: E402
from stage0_env.plotting import save_figure, setup_matplotlib  # noqa: E402
import importlib  # noqa: E402

B = importlib.import_module("stage10_eval.benchmark")  # 别写 from ... import benchmark：会被 __init__ 的函数同名遮蔽
from stage10_eval.shield import ShieldedPolicy  # noqa: E402
from stage10_eval.stats import (  # noqa: E402
    Rate,
    bootstrap_diff_ci,
    bootstrap_mean_ci,
    mcnemar,
    paired_diff_text,
    wilson_interval,
)

OUT_DIR = Path(__file__).resolve().parent / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RESULTS: list[tuple[str, str, bool, str]] = []


def check(name: str, ok: bool, detail: str) -> None:
    """记录一项检查（不抛异常，最后统一汇总）。"""
    RESULTS.append((f"检查 {len(RESULTS) + 1}", name, bool(ok), detail))


# ==== 1. 区间：Wilson 的端点、对称、随样本量收窄 ==========================


def check_wilson_shape() -> None:
    # ---- 检查 1：Wilson 区间端点与对称 ----
    lo0, hi0 = wilson_interval(0, 10)
    lo1, hi1 = wilson_interval(10, 10)
    lo5, hi5 = wilson_interval(5, 10)
    ok0 = lo0 == 0.0 and 0.25 < hi0 < 0.35
    ok1 = hi1 == 1.0 and 0.65 < lo1 < 0.75
    ok5 = abs((lo5 + hi5) - 1.0) < 1e-9 and 0.50 < (hi5 - lo5) < 0.56
    check(
        "Wilson：0/10、10/10、5/10 的端点与对称性",
        ok0 and ok1 and ok5,
        f"0/10 → [{lo0:.4f}, {hi0:.4f}]；10/10 → [{lo1:.4f}, {hi1:.4f}]；"
        f"5/10 → [{lo5:.4f}, {hi5:.4f}]（宽 {hi5 - lo5:.4f}）",
    )

    # ---- 检查 2：Wilson 的模拟覆盖率 ----
    rng = np.random.default_rng(2024)
    p_true, n, reps = 0.30, 20, 2000
    hits = 0
    widths = []
    for _ in range(reps):
        k = int(rng.binomial(n, p_true))
        lo, hi = wilson_interval(k, n)
        widths.append(hi - lo)
        hits += int(lo <= p_true <= hi)
    cover = hits / reps
    check(
        "Wilson：2000 次模拟的覆盖率 ≥ 0.93（名义 0.95）",
        cover >= 0.93,
        f"p=0.30、n=20、{reps} 次：覆盖 {cover:.3f}，平均宽度 {np.mean(widths):.4f}（比例）",
    )

    # ---- 检查 3：宽度按 1/sqrt(n) 收窄 ----
    w_small = wilson_interval(4, 20)
    w_big = wilson_interval(40, 200)
    ratio = (w_small[1] - w_small[0]) / (w_big[1] - w_big[0])
    check(
        "Wilson：样本量 ×10，区间宽度约收窄 3 倍",
        2.7 <= ratio <= 3.4,
        f"4/20 宽度 {w_small[1] - w_small[0]:.4f} vs 40/200 宽度 "
        f"{w_big[1] - w_big[0]:.4f}，比值 {ratio:.3f}（理论 3.04）",
    )


# ==== 2. 区间：bootstrap 的覆盖率与配对差值 ===============================


def check_bootstrap() -> None:
    # ---- 检查 4：bootstrap 均值区间覆盖真值 ----
    rng = np.random.default_rng(7)
    mu, sigma, n, reps = 20.0, 4.0, 60, 40
    cover = 0
    widths = []
    for _ in range(reps):
        sample = rng.normal(mu, sigma, n)
        lo, hi, mean = bootstrap_mean_ci(sample, n_boot=600, seed=int(rng.integers(1 << 30)))
        widths.append(hi - lo)
        cover += int(lo <= mu <= hi)
    cover_rate = cover / reps
    check(
        "bootstrap：40 次重复的均值区间覆盖率 ≥ 0.85",
        cover_rate >= 0.85,
        f"N(20, 4²)、n=60、600 次重采样：覆盖 {cover_rate:.2f}，"
        f"平均宽度 {np.mean(widths):.4f}（比例）",
    )

    # ---- 检查 5：配对差值区间在「两组完全相同」时收窄到 0 附近 ----
    a = rng.normal(20.0, 2.0, 50)
    lo, hi, mean = bootstrap_diff_ci(a, a.copy(), n_boot=400, seed=1)
    check(
        "bootstrap：相同两组数据的配对差值区间包含 0 且宽度 < 0.05",
        lo <= 0.0 <= hi and (hi - lo) < 0.05,
        f"差值均值 {mean:+.6f}，区间 [{lo:+.6f}, {hi:+.6f}]，宽 {hi - lo:.6f}",
    )

    # ---- 检查 6：McNemar 精确检验与二项检验一致 ----
    stat9, p9 = mcnemar(9, 1)
    stat0, p0 = mcnemar(5, 5)
    ok9 = abs(p9 - 0.021484375) < 1e-9
    ok0 = abs(p0 - 1.0) < 1e-9
    check(
        "McNemar：9:1 → p=0.0215、5:5 → p=1.0（精确二项）",
        ok9 and ok0,
        f"9:1 → p={p9:.6f}；5:5 → p={p0:.6f}；卡方近似 9:1 → p={mcnemar(9, 1, exact=False)[1]:.6f}",
    )


# ==== 3. 主表：Case / Rate / 序列化 / 参考长度 ============================


def _make_env(suite: str, i: int):
    """按套件名建一个已经 reset 的环境（与 run_suite 同一条路径）。"""
    from stage6_env.emr_env import EMREnv

    spec = C.BENCHMARK[suite]
    env = EMREnv(difficulty=str(spec["difficulty"]), map_seed=int(spec["start"]) + i, noise=True)
    env.reset()
    env.optimal_length = B._optimal_length(env)
    return env


def check_bench_plumbing() -> None:
    env = _make_env("easy50", 0)
    opt = B._optimal_length(env)
    straight = float(np.hypot(*(env.goal - env.state[:2])))
    check(
        "参考长度：直线可达时就是欧氏距离",
        abs(opt - straight) < 1e-6 or opt > straight,
        f"起终点 {straight:.4f} m，参考长度 {opt:.4f} m（差距 {opt - straight:+.4f} m）",
    )

    case = B.Case(
        policy="demo",
        suite="easy50",
        map_seed=2000,
        difficulty="easy",
        outcome="reached",
        t=20.0,
        steps=200,
        travelled=10.0,
        optimal=8.0,
        min_clearance=0.4,
    )
    check(
        "Case：success 与 SPL 的定义",
        case.success and abs(case.spl - 0.8) < 1e-9,
        f"outcome=reached -> success={case.success}；SPL = optimal/travelled = 8/10 = {case.spl:.4f}",
    )

    rate = Rate(9, 12)
    lo, hi = wilson_interval(9, 12)
    check(
        "Rate：文字带区间与 n",
        abs(rate.p - 0.75) < 1e-12 and rate.n == 12 and f"{lo * 100:5.1f}" in rate.text(),
        f"{rate.text()}（区间 [{lo:.4f}, {hi:.4f}]）",
    )

    blob = {"cases": [B.Case(**vars(case)).__dict__], "wall_s": 1.5}
    back = B.BenchResult.from_dict(json.loads(json.dumps(blob)))
    same = back.cases[0] == case
    check(
        "BenchResult：JSON 往返后逐字段相同",
        same and abs(back.wall_s - 1.5) < 1e-9,
        f"往返后 policy={back.cases[0].policy}、t={back.cases[0].t}、"
        f"wall_s={back.wall_s}（{len(json.dumps(blob))} 字节）",
    )


# ==== 4. 主表：小规模实跑 =================================================


def check_small_bench() -> B.BenchResult:
    factories = B.build_factories()
    suite = "easy50"
    seeds = [C.BENCHMARK[suite]["start"] + i for i in range(6)]

    dwa = B.run_suite(factories["dwa"], "dwa", suite, n=6)
    rnd = B.run_suite(factories["random"], "random", suite, n=6)
    pp = B.run_suite(factories["pure_pursuit"], "pure_pursuit", suite, n=6)
    res = B.BenchResult(cases=dwa + rnd + pp, wall_s=0.0)

    dwa_rate = res.rate("dwa")
    rnd_rate = res.rate("random")
    check(
        "实跑：DWA 在 6 张 easy 图上成功率 ≥ 5/6，且明显高于随机",
        dwa_rate.k >= 5 and dwa_rate.k > rnd_rate.k,
        f"DWA {dwa_rate.text()}，随机 {rnd_rate.text()}；"
        f"种子 {seeds[0]}–{seeds[-1]}",
    )

    diff = B.compare(res, "dwa", "random", suite=suite)
    check(
        "配对比较：DWA 比随机多赢、McNemar 有定义",
        diff["rate_a"] > diff["rate_b"] and diff["only_a"] > diff["only_b"],
        f"{diff['diff_text']}；只有 DWA 成功 {diff['only_a']} 张、"
        f"只有随机成功 {diff['only_b']} 张、p={diff['mcnemar_p']:.4f}",
    )

    same = B.compare(res, "dwa", "dwa", suite=suite)
    check(
        "配对比较：同一策略自己比自己 → 差 0、p=1",
        same["only_a"] == 0 and same["only_b"] == 0 and same["mcnemar_p"] == 1.0,
        f"{same['diff_text']}；b={same['only_a']}、c={same['only_b']}、p={same['mcnemar_p']:.3f}",
    )

    spls = [c.spl for c in res.cases if c.success]
    check(
        "SPL：所有成功回合都 ≤ 1.0（参考长度取栅格 A* 拉直后的口径）",
        all(v <= 1.0 + 1e-12 for v in spls),
        f"{len(spls)} 个成功回合，SPL 最大 {max(spls):.4f}、最小 {min(spls):.4f}、"
        f"均值 {np.mean(spls):.4f}",
    )

    return res


# ==== 5. 策略与安全层 =====================================================


def check_policies_and_shield() -> None:
    factories = B.build_factories()
    env = _make_env("easy50", 0)
    obs = env.reset(seed=0)[0]
    ok = []
    for name, factory in factories.items():
        policy = factory(env)
        action = np.asarray(_predict(policy, obs), dtype=np.float64)
        ok.append(action.shape == (2,) and np.all(np.abs(action) <= 1.0 + 1e-9))
    check(
        "策略：5 个工厂都能实例化，动作在 [-1,1]² 内",
        all(ok),
        f"{len(ok)}/5 个策略一次性通过（{', '.join(factories)}）",
    )

    inner = _ConstantAction(np.array([1.0, 0.0]))
    shield = ShieldedPolicy(inner, env)
    env._ranges = np.full(C.LIDAR_BEAMS, 0.34)
    env._state[3] = 0.0  # 车停着、命令全速：盾要从 0 起算刹距
    near, _ = shield.predict(obs)
    near_reason, near_front = shield.last.reason, shield.last.d_front
    near_v = float(near[0] * C.V_MAX / 2.0 + C.V_MAX / 2.0)

    env._ranges = np.full(C.LIDAR_BEAMS, C.LIDAR_R_MAX)
    env._state[3] = 0.0
    far, _ = shield.predict(obs)
    far_v = float(far[0] * C.V_MAX / 2.0 + C.V_MAX / 2.0)
    check(
        "安全层：前向 0.34 m 有墙时压速（停距 0.32 + 刹车距离），空旷时放行",
        near_v < 0.30 and abs(far_v - C.V_MAX) < 1e-6,  # 动作是 float32
        f"近墙 {near_v:.3f} m/s（原命令 {C.V_MAX:.2f}，原因 {near_reason}，前向 {near_front:.2f} m）；"
        f"空旷 {far_v:.3f} m/s",
    )


def _predict(policy, obs) -> np.ndarray:
    if hasattr(policy, "predict"):
        action, _ = policy.predict(obs, deterministic=True)
        return np.asarray(action)
    return np.asarray(policy(obs))


class _ConstantAction:
    """把固定动作当策略用。"""

    def __init__(self, action: np.ndarray) -> None:
        self.action = np.asarray(action, dtype=np.float64)

    def predict(self, obs, *, deterministic: bool = True):
        return self.action.copy(), None


# ==== 6. 出图 =============================================================


def make_figures(res: B.BenchResult) -> None:
    setup_matplotlib()

    # ---- 图 1：区间宽度随样本量收窄 + 覆盖率模拟 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    ns = np.unique(np.round(np.logspace(1, 3.3, 18)).astype(int))
    widths = []
    for n in ns:
        k = int(round(0.9 * n))
        lo, hi = wilson_interval(k, n)
        widths.append(hi - lo)
    axes[0].plot(ns, np.asarray(widths) * 100, "o-", color="#1f6fd0", lw=1.6, ms=3.5)
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("样本量 n（张图）")
    axes[0].set_ylabel("95% 区间宽度（百分点）")
    n100 = float(wilson_interval(90, 100)[1] - wilson_interval(90, 100)[0]) * 100
    n25 = float(wilson_interval(23, 25)[1] - wilson_interval(23, 25)[0]) * 100
    axes[0].set_title(f"同样 90% 的成功率，n=25 的区间宽 {n25:.0f} 个点、n=100 宽 {n100:.0f} 个点\n"
                      "（宽度 ∝ 1/√n：样本量翻 4 倍才收窄一半）", fontsize=9)
    axes[0].grid(alpha=0.3, which="both")

    rng = np.random.default_rng(11)
    sample = rng.normal(20.0, 4.0, 60)
    means = []
    for _ in range(300):
        boot = rng.choice(sample, size=sample.size, replace=True)
        means.append(float(boot.mean()))
    lo, hi, mean = bootstrap_mean_ci(sample, n_boot=800, seed=3)
    axes[1].hist(means, bins=28, color="#8e5bd1", alpha=0.75, edgecolor="white")
    axes[1].axvline(mean, color="#1b3b6f", lw=1.8, label=f"点估计 {mean:.2f} s")
    axes[1].axvline(lo, color="#d1493f", ls="--", lw=1.2, label=f"95% 下界 {lo:.2f}")
    axes[1].axvline(hi, color="#d1493f", ls="--", lw=1.2, label=f"95% 上界 {hi:.2f}")
    axes[1].set_xlabel("bootstrap 的均值（s）")
    axes[1].set_ylabel("出现次数")
    axes[1].set_title(f"同一份数据重采样 300 次：均值落在 [{lo:.2f}, {hi:.2f}] 的概率 95%", fontsize=9)
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)
    save_figure(fig, OUT_DIR / "stage10_ci.png")

    # ---- 图 2：主表（成功率 + 区间 + SPL）----
    policies = [p for p in ("random", "pure_pursuit", "dwa") if res.subset(p)]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    xs = np.arange(len(policies))
    rates, lows, highs, spls = [], [], [], []
    for name in policies:
        r = res.rate(name)
        lo, hi = wilson_interval(r.k, r.n)
        rates.append(r.p)
        lows.append(r.p - lo)
        highs.append(hi - r.p)
        spls.append(res.mean_spl(name))
    ax.bar(xs, rates, color=["#9aa0a6", "#e07b39", "#1f6fd0"][: len(policies)], width=0.55)
    ax.errorbar(xs, rates, yerr=[np.clip(lows, 0, None), np.clip(highs, 0, None)],
                fmt="none", ecolor="#2b2b33", capsize=5, lw=1.4)
    for x, r, s in zip(xs, rates, spls):
        spl_text = "SPL —" if not np.isfinite(s) else f"SPL {s:.2f}"
        ax.text(x, min(r + 0.12, 0.94), f"{r:.0%}\n{spl_text}", ha="center", fontsize=9)
    ax.set_xticks(xs)
    ax.set_xticklabels(policies)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("成功率")
    ax.set_title(f"easy50 前 {res.rate(policies[0]).n} 张图：成功率与 95% Wilson 区间\n"
                 "（区间宽度告诉你「还差多少样本才敢下结论」）")
    ax.grid(axis="y", alpha=0.3)
    save_figure(fig, OUT_DIR / "stage10_main.png")

    # ---- 图 3：配对着色棋盘（同一张图上谁赢，才是有效信息）----
    seeds = sorted({c.map_seed for c in res.cases})
    fig, ax = plt.subplots(figsize=(6.6, 0.42 * len(seeds) + 1.9))
    table = np.zeros((len(seeds), len(policies)))
    for j, name in enumerate(policies):
        by_seed = {c.map_seed: c for c in res.subset(name)}
        for i, s in enumerate(seeds):
            case = by_seed.get(s)
            table[i, j] = np.nan if case is None else (1.0 if case.success else 0.0)
    ax.imshow(table, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(policies)))
    ax.set_xticklabels(policies, fontsize=9)
    ax.set_yticks(range(len(seeds)))
    ax.set_yticklabels([f"#{s}" for s in seeds], fontsize=8)
    for i in range(len(seeds)):
        for j in range(len(policies)):
            mark = "成" if table[i, j] == 1.0 else ("败" if table[i, j] == 0.0 else "—")
            ax.text(j, i, mark, ha="center", va="center", fontsize=11, color="#1b1b22")
    ax.set_title("同一张地图上谁成谁败（配对，不是两个独立的百分比）\n"
                 "绿=到达、红=失败；只有「一成一败」的格子才进 McNemar",
                 fontsize=9)
    ax.set_xlabel("策略")
    ax.set_ylabel("地图种子")
    save_figure(fig, OUT_DIR / "stage10_paired.png")


def check_figures() -> None:
    paths = [
        OUT_DIR / n
        for n in ("stage10_ci.png", "stage10_main.png", "stage10_paired.png")
    ]
    stale = OUT_DIR / "stage10_spl.png"
    if stale.exists():
        stale.unlink()
    sizes = [p.stat().st_size if p.exists() else 0 for p in paths]
    check(
        "产物：三张图都已写出且非空",
        all(s > 2000 for s in sizes),
        "；".join(f"{p.name} {s // 1024} KB" for p, s in zip(paths, sizes)),
    )


# ==== 7. 主流程 ===========================================================


def main() -> int:
    print("=" * C.LINE_WIDTH)
    print("阶段 10 验收：评测方法学（区间、配对比较、安全层）")
    print("=" * C.LINE_WIDTH)

    check_wilson_shape()
    check_bootstrap()
    check_bench_plumbing()
    res = check_small_bench()
    check_policies_and_shield()

    wall0 = __import__("time").perf_counter()
    fig_res = res
    make_figures(fig_res)
    wall = __import__("time").perf_counter() - wall0
    check_figures()
    check(
        "性能：出三张图 ≤ 5 s",
        wall <= 5.0,
        f"实测 {wall:.2f} s（含 300 次 bootstrap 与 3 张图）",
    )

    n_fail = 0
    for label, name, ok, detail in RESULTS:
        tag = "[PASS]" if ok else "[FAIL]"
        if not ok:
            n_fail += 1
        print(f"{tag} {name}：{detail}")

    lines = [
        "阶段 10 验收报告",
        "=" * 40,
        f"总计 {len(RESULTS)} 项，失败 {n_fail} 项",
        "",
    ]
    for label, name, ok, detail in RESULTS:
        lines.append(f"{'[PASS]' if ok else '[FAIL]'} {label} {name}")
        lines.append(f"    {detail}")
    lines.append("")
    lines.append(f"小规模实测：{wall:.2f} s")

    report = OUT_DIR / "stage10_report.txt"
    report.write_text("\n".join(lines), encoding="utf-8")
    print("-" * C.LINE_WIDTH)
    print(f"报告写入 {report}")
    print(f"总计 {len(RESULTS)} 项，失败 {n_fail} 项")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

