"""
阶段 7 · 验收：PPO 训练管线（向量化环境、行为克隆、评测、日志）
================================================================

这一阶段的代码不「算」东西，它**组织**东西：把环境变成 SB3 能吃的 VecEnv、
把一次评测封装成可复现的表格、把 BC 权重搬进 PPO、把训练日志落成 CSV。
组织代码最容易犯的错是「跑起来了但没算对」，所以验收的重点是**结构化断言**：

- 观测/动作的形状、dtype、值域；
- 同种子逐位可复现、不同环境拿到不同地图；
- BC 网络参数量 = 32,642，且 ``warm_start_ppo`` 真的把权重搬了进去（逐位比较）；
- 层数不匹配时必须抛 ``RuntimeError``，不能静默跳过；
- 训练日志 CSV 的列与 ``CSV_COLUMNS`` 一致、第一行数据里 fps > 0；
- checkpoint 真的落盘。

运行::

    python -m stage7_ppo.verify_stage7

产出:
    stage7_ppo/outputs/stage7_report.txt
    stage7_ppo/outputs/stage7_curves.png
    stage7_ppo/outputs/stage7_bc.png
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from stage0_env import config as C  # noqa: E402
from stage0_env.plotting import save_figure, setup_matplotlib  # noqa: E402
from stage6_env.emr_env import EMREnv  # noqa: E402
# 注意：不能用 ``from stage7_ppo import evaluate as E`` —— 包 __init__ 里也导出了
# 一个叫 evaluate 的**函数**（顶层便捷入口），同名会遮蔽同名模块。这里按模块名取。
import importlib  # noqa: E402

E = importlib.import_module("stage7_ppo.evaluate")  # noqa: E402
from stage7_ppo import health as H  # noqa: E402
from stage7_ppo import imitation as IM  # noqa: E402
from stage7_ppo import vec as V  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RESULTS: list[tuple[str, str, bool, str]] = []


def check(name: str, ok: bool, detail: str) -> None:
    RESULTS.append((f"检查 {len(RESULTS) + 1}", name, bool(ok), detail))


# ==== 1. 向量化环境 ========================================================


def check_vec_env() -> None:
    env = V.make_env(difficulty="easy", seed=3)()
    obs, _ = env.reset(seed=3)
    ok_obs = obs.shape == (C.OBS_DIM,) and obs.dtype == np.float32
    ok_range = np.all(np.isfinite(obs)) and np.all(np.abs(obs) <= 1.0 + 1e-6)
    check(
        "make_env：单环境观测 123 维 float32、落在观测空间 [-1,1] 内",
        ok_obs and ok_range,
        f"shape {obs.shape}、dtype {obs.dtype}、本帧范围 [{obs.min():.3f}, {obs.max():.3f}]"
        "（空间上界是 ±1；本帧没有倒车，所以 ω/W_MAX 与 sin 项没到负半轴）",
    )
    env.close()

    venv = V.make_vec_env(n_envs=2, difficulty="easy", seed=0, subproc=False)
    obs2 = venv.reset()
    ok_shape = obs2.shape == (2, C.OBS_DIM)
    venv.close()
    check(
        "make_vec_env：2 个环境的观测是 (2, 123)",
        ok_shape,
        f"shape {obs2.shape}、dtype {obs2.dtype}（DummyVecEnv + VecNormalize）",
    )

    # ---- 检查 3：同种子逐位一致 ----
    a = V.make_vec_env(n_envs=2, difficulty="easy", seed=0, subproc=False)
    b = V.make_vec_env(n_envs=2, difficulty="easy", seed=0, subproc=False)
    oa, ob = a.reset(), b.reset()
    same = float(np.max(np.abs(oa - ob)))
    a.close()
    b.close()
    check(
        "同种子：两个 VecEnv 的初始观测逐位相同",
        same == 0.0,
        f"最大差 {same:.1e}（seed=0、2 个环境，噪声也复现）",
    )

    # ---- 检查 4：每个 worker 拿不同的地图 ----
    venv = V.make_vec_env(n_envs=3, difficulty="easy", seed=0, subproc=False)
    venv.reset()
    seeds = [int(venv.get_attr("map_seed", i)[0]) for i in range(3)]
    venv.close()
    check(
        "每环境不同地图：seed+i 而不是同一个种子",
        len(set(seeds)) == 3 and seeds != sorted(seeds)[::1] * 3,
        f"3 个 worker 的地图种子 {seeds}（互不相同）",
    )


# ==== 2. 评测封装 ==========================================================


def check_evaluate() -> None:
    zero = lambda obs: np.zeros(C.ACTION_DIM, dtype=np.float32)  # noqa: E731
    summary = E.evaluate(zero, suite="easy50", n=2, verbose=False)
    outcomes = {r.outcome for r in summary.rows}
    check(
        "evaluate：零动作策略在 2 张 easy 图上跑完，结局都在枚举里",
        summary.n == 2 and outcomes <= set(C.FAILURE_MODES) | {"reached"},
        f"n={summary.n}、结局 {sorted(outcomes)}、成功率 {summary.success_rate:.0%}、"
        f"墙钟 {summary.wall_s:.2f} s",
    )

    env = EMREnv(difficulty="easy", map_seed=2000)
    env.reset()
    optimal = E.optimal_length(env)
    straight = float(np.hypot(*(env.goal - env.state[:2])))
    env.close()
    check(
        "optimal_length：参考长度 ≥ 起终点直线距离",
        optimal > 0.5 and optimal >= straight - 1e-6,
        f"起终点 {straight:.3f} m、参考长度 {optimal:.3f} m（差 {optimal - straight:+.3f} m）",
    )


# ==== 3. 行为克隆与温启动 ==================================================


def check_imitation() -> None:
    net = IM.build_bc_net()
    n_par = sum(p.numel() for p in net.parameters())
    out = net(IM._torch().zeros(4, C.OBS_DIM, dtype=IM._torch().float32))
    ok_shape = tuple(out.shape) == (4, C.ACTION_DIM)
    check(
        "BC 网络：123→128→128→2，参数量 32,642",
        n_par == 32642 and ok_shape,
        f"参数量 {n_par}、输出 shape {tuple(out.shape)}",
    )

    # 仓库里不带预训练权重：没有 models/bc_policy.pt 时，用同结构的随机初始化
    # 权重落一个临时文件，把"加载 / 确定性 / 暖启动搬运 / 层数校验"这四件事
    # 照样测掉。也就是说，这一步验的是接口，不是精度。
    weight_path = IM.BC_PATH
    tmp_path: Path | None = None
    if not weight_path.exists():
        torch = IM._torch()
        tmp_path = OUT_DIR / "_bc_verify.pt"
        tmp_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": net.state_dict(), "hidden": list(IM.BC_HIDDEN)}, tmp_path)
        weight_path = tmp_path
    policy = IM.BCPolicy(weight_path)
    obs = np.zeros(C.OBS_DIM, dtype=np.float32)
    a1, _ = policy.predict(obs)
    a2, _ = policy.predict(obs)
    _src = "预训练权重" if tmp_path is None else "临时权重（仓库不含预训练权重，随机初始化）"
    check(
        "BCPolicy：同一观测两次预测逐位相同",
        np.array_equal(a1, a2) and a1.shape == (C.ACTION_DIM,),
        f"{_src}；动作 {np.round(a1, 4).tolist()}",
    )

    # ---- 检查 8：温启动真的搬了权重 ----
    torch = IM._torch()
    from stage7_ppo.train import build_model

    venv = V.make_vec_env(n_envs=2, difficulty="easy", seed=0, subproc=False)
    model = build_model(venv, seed=0, lr=1e-4)
    info = IM.warm_start_ppo(model, path=weight_path, verbose=False)
    blob = torch.load(weight_path, map_location="cpu", weights_only=False)
    bc_layers = [v for k, v in blob["state_dict"].items() if k.endswith("weight") and v.ndim == 2]
    pi_w = model.policy.mlp_extractor.policy_net[0].weight.detach().cpu()
    diff = float((pi_w - bc_layers[0]).abs().max())
    check(
        "warm_start_ppo：policy_net 第 1 层与 BC 权重逐位相同",
        diff == 0.0 and info.get("layers") == 2.0,
        f"最大差 {diff:.1e}、搬运统计 {info}",
    )

    # ---- 检查 9：层数不匹配必须报错 ----
    class _Odd(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.a = torch.nn.Linear(3, 3)

        def forward(self, x):  # noqa: D103
            return self.a(x)

    odd_path = OUT_DIR / "_odd_bc.pt"
    torch.save({"state_dict": _Odd().state_dict(), "hidden": [3]}, odd_path)
    raised = False
    try:
        IM.warm_start_ppo(model, path=odd_path, verbose=False)
    except RuntimeError:
        raised = True
    odd_path.unlink(missing_ok=True)
    venv.close()
    check(
        "warm_start_ppo：层数不符时抛 RuntimeError（不静默跳过）",
        raised,
        "构造了一个只有 1 层的 BC 权重，调用后确实抛了 RuntimeError",
    )
    if tmp_path is not None:
        tmp_path.unlink(missing_ok=True)


# ==== 4. 健康日志与 checkpoint =============================================


def check_health_and_checkpoint() -> None:
    from stable_baselines3.common.callbacks import CheckpointCallback

    venv = V.make_vec_env(n_envs=2, difficulty="easy", seed=0, subproc=False)
    csv_path = OUT_DIR / "_health.csv"
    ckpt_dir = OUT_DIR / "_ckpt"
    csv_path.unlink(missing_ok=True)
    for p in ckpt_dir.glob("*"):
        p.unlink()

    from stable_baselines3 import PPO

    # 直接建一个「小号」PPO：n_steps 必须在构造时给，改了 model.n_steps 不会重算 buffer 大小
    model = PPO(
        "MlpPolicy",
        venv,
        n_steps=256,
        batch_size=64,
        n_epochs=2,
        learning_rate=1e-4,
        policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64])),
        seed=0,
        device="cpu",
        verbose=0,
    )
    # 只训 512 步，必须把体检周期压到 256，否则第一次体检永远走不到
    log = H.HealthLog(csv_path, n_val=1, difficulty="easy", every=256, verbose=0)
    ckpt = CheckpointCallback(
        save_freq=128, save_path=ckpt_dir, name_prefix="smoke", save_vecnormalize=True
    )
    model.learn(total_timesteps=512, callback=[log, ckpt], progress_bar=False)

    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    header = list(rows[0].keys()) if rows else []
    fps = float(rows[-1]["fps"]) if rows else 0.0
    val_ok = rows and all(0.0 <= float(r["val_success"]) <= 1.0 for r in rows)
    check(
        "HealthLog：CSV 列齐全、至少一行、fps > 0",
        header == H.CSV_COLUMNS and len(rows) >= 1 and fps > 0 and bool(val_ok),
        f"{len(rows)} 行 × {len(header)} 列，fps={fps:.0f}、"
        f"val_success={rows[-1]['val_success'] if rows else '-'}",
    )

    files = sorted(ckpt_dir.glob("*.zip"))
    venv.close()
    check(
        "CheckpointCallback：训练中途真的落了盘",
        len(files) >= 1,
        f"{len(files)} 个文件：{[f.name for f in files][:2]}",
    )
    csv_path.unlink(missing_ok=True)
    for p in ckpt_dir.glob("*"):
        p.unlink()
    ckpt_dir.rmdir() if ckpt_dir.exists() else None


# ==== 5. 吞吐 ==============================================================


def check_throughput() -> None:
    # 用 CPU 时间而不是墙钟，并且把测量切成 5 段、每段 100 步：
    # 机器上同时跑着训练（8 个 worker）时，墙钟与单段 CPU 时间都会被抢占拉低，
    # 但短段里偶尔能抢到完整切片。判据看「最好的一段」，同时把中位数写进 detail ——
    # 这样「代码真的慢」和「机器忙」能分开，而不是让验收随机变红。
    env = EMREnv(difficulty="easy", map_seed=2000)
    rng = np.random.default_rng(0)
    env.reset()
    blocks, per_block = 5, 100
    sps_list = []
    for _ in range(blocks):
        t0 = time.process_time()
        for _ in range(per_block):
            _obs, _r, term, trunc, _info = env.step(rng.uniform(-1, 1, C.ACTION_DIM))
            if term or trunc:
                env.reset()
        sps_list.append(per_block / max(time.process_time() - t0, 1e-9))
    env.close()
    best = max(sps_list)
    median = float(np.median(sps_list))
    check(
        "吞吐：单环境 ≥ 150 步/秒（目标 300，CPU 时间，5 段取最好）",
        best >= C.PERF_ENV_SPS_FLOOR,
        f"最好 {best:.0f} 步/秒、中位 {median:.0f} 步/秒（门限 "
        f"{C.PERF_ENV_SPS_FLOOR:.0f}、目标 {C.PERF_ENV_SPS:.0f}；"
        f"5 段：{'/'.join(f'{v:.0f}' for v in sps_list)}）",
    )


# ==== 6. 出图 ==============================================================


def make_figures() -> dict[str, float]:
    setup_matplotlib()
    stats: dict[str, float] = {}

    # ---- 图 1：三次训练的成长曲线 ----
    curves = {}
    for name in ("ppo_easy_v4", "ppo_easy_v6", "ppo_easy_v8"):
        path = ROOT / "runs" / f"{name}.csv"
        if path.exists():
            rows = list(csv.DictReader(path.open(encoding="utf-8")))
            if rows:
                curves[name] = rows
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0))
    colors = {"ppo_easy_v4": "#9aa0a6", "ppo_easy_v6": "#e07b39", "ppo_easy_v8": "#1f6fd0"}
    for name, rows in curves.items():
        ts = [int(r["timesteps"]) / 1000 for r in rows]
        rew = [float(r["ep_rew_mean"]) if r["ep_rew_mean"] not in ("", "nan") else np.nan for r in rows]
        suc = [float(r["val_success"]) for r in rows]
        axes[0].plot(ts, rew, "-", color=colors.get(name, "#666"), lw=1.6, label=name)
        axes[1].plot(ts, suc, "o-", color=colors.get(name, "#666"), lw=1.4, ms=3, label=name)
    axes[0].set_xlabel("训练步数（千步）")
    axes[0].set_ylabel("回合奖励（训练集滑动平均）")
    axes[0].set_title("奖励涨了不等于学会了\n（v4/v6 爬到 20–28，成功率仍停在 40% 上下；v8 蓝线还在跑）")
    axes[1].set_xlabel("训练步数（千步）")
    axes[1].set_ylabel("验证成功率（6 张 val 图）")
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].set_title("6 张 val 图的成功率抖动 ±30 个点\n（所以主表必须给 Wilson 区间，不能只报一个数）")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    save_figure(fig, OUT_DIR / "stage7_curves.png")

    # ---- 图 2：BC 的预测 vs 专家动作 ----
    demo_path = IM.DEMO_PATH if hasattr(IM, "DEMO_PATH") else ROOT / "runs" / "bc_demos.npz"
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.2))
    if Path(demo_path).exists() and IM.BC_PATH.exists():
        blob = np.load(demo_path)
        obs_all, act_all = blob["obs"], blob["act"]
        take = np.linspace(0, len(obs_all) - 1, 4000).astype(int)
        policy = IM.BCPolicy(IM.BC_PATH)
        pred = np.asarray([policy.predict(obs_all[i])[0] for i in take])
        axes[0].scatter(act_all[take, 0], pred[:, 0], s=6, alpha=0.35, color="#1f6fd0")
        axes[0].plot([-1, 1], [-1, 1], "k--", lw=1.0, label="理想线 y=x")
        axes[0].set_xlabel("专家动作第 0 维（速度，归一化）")
        axes[0].set_ylabel("BC 预测第 0 维")
        mae = float(np.mean(np.abs(pred - act_all[take])))
        axes[0].set_title(f"BC 学的是「平均动作」：速度 MAE {mae:.3f}\n（拐角处会被平均成直行）")
        axes[0].legend(fontsize=8)
        axes[0].grid(alpha=0.3)

        resid = (pred - act_all[take]).ravel()
        abs_r = np.sort(np.abs(resid))
        cdf = np.arange(1, abs_r.size + 1) / abs_r.size
        p50, p90, p95 = np.percentile(abs_r, [50, 90, 95])
        # 残差 σ 只有 0.05，直方图会把 98% 的样本挤进一根柱子、甚至把 y 轴顶破；
        # 换成 |残差| 的累积分布，一眼能读出「一半在 0.015 内、95% 在 0.068 内」。
        axes[1].plot(abs_r, cdf, "-", color="#8e5bd1", lw=1.8)
        for q, val, col in ((0.50, p50, "#9aa0a6"), (0.90, p90, "#e07b39"), (0.95, p95, "#d1493f")):
            axes[1].axvline(val, color=col, lw=1.0, ls="--", alpha=0.8)
            axes[1].annotate(f"P{int(q*100)} = {val:.3f}", xy=(val, q), xytext=(val + 0.012, q - 0.12),
                             fontsize=8, color=col,
                             arrowprops=dict(arrowstyle="-", color=col, lw=0.7))
        axes[1].set_xlim(0.0, min(0.30, float(abs_r.max()) * 1.05))
        axes[1].set_ylim(0.0, 1.02)
        axes[1].set_xlabel("|预测 − 专家|（动作单位）")
        axes[1].set_ylabel("累计比例")
        axes[1].set_title(f"|残差| 的累积分布：一半在 {p50:.3f} 内，95% 在 {p95:.3f} 内\n"
                          f"σ {resid.std():.4f}、均值 {resid.mean():+.4f}")
        axes[1].grid(alpha=0.3)
        stats["bc_mae"] = mae
        stats["bc_sigma"] = float(resid.std())
    else:
        for ax in axes:
            ax.text(0.5, 0.5, "缺少 BC 权重或演示数据", ha="center", va="center")
            ax.set_axis_off()
    save_figure(fig, OUT_DIR / "stage7_bc.png")
    return stats


def check_figures() -> None:
    paths = [OUT_DIR / n for n in ("stage7_curves.png", "stage7_bc.png")]
    sizes = [p.stat().st_size if p.exists() else 0 for p in paths]
    check(
        "产物：两张图都已写出且非空",
        all(s > 2000 for s in sizes),
        "；".join(f"{p.name} {s // 1024} KB" for p, s in zip(paths, sizes)),
    )


# ==== 7. 主流程 ============================================================


def main() -> int:
    print("=" * C.LINE_WIDTH)
    print("阶段 7 验收：PPO 训练管线（VecEnv / 评测 / BC / 日志）")
    print("=" * C.LINE_WIDTH)

    check_vec_env()
    check_evaluate()
    check_imitation()
    check_health_and_checkpoint()
    check_throughput()
    stats = make_figures()
    check_figures()

    n_fail = 0
    for label, name, ok, detail in RESULTS:
        tag = "[PASS]" if ok else "[FAIL]"
        if not ok:
            n_fail += 1
        print(f"{tag} {name}：{detail}")

    lines = ["阶段 7 验收报告", "=" * 40, f"总计 {len(RESULTS)} 项，失败 {n_fail} 项", ""]
    for label, name, ok, detail in RESULTS:
        lines.append(f"{'[PASS]' if ok else '[FAIL]'} {label} {name}")
        lines.append(f"    {detail}")
    if stats:
        lines.append("")
        lines.append("BC 残差：" + "、".join(f"{k}={v:.4f}" for k, v in stats.items()))
    report = OUT_DIR / "stage7_report.txt"
    report.write_text("\n".join(lines), encoding="utf-8")
    print("-" * C.LINE_WIDTH)
    print(f"报告写入 {report}")
    print(f"总计 {len(RESULTS)} 项，失败 {n_fail} 项")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
