"""
行为克隆：先用 DWA 教一个「会走」的网，再让 PPO 接着练
=========================================================

为什么需要这一步
----------------
纯 PPO 在这个环境里学得很慢：阶段 7 的第 1–4 轮训练里，策略最常掉进的
局部最优是「原地转圈」——转圈不位移、不撞墙，4–60 s 后以 timeout/stuck
收场，期望回报比「冒险前进然后撞墙（−10）」还高一点。第 4 轮加到 120 万
步，easy 图上的成功率也只有 25–40%（20 张测试图实测），离计划书的 90%
还差得远。

样本效率差的根因不是超参数，而是**探索**：从随机初始化出发，PPO 要在
123 维观测里自己发现「朝目标走、贴着墙拐弯」这一整套动作序列，而每次
撞墙只给一个 −10 的稀疏信号。人类工程师早就知道答案了——阶段 5 的 DWA
在同样的地图上 12/12 到达。那就先让它教：

1. 用 DWA 跑 6 万步，把 ``(观测, 动作)`` 存下来（本文件的
   :func:`collect_demonstrations`）；
2. 监督学习一个 123→128→128→2 的小 MLP 去模仿（:func:`train_bc`）；
3. 把权重灌进 SB3 的 PPO 策略网络（:func:`warm_start_ppo`），再让 PPO
   用 1/10 的学习率接着练 —— 此时它已经「会走」，只需要在奖励上微调。

这不是作弊：DWA 是本项目自己写的基线，用基线做示范是机器人领域很常见的
做法（DAgger、行为克隆 + 微调）。真正要回答的问题仍然是「RL 学到的东西
和 DWA 差在哪」，只是把起点从「随机」换成了「会走」。

一个必须说清的前提
------------------
DWA 的动作是确定性的、带全局 A* 路径的；把它蒸馏成一个**只看 123 维观测**
的 MLP，必然有信息损失（观测里没有全局路径）。所以行为克隆的上限不是
100%，而是「这套观测能表达多少」。实测：6 万步示范、30 epoch 之后，
BC 策略在 20 张 easy 图上的成功率与 DWA 的差距，就是「观测不够」的那部分。

跑法::

    python -m stage7_ppo.imitation --collect --steps 60000
    python -m stage7_ppo.imitation --train --epochs 30
    python -m stage7_ppo.imitation --evaluate --n 20
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from stage0_env.config import (
    ACTION_DIM,
    DIFFICULTIES,
    OBS_DIM,
    TRAIN_SEED,
    V_MAX,
    W_MAX,
)

if TYPE_CHECKING:  # pragma: no cover
    import torch

ROOT = Path(__file__).resolve().parents[1]
DEMO_PATH = ROOT / "runs" / "bc_demos.npz"
BC_PATH = ROOT / "models" / "bc_policy.pt"
REPORT_PATH = ROOT / "runs" / "bc_report.json"

BC_HIDDEN = (128, 128)
BC_STEPS = 60_000
BC_EPOCHS = 30
BC_BATCH = 256
BC_LR = 1e-3
BC_VAL_FRACTION = 0.1


# ==== 1. 采示范 ============================================================


def collect_demonstrations(
    steps: int = BC_STEPS,
    *,
    difficulty: str = "easy",
    seed: int = TRAIN_SEED,
    verbose: bool = True,
) -> dict[str, Any]:
    """用 DWA 在训练种子上跑，收集 ``(obs, action)``。返回统计信息。"""
    from stage6_env.emr_env import EMREnv
    from stage8_dynamic.policies import DwaPolicy

    if difficulty not in DIFFICULTIES:
        raise ValueError(f"未知难度 {difficulty!r}，可选 {sorted(DIFFICULTIES)}")

    rng = np.random.default_rng(seed)
    env = EMREnv(difficulty=difficulty, split="train", noise=True)
    obs, _ = env.reset(seed=int(rng.integers(0, 2**31 - 1)))
    policy = DwaPolicy(env)

    obs_buf = np.zeros((steps, OBS_DIM), dtype=np.float32)
    act_buf = np.zeros((steps, ACTION_DIM), dtype=np.float32)
    n = 0
    episodes = 0
    reached = 0
    t0 = time.perf_counter()
    while n < steps:
        action = policy(obs)
        obs_buf[n] = obs
        act_buf[n] = action
        n += 1
        obs, _r, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            episodes += 1
            reached += int(info.get("outcome") == "reached")
            obs, _ = env.reset(seed=int(rng.integers(0, 2**31 - 1)))
            policy = DwaPolicy(env)
        if verbose and n % 10_000 == 0:
            print(f"  已采集 {n:>6d} 步（{time.perf_counter() - t0:5.1f} s）", flush=True)

    wall = time.perf_counter() - t0
    env.close()

    DEMO_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DEMO_PATH, obs=obs_buf, act=act_buf)

    info = {
        "steps": int(n),
        "episodes": int(episodes),
        "reached": int(reached),
        "reach_rate": float(reached / max(episodes, 1)),
        "wall_s": round(wall, 2),
        "steps_per_s": round(n / max(wall, 1e-9), 1),
        "difficulty": difficulty,
        "path": str(DEMO_PATH.relative_to(ROOT)),
    }
    if verbose:
        print(
            f"  采集完成：{n} 步 / {episodes} 个回合 / DWA 到达 {reached} 次"
            f"（{info['reach_rate'] * 100:.0f}%），{info['steps_per_s']} 步/秒"
        )
        print(f"  写入 {DEMO_PATH}")
    return info


# ==== 2. 训 BC =============================================================


def _torch():
    import torch

    return torch


def build_bc_net(*, hidden: tuple[int, ...] = BC_HIDDEN) -> "torch.nn.Module":
    """123 → 128 → 128 → 2 的 MLP，结构与 SB3 ``net_arch=[128,128]`` 一致。"""
    torch = _torch()

    layers: list[torch.nn.Module] = []
    last = OBS_DIM
    for h in hidden:
        layers += [torch.nn.Linear(last, h), torch.nn.Tanh()]
        last = h
    layers += [torch.nn.Linear(last, ACTION_DIM), torch.nn.Tanh()]
    return torch.nn.Sequential(*layers)


def train_bc(
    *,
    epochs: int = BC_EPOCHS,
    batch: int = BC_BATCH,
    lr: float = BC_LR,
    demo_path: Path = DEMO_PATH,
    out: Path = BC_PATH,
    seed: int = 0,
    verbose: bool = True,
) -> dict[str, Any]:
    """监督学习：最小化 ``MSE(net(obs), DWA 动作)``。返回训练指标。"""
    torch = _torch()
    torch.manual_seed(seed)

    if not demo_path.exists():
        raise FileNotFoundError(f"找不到示范数据 {demo_path}，先跑 --collect")
    data = np.load(demo_path)
    obs = np.asarray(data["obs"], dtype=np.float32)
    act = np.asarray(data["act"], dtype=np.float32)

    n = len(obs)
    n_val = max(1, int(n * BC_VAL_FRACTION))
    idx = np.random.default_rng(seed).permutation(n)
    tr, va = idx[n_val:], idx[:n_val]

    net = build_bc_net()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    loss_fn = torch.nn.MSELoss()

    x_tr = torch.from_numpy(obs[tr])
    y_tr = torch.from_numpy(act[tr])
    x_va = torch.from_numpy(obs[va])
    y_va = torch.from_numpy(act[va])

    t0 = time.perf_counter()
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(x_tr))
        total = 0.0
        for i in range(0, len(x_tr), batch):
            sel = perm[i : i + batch]
            pred = net(x_tr[sel])
            loss = loss_fn(pred, y_tr[sel])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss) * len(sel)
        sched.step()
        if verbose and (ep + 1) % 5 == 0:
            net.eval()
            with torch.no_grad():
                va_loss = float(loss_fn(net(x_va), y_va))
            print(f"  epoch {ep + 1:>3d}/{epochs}  train {total / len(x_tr):.6f}  val {va_loss:.6f}", flush=True)

    net.eval()
    with torch.no_grad():
        pred = net(x_va).numpy()
    mae = np.abs(pred - act[va]).mean(axis=0)
    wall = time.perf_counter() - t0

    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "hidden": list(BC_HIDDEN)}, out)

    report = {
        "demos": int(n),
        "epochs": int(epochs),
        "batch": int(batch),
        "lr": float(lr),
        "val_mse": float(np.mean((pred - act[va]) ** 2)),
        "val_mae_v": float(mae[0]),
        "val_mae_w": float(mae[1]),
        "wall_s": round(wall, 2),
        "params": int(sum(p.numel() for p in net.parameters())),
        "path": str(out.relative_to(ROOT)),
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if verbose:
        print(
            f"  训练完成：{report['params']} 参数，val MSE {report['val_mse']:.6f}，"
            f"动作误差 v {mae[0]:.4f} / ω {mae[1]:.4f}，{wall:.1f} s"
        )
        print(f"  写入 {out}")
    return report


# ==== 3. 推理 ==============================================================


class BCPolicy:
    """把 BC 网络包成 ``predict(obs) -> action``，可以直接喂给 ``evaluate``。"""

    def __init__(self, path: Path = BC_PATH, *, device: str = "cpu") -> None:
        torch = _torch()
        blob = torch.load(str(path), map_location=device, weights_only=False)
        self.net = build_bc_net(hidden=tuple(blob.get("hidden", BC_HIDDEN)))
        self.net.load_state_dict(blob["state_dict"])
        self.net.eval()
        self.device = device

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        return self.predict(obs)

    def predict(self, obs: np.ndarray, *, deterministic: bool = True) -> tuple[np.ndarray, None]:
        torch = _torch()
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(obs, dtype=np.float32)).unsqueeze(0)
            y = self.net(x).squeeze(0).numpy()
        return np.clip(y, -1.0, 1.0).astype(np.float32), None


# ==== 4. 把权重灌进 PPO ====================================================


def warm_start_ppo(model: Any, *, path: Path = BC_PATH, verbose: bool = True) -> dict[str, float]:
    """把 BC 的前两层灌进 ``policy.mlp_extractor.policy_net``，最后一层灌进 ``action_net``。

    SB3 的 ``net_arch=dict(pi=[128,128], vf=[128,128])`` 会造出

    - ``mlp_extractor.policy_net = Sequential(Linear(123,128), Tanh, Linear(128,128), Tanh)``
    - ``action_net = Linear(128, 2)``

    正好对应 BC 的 ``Linear(123,128),Tanh,Linear(128,128),Tanh,Linear(128,2),Tanh``。
    ``Tanh`` 没有参数，所以按顺序搬 Linear 即可；``action_net`` 的 bias 也搬。
    搬不进去时**不**静默跳过，而是抛错 —— 静默跳过会让「温启动」变成安慰剂。
    """
    torch = _torch()
    blob = torch.load(str(path), map_location="cpu", weights_only=False)
    # 容错两种存法：``train_bc`` 存的是 {"state_dict", "hidden"}；手工实验常直接存 state_dict。
    # 无论哪种，结构不对都要抛 RuntimeError（而不是 KeyError），否则调用方无法区分
    # 「文件坏了」和「网络结构改了」。
    if isinstance(blob, dict) and "state_dict" in blob:
        state, hidden = blob["state_dict"], tuple(blob.get("hidden", BC_HIDDEN))
    elif isinstance(blob, dict) and all(hasattr(v, "ndim") for v in blob.values()):
        state, hidden = blob, BC_HIDDEN
    else:
        raise RuntimeError(f"{path} 不是 BC 权重文件（既没有 state_dict，也不是纯参数字典）")
    bc = build_bc_net(hidden=hidden)
    try:
        bc.load_state_dict(state)
    except RuntimeError as exc:  # noqa: BLE001
        raise RuntimeError(f"{path} 的参数字典与 123→128→128→2 结构不匹配：{exc}") from exc
    bc_layers = [m for m in bc if isinstance(m, torch.nn.Linear)]

    policy = model.policy
    pi_net = policy.mlp_extractor.policy_net
    pi_layers = [m for m in pi_net if isinstance(m, torch.nn.Linear)]
    if len(pi_layers) != 2 or len(bc_layers) != 3:
        raise RuntimeError(
            f"结构不匹配：BC 有 {len(bc_layers)} 个 Linear、PPO policy_net 有 {len(pi_layers)} 个；"
            "检查 net_arch 是否仍是 dict(pi=[128,128], vf=[128,128])"
        )
    moved = 0
    with torch.no_grad():
        for src, dst in zip(bc_layers[:2], pi_layers):
            dst.weight.copy_(src.weight)
            dst.bias.copy_(src.bias)
            moved += 1
        policy.action_net.weight.copy_(bc_layers[2].weight)
        policy.action_net.bias.copy_(bc_layers[2].bias)
        # 动作分布的对数标准差保持 SB3 默认（≈ 0），由 PPO 自己学
    if verbose:
        print(f"  温启动完成：搬了 {moved} 层 policy_net + 1 层 action_net")
    return {"layers": float(moved)}


# ==== 5. CLI ===============================================================


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="DWA 示范 → 行为克隆 → PPO 温启动")
    ap.add_argument("--collect", action="store_true", help="采集 DWA 示范")
    ap.add_argument("--steps", type=int, default=BC_STEPS)
    ap.add_argument("--train", action="store_true", help="训练 BC 网络")
    ap.add_argument("--epochs", type=int, default=BC_EPOCHS)
    ap.add_argument("--evaluate", action="store_true", help="评测 BC 策略")
    ap.add_argument("--n", type=int, default=20, help="评测图数")
    ap.add_argument("--difficulty", default="easy")
    ap.add_argument("--seed", type=int, default=TRAIN_SEED)
    args = ap.parse_args(argv)

    if args.collect:
        collect_demonstrations(args.steps, difficulty=args.difficulty, seed=args.seed)
    if args.train:
        train_bc(epochs=args.epochs, seed=0)
    if args.evaluate:
        from stage7_ppo.evaluate import evaluate

        policy = BCPolicy()
        summary = evaluate(policy, n=args.n, difficulty=args.difficulty)
        print(summary.describe())
        print(
            f"  BC 策略：成功 {summary.success_rate * 100:.1f}%、"
            f"timeout {summary.rate('timeout') * 100:.1f}%、"
            f"stuck {summary.rate('stuck') * 100:.1f}%、"
            f"collision {summary.rate('collision') * 100:.1f}%、"
            f"SPL {summary.spl:.3f}、用时 {summary.mean_time:.1f} s"
        )
    if not (args.collect or args.train or args.evaluate):
        ap.print_help()
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
