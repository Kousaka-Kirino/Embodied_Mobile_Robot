"""
阶段 9 · 训练脚本：默认 20 个 epoch，CPU 上一分钟出头。

三个必须讲清楚的设计
--------------------
1. **类别权重**。空像素占 80% 以上，行人只有 1%–2%。不加权时模型会把所有像素
   都判成「空」，像素准确率 0.85 但行人类 IoU 是 0。这里用 ``w_k = (1/f_k)^0.5``
   再归一化到均值 1 —— 开方是为了不让「行人」压过「墙」（0.02 的倒数太凶）。
2. **度量用每类 IoU，不用准确率**。行人类 IoU ≥ 0.45 是验收线，而它在训练曲线上
   往往最后才涨起来；只看 loss 会以为模型没在学。
3. **验证集按地图分**。同一张地图换 8 个位姿，画面高度相关；按图像随机划分会
   让验证集里全是「训练时见过的墙」，IoU 虚高 10–20 个点。

跑法::

    python -m stage9_vision.train                # 默认 12 epoch
    python -m stage9_vision.train --epochs 3     # 冒烟
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from stage0_env.config import SEM_CLASSES
from stage9_vision.dataset import (
    CLASS_NAMES,
    OUT_DIR,
    build_samples,
    describe_dataset,
)
from stage9_vision.model import (
    WEIGHTS_PATH,
    build_model,
    confusion,
    count_parameters,
    describe_confusion,
    iou_per_class,
    mean_iou,
    pixel_accuracy,
    predict,
    save_weights,
)

#: 训练超参（写死在这里，别散落在 main 里）。
LR = 1e-3
BATCH = 32
WEIGHT_POWER = 0.5
WEIGHT_CLIP = 12.0


def class_weights(sem: np.ndarray) -> np.ndarray:
    """按像素频率的 ``−power`` 次方给类权重，再归一化到均值 1。"""
    counts = np.bincount(sem.reshape(-1).astype(np.int64), minlength=SEM_CLASSES).astype(np.float64)
    freq = np.maximum(counts, 1.0) / counts.sum()
    w = (1.0 / freq) ** WEIGHT_POWER
    w = np.minimum(w, WEIGHT_CLIP)
    return w / w.mean()


def _torch():
    import torch

    return torch


def train(
    *,
    epochs: int = 20,
    n_maps: int = 32,
    per_map: int = 10,
    seed: int = 0,
    out: str | Path = WEIGHTS_PATH,
    verbose: bool = True,
) -> dict:
    """造数据 → 训练 → 在验证集上算 IoU → 存权重。返回一份指标字典。"""
    torch = _torch()
    torch.manual_seed(seed)
    np.random.seed(seed)

    t0 = time.perf_counter()
    train_s = build_samples(range(n_maps), per_map=per_map, seed=seed + 11)
    val_s = build_samples(range(1000, 1008), per_map=per_map, seed=seed + 12)
    data_s = time.perf_counter() - t0

    x_tr = np.stack([s.rgb for s in train_s])
    y_tr = np.stack([s.sem for s in train_s])
    x_va = np.stack([s.rgb for s in val_s])
    y_va = np.stack([s.sem for s in val_s])

    w = class_weights(y_tr)
    wt = torch.tensor(w, dtype=torch.float32)

    model = build_model()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    lossf = torch.nn.CrossEntropyLoss(weight=wt)

    rng = np.random.default_rng(seed)
    n = len(x_tr)
    hist: list[dict] = []
    t_train = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(n)
        total = 0.0
        for i in range(0, n, BATCH):
            idx = order[i : i + BATCH]
            xb = torch.from_numpy(np.ascontiguousarray(x_tr[idx].transpose(0, 3, 1, 2))).float()
            yb = torch.from_numpy(np.ascontiguousarray(y_tr[idx])).long()
            # 左右镜像：语义不变（墙还是墙），是这一阶段唯一安全的几何增广。
            if rng.random() < 0.5:
                xb = torch.flip(xb, dims=[3])
                yb = torch.flip(yb, dims=[2])
            logits = model(xb)
            loss = lossf(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(idx)
        sched.step()

        pred = predict(model, x_va)
        conf = confusion(pred, y_va)
        ious = iou_per_class(conf)
        row = {
            "epoch": ep,
            "train_loss": total / n,
            "val_miou": mean_iou(conf),
            "val_acc": pixel_accuracy(conf),
            "iou": [None if np.isnan(v) else float(v) for v in ious],
        }
        hist.append(row)
        if verbose:
            print(
                f"[E{ep:02d}] loss {row['train_loss']:.4f}  val mIoU {row['val_miou']:.3f}  "
                f"acc {row['val_acc']:.3f}  行人 IoU {ious[3]:.3f}"
            )

    train_s_total = time.perf_counter() - t_train
    path = save_weights(model, out)
    # 报告要提交进仓库：权重路径写成相对项目根目录，否则会泄露本机目录结构。
    try:
        weights_rel = path.resolve().relative_to(Path(__file__).resolve().parents[1]).as_posix()
    except ValueError:
        weights_rel = path.as_posix()
    summary = {
        "epochs": epochs,
        "train_samples": int(n),
        "val_samples": int(len(x_va)),
        "params": count_parameters(model),
        "class_weights": [float(v) for v in w],
        "data_seconds": data_s,
        "train_seconds": train_s_total,
        "seconds_per_epoch": train_s_total / max(1, epochs),
        "weights": weights_rel,
        "weights_kb": path.stat().st_size / 1024,
        "history": hist,
        "final": hist[-1] if hist else None,
    }
    summary["train_desc"] = describe_dataset(train_s)
    summary["val_desc"] = describe_dataset(val_s)
    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "train_report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    """CLI：训练并打印一份能贴进 README 的报告。"""
    ap = argparse.ArgumentParser(description="阶段 9：训练 RGB→语义分割")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--maps", type=int, default=32)
    ap.add_argument("--per-map", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(WEIGHTS_PATH))
    args = ap.parse_args(argv)

    print("=" * 78)
    print("阶段 9 · 训练 RGB → 语义分割（自标注）")
    print("=" * 78)
    t0 = time.perf_counter()
    s = train(
        epochs=args.epochs,
        n_maps=args.maps,
        per_map=args.per_map,
        seed=args.seed,
        out=args.out,
    )
    wall = time.perf_counter() - t0
    print("-" * 78)
    print(f"训练集 {s['train_desc']}")
    print(f"验证集 {s['val_desc']}")
    print(f"参数量 {s['params']:,}  类权重 {[round(v, 2) for v in s['class_weights']]}")
    print(f"数据 {s['data_seconds']:.1f} s + 训练 {s['train_seconds']:.1f} s = {wall:.1f} s")
    print(f"权重 {s['weights']}（{s['weights_kb']:.0f} KB）")
    print("-" * 78)

    # 用最终模型重算一次混淆矩阵，打印每类细节（这是 README 里那张表的来源）。
    from stage9_vision.dataset import build_samples
    from stage9_vision.model import load_weights

    val_s = build_samples(range(1000, 1008), per_map=args.per_map, seed=args.seed + 12)
    m = load_weights(args.out)
    pred = predict(m, np.stack([v.rgb for v in val_s]))
    conf = confusion(pred, np.stack([v.sem for v in val_s]))
    print(describe_confusion(conf, CLASS_NAMES))
    print(f"总体像素准确率 {pixel_accuracy(conf):.3f}（别拿它当主指标：空像素占 85%）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
