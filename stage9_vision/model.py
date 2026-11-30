"""
阶段 9 · 分割模型：一个 10 万参数的小 U-Net，够用就好。

为什么不直接上 ResNet/DeepLab
-----------------------------
输入是 96×96 的俯视彩图，一共 5 个类、颜色分布也不算复杂。参数量从 10 万加到
2500 万，IoU 大概从 0.85 涨到 0.90，但推理从 6 ms 变成 60 ms —— 对「10 Hz 闭环、
每拍还有 135 条 DWA 轨迹要算」的机器人来说，这 6% 的 IoU 买不起。

网络结构（两下两上，带跳连）::

    rgb 96×96×3
      ├─ conv3×3(3→16) + BN + ReLU           ─┐ 96×96×16
      ├─ conv3×3(16→32, stride 2) + BN + ReLU ─┘ 48×48×32
      ├─ conv3×3(32→32) + BN + ReLU              48×48×32
      ├─ conv3×3(32→64, stride 2) + BN + ReLU     24×24×64
      ├─ conv3×3(64→64) + BN + ReLU               24×24×64
      ├─ up(64→32) ⊕ 跳连(48×48×32) → conv3×3      48×48×32
      ├─ up(32→16) ⊕ 跳连(96×96×16) → conv3×3      96×96×16
      └─ conv1×1(16→5)                           96×96×5 logits

跳连是这个网络能「保住细窄的行人」的关键：行人往往只有 2–3 像素宽，
下采样两次之后只剩 1 个像素，没有跳连就只能靠记忆糊上去。

:class:`SegNet` 的 ``forward`` 吃 ``(N, 3, 96, 96)`` 的 float 张量（0–255 或不归一化都行，
内部只做 ``/255``），返回 ``(N, 5, 96, 96)`` 的 logits。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from stage0_env.config import BEV_PX, SEM_CLASSES

#: 权重默认位置（``.gitignore`` 忽略 ``outputs/`` 下的二进制，但这份 400 KB 的权重
#: 需要跟着仓库走才能「clone 下来直接 verify」，所以单独放 ``stage9_vision/weights/``）。
WEIGHTS_PATH = Path(__file__).resolve().parent / "weights" / "sem_seg.pt"


def _torch():
    """延迟 import torch。

    阶段 0–8 的验收完全不碰 torch；把 import 放进函数，``python -m stage9_vision.verify_stage9``
    在没装 torch 的机器上也能先跑完「数据/几何」那几项再报一条清楚的缺失信息。
    """
    import torch
    from torch import nn

    return torch, nn


def build_model(*, ch: int = 16, n_classes: int = SEM_CLASSES):
    """构造分割网络（返回 ``torch.nn.Module``）。"""
    torch, nn = _torch()

    class _Up(nn.Module):
        def __init__(self, cin: int, cout: int):
            super().__init__()
            self.up = nn.ConvTranspose2d(cin, cout, kernel_size=2, stride=2)
            self.conv = nn.Sequential(
                nn.Conv2d(cout * 2, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
            )

        def forward(self, x, skip):
            x = self.up(x)
            if x.shape[-2:] != skip.shape[-2:]:
                x = torch.nn.functional.interpolate(x, size=skip.shape[-2:], mode="nearest")
            return self.conv(torch.cat([x, skip], dim=1))

    class SegNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc1 = nn.Sequential(
                nn.Conv2d(3, ch, 3, padding=1, bias=False),
                nn.BatchNorm2d(ch),
                nn.ReLU(inplace=True),
            )
            self.enc2 = nn.Sequential(
                nn.Conv2d(ch, ch * 2, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(ch * 2),
                nn.ReLU(inplace=True),
                nn.Conv2d(ch * 2, ch * 2, 3, padding=1, bias=False),
                nn.BatchNorm2d(ch * 2),
                nn.ReLU(inplace=True),
            )
            self.enc3 = nn.Sequential(
                nn.Conv2d(ch * 2, ch * 4, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(ch * 4),
                nn.ReLU(inplace=True),
                nn.Conv2d(ch * 4, ch * 4, 3, padding=1, bias=False),
                nn.BatchNorm2d(ch * 4),
                nn.ReLU(inplace=True),
            )
            self.up1 = _Up(ch * 4, ch * 2)
            self.up2 = _Up(ch * 2, ch)
            self.head = nn.Conv2d(ch, n_classes, 1)

        def forward(self, x):
            x = x.float() / 255.0 if x.dtype != torch.float32 or x.max() > 1.5 else x
            e1 = self.enc1(x)
            e2 = self.enc2(e1)
            e3 = self.enc3(e2)
            return self.head(self.up2(self.up1(e3, e2), e1))

    return SegNet()


def count_parameters(model) -> int:
    """可训练参数量。"""
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def to_tensor(rgb: np.ndarray):
    """``(N,96,96,3) uint8`` → ``(N,3,96,96) float32`` 张量（保持 0–255，forward 里除）。"""
    torch, _ = _torch()
    arr = np.asarray(rgb)
    if arr.ndim == 3:
        arr = arr[None]
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(0, 3, 1, 2))).float()


def predict(model, rgb: np.ndarray, *, batch: int = 32) -> np.ndarray:
    """整批预测，返回 ``(N, 96, 96) uint8`` 的类别图（``argmax``）。"""
    torch, _ = _torch()
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(rgb), batch):
            logits = model(to_tensor(rgb[i : i + batch]))
            out.append(logits.argmax(dim=1).to(torch.uint8).numpy())
    return np.concatenate(out, axis=0)


def predict_proba(model, rgb: np.ndarray, *, batch: int = 32) -> np.ndarray:
    """整批预测，返回 ``(N, 5, 96, 96) float32`` 的 softmax 概率。"""
    torch, _ = _torch()
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(rgb), batch):
            out.append(torch.softmax(model(to_tensor(rgb[i : i + batch])), dim=1).numpy())
    return np.concatenate(out, axis=0)


def save_weights(model, path: str | Path = WEIGHTS_PATH) -> Path:
    """存 ``state_dict``（只有权重，不带优化器状态，约 400 KB）。"""
    torch, _ = _torch()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    return path


def load_weights(path: str | Path = WEIGHTS_PATH, *, ch: int = 16):
    """读权重（结构必须与 :func:`build_model` 一致）。"""
    torch, _ = _torch()
    model = build_model(ch=ch)
    state = torch.load(Path(path), map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


# ==== 指标 ====


def confusion(pred: np.ndarray, target: np.ndarray, n_classes: int = SEM_CLASSES) -> np.ndarray:
    """混淆矩阵 ``C[i, j]`` = 真值为 i、预测为 j 的像素数。"""
    idx = target.reshape(-1).astype(np.int64) * n_classes + pred.reshape(-1).astype(np.int64)
    return np.bincount(idx, minlength=n_classes * n_classes).reshape(n_classes, n_classes)


def iou_per_class(conf: np.ndarray) -> np.ndarray:
    """每类 IoU：``diag / (行和 + 列和 − diag)``；该类一次没出现则返回 ``nan``。"""
    diag = np.diag(conf).astype(np.float64)
    denom = conf.sum(axis=0) + conf.sum(axis=1) - diag
    out = np.full(conf.shape[0], np.nan)
    ok = denom > 0
    out[ok] = diag[ok] / denom[ok]
    return out


def mean_iou(conf: np.ndarray, *, ignore: tuple[int, ...] = ()) -> float:
    """所有出现过的类的平均 IoU（``ignore`` 里的类不算）。"""
    ious = iou_per_class(conf)
    keep = [k for k in range(len(ious)) if not np.isnan(ious[k]) and k not in ignore]
    return float(np.mean([ious[k] for k in keep])) if keep else float("nan")


def pixel_accuracy(conf: np.ndarray) -> float:
    """总体像素准确率 —— 只作为对照，别拿它当主指标（空像素占 80%+）。"""
    return float(np.diag(conf).sum() / max(1, conf.sum()))


def describe_confusion(conf: np.ndarray, names: tuple[str, ...] = ("空", "墙", "家具", "行人", "目标")) -> str:
    """多行文本：每类的 IoU/召回/精确率。"""
    ious = iou_per_class(conf)
    rows = []
    for k, nm in enumerate(names):
        tp = conf[k, k]
        rec = tp / max(1, conf[k].sum())
        prec = tp / max(1, conf[:, k].sum())
        iou = ious[k]
        rows.append(
            f"  {nm:<4} IoU {iou:6.3f}  召回 {rec:6.3f}  精确 {prec:6.3f}  真值像素 {conf[k].sum():>6d}"
        )
    return "\n".join(rows)


__all__ = [
    "BEV_PX",
    "WEIGHTS_PATH",
    "build_model",
    "confusion",
    "count_parameters",
    "describe_confusion",
    "iou_per_class",
    "load_weights",
    "mean_iou",
    "pixel_accuracy",
    "predict",
    "predict_proba",
    "save_weights",
    "to_tensor",
]
