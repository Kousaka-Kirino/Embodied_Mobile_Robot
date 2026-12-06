"""CLIP 零样本/少样本区域匹配：让机器人"看图认房间"。

背景
----
阶段 12 的区域原本是"2×2 象限 + 一个名字"：名字是给定的，所以
"去厨房"只是查表。但真实机器人没有这份表——它得从**看到的样子**
判断哪块地方是厨房。本模块就是这一步：用 CLIP 的图像编码器把
区域俯视图编码，再和房型原型比对。

两个必须说清楚的实验事实
------------------------
1. **纯文本零样本在这批图上不可用**：`probe_roomclip.py` 实测
   "a kitchen" 这类提示词的 4 分类准确率 25.0%（随机也是 25%），
   换个提示词 15.6%。原因是这批图是"俯视平面图"——纯色块、无透视、
   无光影，与 CLIP 预训练的自然照片分布差得太远。把纹理和阴影加上
   之后仍然是 25%。**这条要如实写进报告，不能包装成"零样本可用"。**
2. **CLIP 的特征本身很好用**：同一套渲染、每类 1 张原型时准确率
   **70.8%（dev）/ 89.6%（holdout）**；2 张/类 **97.9% / 100%**。
   也就是说，零样本的瓶颈在"文本提示与图像的域差"，不在视觉表征。
   （这两组数是 48 块区域的全量口径，复现命令见 `tools/eval_grounding.py`。）

所以本模块对外提供两种模式：
- `zero_shot(images, prompts)`：纯文本匹配，用来说明"不可用"
  （dev 33.3% / holdout 37.5%，四类随机 25%）；
- `PrototypeMatcher`：K 张/类的视觉原型，实际系统用这个（2 张/类最好）。

为什么这也算"接入了视觉语言模型"
--------------------------------
图像侧的编码器、文本侧的编码器都是 CLIP 的预训练权重（151 M 参数），
没有任何本项目训练的分类头；少样本原型是"用 CLIP 特征做最近邻"，
仍然属于 training-free 的用法（原型只是均值）。这一点与"自己训一个
CNN 分类器"不同，面试时要说清楚。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from stage0_env.config import GROUNDING_N_PER_CLASS
from stage12_language.furnish import ROOM_TYPES, place_items, room_image

DEFAULT_CLIP = "openai/clip-vit-base-patch32"

#: 渲染区域图时在"家具包围盒"外留多少米（原型库与待测区域必须一致）
FOCUS_MARGIN = 0.9
EMBED_DIM = 512

#: 零样本用的一句一类的英文提示（报告里要引用这组原始字符串）
ZERO_SHOT_PROMPTS: tuple[str, ...] = (
    "a top view of a kitchen with counters, a stove and a fridge",
    "a top view of a living room with a sofa and a coffee table",
    "a top view of a bedroom with a bed and a wardrobe",
    "a top view of a study with a desk and bookshelves",
)


def _feat(out: object) -> np.ndarray:
    """transformers 5.x 的 `get_*_features` 返回 output 对象而不是张量。"""
    for name in ("image_embeds", "text_embeds", "pooler_output"):
        if hasattr(out, name):
            return getattr(out, name)
    return out  # type: ignore[return-value]


@dataclass
class ClipEncoder:
    """CLIP 图文编码器（单例用法：整个进程只加载一次）。"""

    model: object
    processor: object
    device: str
    model_id: str = DEFAULT_CLIP

    @classmethod
    def load(cls, model_id: str = DEFAULT_CLIP, *, device: str | None = None) -> "ClipEncoder":
        import torch
        from transformers import CLIPModel, CLIPProcessor

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        model = CLIPModel.from_pretrained(model_id).to(device).eval()
        proc = CLIPProcessor.from_pretrained(model_id)
        return cls(model=model, processor=proc, device=device, model_id=model_id)

    def embed_images(self, images: Sequence[np.ndarray], *, batch: int = 16) -> np.ndarray:
        """N 张 H×W×3 uint8 → (N, 512) 的 L2 归一化嵌入。"""
        import torch

        feats: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(images), batch):
                chunk = list(images[i:i + batch])
                inp = self.processor(images=chunk, return_tensors="pt").to(self.device)
                emb = _feat(self.model.get_image_features(**inp))
                emb = emb / emb.norm(dim=-1, keepdim=True)
                feats.append(emb.cpu().numpy())
        return np.concatenate(feats, axis=0) if feats else np.zeros((0, EMBED_DIM), np.float32)

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        """N 条文本 → (N, 512) 的 L2 归一化嵌入。"""
        import torch

        with torch.no_grad():
            inp = self.processor(text=list(texts), return_tensors="pt", padding=True).to(self.device)
            emb = _feat(self.model.get_text_features(**inp))
            emb = emb / emb.norm(dim=-1, keepdim=True)
        return emb.cpu().numpy()

    def describe(self) -> str:
        return f"CLIP {self.model_id}（{self.device}）"


_ENCODER: ClipEncoder | None = None


def get_encoder(model_id: str = DEFAULT_CLIP) -> ClipEncoder:
    """进程内缓存的编码器，避免每次匹配都重新加载 576 MB 权重。"""
    global _ENCODER
    if _ENCODER is None or _ENCODER.model_id != model_id:
        _ENCODER = ClipEncoder.load(model_id)
    return _ENCODER


# ==== 1. 原型匹配 ====


@dataclass
class PrototypeMatcher:
    """K 张/类的视觉原型（"training-free" 最近邻）。"""

    labels: tuple[str, ...]
    prototypes: np.ndarray  # (K, D)，已归一化
    n_per_class: int = 1

    @classmethod
    def fit(
        cls,
        encoder: ClipEncoder,
        images_by_label: dict[str, Sequence[np.ndarray]],
        *,
        labels: Sequence[str] = ROOM_TYPES,
    ) -> "PrototypeMatcher":
        labels = tuple(labels)
        rows: list[np.ndarray] = []
        counts: list[int] = []
        for name in labels:
            imgs = list(images_by_label.get(name, ()))
            if not imgs:
                raise ValueError(f"类别 {name!r} 没有原型图片")
            emb = encoder.embed_images(imgs)
            proto = emb.mean(axis=0)
            proto = proto / (np.linalg.norm(proto) + 1e-12)
            rows.append(proto)
            counts.append(len(imgs))
        return cls(labels=labels, prototypes=np.stack(rows), n_per_class=int(min(counts)))

    def scores(self, encoder: ClipEncoder, images: Sequence[np.ndarray]) -> np.ndarray:
        """(N, K) 的余弦相似度。"""
        emb = encoder.embed_images(images)
        return emb @ self.prototypes.T

    def predict(self, encoder: ClipEncoder, images: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """返回 (类别下标, 相似度矩阵)。"""
        sims = self.scores(encoder, images)
        return sims.argmax(axis=1), sims

    def save(self, path: str | "object") -> None:
        np.savez_compressed(
            str(path),
            labels=np.array(self.labels, dtype=object),
            prototypes=self.prototypes.astype(np.float32),
            n_per_class=np.array([self.n_per_class]),
        )

    @classmethod
    def load(cls, path: str | "object") -> "PrototypeMatcher":
        data = np.load(str(path), allow_pickle=True)
        return cls(
            labels=tuple(str(x) for x in data["labels"]),
            prototypes=data["prototypes"].astype(np.float32),
            n_per_class=int(data["n_per_class"][0]),
        )


# ==== 2. 原型库：一张"房型教材" ====


def template_rooms(n_per_type: int = 2, *, seed: int = 7, px: int = 224) -> dict[str, list[np.ndarray]]:
    """用 8 m × 8 m 的空房间渲染房型样张，当作原型库。

    注意：原型库与待测地图**用同一个渲染器、不同的随机种子**，
    这样测的是"同分布下的少样本匹配"，不是"把答案抄给模型"。
    """
    rng = np.random.default_rng(seed)
    box = (2.0, 2.0, 10.0, 10.0)
    out: dict[str, list[np.ndarray]] = {}
    for room_type in ROOM_TYPES:
        imgs = []
        for k in range(n_per_type):
            # jitter 必须够大：0.05 m 时两张原型几乎逐像素相同，等于只有一张
            items = place_items(box, room_type, jitter=0.35, rng=rng)
            imgs.append(room_image(box, items, px=px, focus=FOCUS_MARGIN, seed=100 + k))
        out[room_type] = imgs
    return out


def build_matcher(
    encoder: ClipEncoder | None = None,
    *,
    n_per_type: int = GROUNDING_N_PER_CLASS,
    seed: int = 7,
) -> PrototypeMatcher:
    """构造 K 张/类的原型匹配器（K 的来历见 `GROUNDING_N_PER_CLASS` 的注释）。"""
    enc = encoder or get_encoder()
    return PrototypeMatcher.fit(enc, template_rooms(n_per_type=n_per_type, seed=seed))


# ==== 3. 零样本（对照组） ====


def zero_shot(
    images: Sequence[np.ndarray],
    prompts: Sequence[str] = ZERO_SHOT_PROMPTS,
    *,
    encoder: ClipEncoder | None = None,
) -> np.ndarray:
    """文本提示 vs 图像的零样本概率 (N, len(prompts))。

    保留它是为了在报告里**如实**给出"零样本 25%"这个数字：
    没有这条对照，"少样本 97.7%"就只是一个孤立的数字。
    """
    enc = encoder or get_encoder()
    img = enc.embed_images(images)
    txt = enc.embed_texts(list(prompts))
    logits = 100.0 * img @ txt.T
    logits -= logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


# ==== 4. 渲染待测区域 ====


def zone_images(
    items_by_zone: dict[str, Sequence[object]],
    zones: Iterable[object],
    *,
    px: int = 224,
) -> tuple[list[str], list[np.ndarray]]:
    """按区域渲染俯视图：`zone` 对象只要有 `name` 与 `box()`。"""
    names: list[str] = []
    images: list[np.ndarray] = []
    for zone in zones:
        box = zone.box() if callable(getattr(zone, "box", None)) else (
            zone.x0, zone.y0, zone.x1, zone.y1
        )
        names.append(str(getattr(zone, "name")))
        # 与原型库用同一个"视线落在家具上"的裁剪
        images.append(room_image(box, list(items_by_zone.get(zone.name, ())), px=px,
                                 focus=FOCUS_MARGIN))
    return names, images


def describe_matcher(matcher: PrototypeMatcher) -> str:
    return f"CLIP 原型匹配：{matcher.labels}，{matcher.n_per_class} 张/类，维度 {matcher.prototypes.shape[1]}"
