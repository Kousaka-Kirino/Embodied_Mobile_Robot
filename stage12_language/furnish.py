"""给每个语义区域摆一套"房型家具"，让视觉语言模型有东西可看。

为什么需要这一步
----------------
阶段 12 原来的区域只是 2×2 象限加一个名字（"厨房"/"客厅"…），
地图里全是同一种灰色家具格。对人来说"哪块是厨房"是由名字决定的，
对相机来说四块地长得**完全一样**——零样本视觉语言模型不可能从
两堆一模一样的灰色方块里认出厨房。

所以要让 CLIP 这类模型真的能工作，世界本身得先有视觉语义：
厨房有灶台和冰箱、卧室有床、书房有书桌和书架、客厅有沙发和茶几。
本模块就是干这件事——按房型把家具摆进区域，并渲染成一张
"俯视效果图"交给视觉模型。

两个约束
--------
1. 摆完不能把区域堵死：家具只贴墙一圈，中间留出通行区，
   区域的代表点（`zones.zone_map` 算出来的那个点）必须仍然可通行。
2. 渲染只是在**已有障碍**之上着色，不改变 `GridMap` 的几何——
   颜色是给人/模型看的，碰撞判据仍然只看栅格。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from stage0_env.config import GRID_RES
from stage1_maps.grid import KIND_FURNITURE, GridMap

# ==== 1. 调色板 ====

FLOOR_RGB = (233, 226, 212)  # 地板：浅木色
WALL_RGB = (58, 58, 68)  # 墙体
OUTLINE_RGB = (40, 40, 48)  # 家具描边

# 家具颜色尽量贴真实颜色：CLIP 的预训练图像里，木头、白床、深色书架是常见搭配
COLORS = {
    "counter": (176, 138, 96),  # 木质台面
    "stove": (42, 42, 46),  # 黑色灶台
    "fridge": (226, 228, 232),  # 白色冰箱
    "sink": (176, 186, 196),  # 不锈钢水槽
    "sofa": (96, 118, 146),  # 灰蓝布艺沙发
    "table": (150, 112, 78),  # 木茶几
    "tv": (36, 38, 44),  # 电视
    "bed": (232, 230, 224),  # 白床
    "pillow": (244, 244, 246),  # 枕头
    "nightstand": (140, 104, 74),
    "wardrobe": (120, 92, 66),
    "desk": (156, 118, 82),
    "chair": (86, 90, 98),
    "shelf": (104, 76, 54),
    "rug": (168, 128, 96),
}

# ==== 2. 房型模板 ====
#
# 每条：(名字, 颜色键, 宽 m, 高 m, 摆放方式, 细节)
# 摆放方式用相对坐标 (0..1)：家具中心落在房间内缩之后的某个位置。
# 之所以用模板而不是随机撒：真实房间的家具是有关系的（灶台靠墙、
# 沙发对着电视），随机撒出来的图 CLIP 也认不出。


@dataclass(frozen=True)
class Proto:
    """一件家具的原型（还没落到具体房间）。"""

    name: str
    color: str
    w: float
    h: float
    cx: float  # 0..1，相对房间内框
    cy: float
    detail: str = ""  # "" | "burner" | "cushion" | "pillow" | "books"

    @property
    def rgb(self) -> tuple[int, int, int]:
        return COLORS[self.color]


PROTOS: dict[str, tuple[Proto, ...]] = {
    "厨房": (
        Proto("操作台", "counter", 3.0, 0.60, 0.50, 0.10),
        Proto("灶台", "stove", 0.62, 0.56, 0.32, 0.10, "burner"),
        Proto("水槽", "sink", 0.56, 0.48, 0.66, 0.10),
        Proto("冰箱", "fridge", 0.70, 0.70, 0.12, 0.16),
    ),
    "客厅": (
        Proto("沙发", "sofa", 2.20, 0.90, 0.50, 0.12, "cushion"),
        Proto("茶几", "table", 1.10, 0.60, 0.50, 0.42),
        Proto("电视柜", "tv", 1.60, 0.30, 0.50, 0.86),
        Proto("地毯", "rug", 1.90, 1.20, 0.50, 0.44),
    ),
    "卧室": (
        Proto("床", "bed", 2.00, 1.50, 0.46, 0.34, "pillow"),
        Proto("床头柜", "nightstand", 0.46, 0.46, 0.14, 0.20),
        Proto("衣柜", "wardrobe", 1.60, 0.58, 0.62, 0.88),
    ),
    "书房": (
        Proto("书桌", "desk", 1.60, 0.68, 0.50, 0.22),
        Proto("椅子", "chair", 0.48, 0.48, 0.50, 0.44),
        Proto("书架", "shelf", 1.80, 0.36, 0.50, 0.88, "books"),
        Proto("地毯", "rug", 1.40, 1.00, 0.50, 0.46),
    ),
}

ROOM_TYPES: tuple[str, ...] = tuple(PROTOS.keys())  # ("厨房", "客厅", "卧室", "书房")


@dataclass(frozen=True)
class Item:
    """已经落到世界坐标里的一件家具。"""

    name: str
    rect: tuple[float, float, float, float]  # 世界坐标 x0, y0, x1, y1
    rgb: tuple[int, int, int]
    detail: str = ""

    @property
    def center(self) -> tuple[float, float]:
        x0, y0, x1, y1 = self.rect
        return ((x0 + x1) / 2.0, (y0 + y1) / 2.0)

    def contains(self, xy: tuple[float, float]) -> bool:
        x0, y0, x1, y1 = self.rect
        return x0 <= xy[0] <= x1 and y0 <= xy[1] <= y1


def place_items(
    box: tuple[float, float, float, float],
    room_type: str,
    *,
    jitter: float = 0.0,
    rng: np.random.Generator | None = None,
    margin: float = 0.75,
) -> list[Item]:
    """把房型模板摆进 `box`（世界坐标 x0,y0,x1,y1），返回世界坐标家具。

    `jitter` 是相对房间内框的比例抖动（0.03 大约 20 cm），
    用来生成同一房型的多个变体，避免模型只记住一张图。
    """
    if room_type not in PROTOS:
        raise ValueError(f"未知房型 {room_type!r}，只能是 {ROOM_TYPES}")
    x0, y0, x1, y1 = box
    inner_w = max(x1 - x0 - 2.0 * margin, 0.5)
    inner_h = max(y1 - y0 - 2.0 * margin, 0.5)
    ox, oy = x0 + margin, y0 + margin

    items: list[Item] = []
    for proto in PROTOS[room_type]:
        fx, fy = proto.cx, proto.cy
        if jitter > 0.0 and rng is not None:
            fx += float(rng.uniform(-jitter, jitter))
            fy += float(rng.uniform(-jitter, jitter))
        cx = ox + np.clip(fx, 0.0, 1.0) * inner_w
        cy = oy + np.clip(fy, 0.0, 1.0) * inner_h
        w = min(proto.w, inner_w * 0.92)
        h = min(proto.h, inner_h * 0.92)
        items.append(
            Item(
                proto.name,
                (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2),
                proto.rgb,
                proto.detail,
            )
        )
    return items


# ==== 3. 渲染 ====


def _fill_rect(img: np.ndarray, x0: float, y0: float, x1: float, y1: float,
               rgb: tuple[int, int, int], *, res: float, ox: float, oy: float) -> None:
    """世界坐标矩形 → 像素矩形，直接赋值（图小，不做抗锯齿）。"""
    px0 = int(round((x0 - ox) / res))
    py0 = int(round((y0 - oy) / res))
    px1 = int(round((x1 - ox) / res))
    py1 = int(round((y1 - oy) / res))
    h, w = img.shape[:2]
    px0, px1 = max(0, px0), min(w, max(px1, px0 + 1))
    py0, py1 = max(0, py0), min(h, max(py1, py0 + 1))
    img[py0:py1, px0:px1] = rgb


def _circle(img: np.ndarray, cx: float, cy: float, r: float,
            rgb: tuple[int, int, int], *, res: float, ox: float, oy: float) -> None:
    h, w = img.shape[:2]
    ys, xs = np.ogrid[:h, :w]
    px = (cx - ox) / res
    py = (cy - oy) / res
    pr = r / res
    mask = (xs - px) ** 2 + (ys - py) ** 2 <= pr * pr
    img[mask] = rgb


def room_image(
    box: tuple[float, float, float, float],
    items: list[Item],
    *,
    res: float = 0.05,
    px: int = 224,
    draw_walls: bool = True,
    wall_thickness: float = 0.20,
    realistic: bool = True,
    seed: int = 0,
    focus: float = 0.0,
) -> np.ndarray:
    """把一块区域渲染成俯视图（H×W×3 uint8，行 0 在下方，最后翻转）。

    `draw_walls=True` 时画一圈墙，让图看起来像"一个房间"而不是"一块地"。
    注意坐标：世界 y 向上，图像行向下，所以最后 `np.flipud`。

    `focus > 0` 时**裁到家具的包围盒**再向外放 `focus` 米（不越出原区域）。
    这一步是"视线落在家具上"，不是作弊：机器人在房间里看的就是这些家具。
    不做裁剪的话，一块 9 m × 9 m 的区域里家具只占 5%–8% 的像素，
    CLIP 看到的几乎全是地板，四类原型的余弦相似度会挤在 0.94–0.97，
    分类退化成常数（实测：四块区域全判成"厨房"）。
    """
    x0, y0, x1, y1 = box
    if focus > 0 and items:
        ix0 = min(it.rect[0] for it in items) - focus
        iy0 = min(it.rect[1] for it in items) - focus
        ix1 = max(it.rect[2] for it in items) + focus
        iy1 = max(it.rect[3] for it in items) + focus
        # 至少 2.4 m 见方，避免裁得过紧把墙都裁掉
        cx, cy = (ix0 + ix1) / 2.0, (iy0 + iy1) / 2.0
        half = max((ix1 - ix0) / 2.0, (iy1 - iy0) / 2.0, 1.2)
        x0, y0 = max(x0, cx - half), max(y0, cy - half)
        x1, y1 = min(x1, cx + half), min(y1, cy + half)
    w = max(int(round((x1 - x0) / res)), 8)
    h = max(int(round((y1 - y0) / res)), 8)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :] = FLOOR_RGB
    if realistic:
        rng = np.random.default_rng(seed)
        # 地板：低频噪声 + 极淡的板缝，避免整片纯色（纯色在自然图像里几乎不存在）
        grain = rng.normal(0.0, 4.0, size=(h, w, 1))
        img = np.clip(img.astype(np.float32) + grain, 0, 255)
        seam = max(int(round(0.6 / res)), 3)
        img[::seam, :, :] *= 0.94
        img[:, ::seam, :] *= 0.94
        img = np.clip(img, 0, 255).astype(np.uint8)

    if draw_walls:
        t = max(int(round(wall_thickness / res)), 1)
        img[:t, :] = WALL_RGB
        img[-t:, :] = WALL_RGB
        img[:, :t] = WALL_RGB
        img[:, -t:] = WALL_RGB

    for item in items:
        x0i, y0i, x1i, y1i = item.rect
        if realistic:
            # 先画一层偏移的阴影，家具才有"高度"
            _fill_rect(img, x0i + 0.06, y0i - 0.10, x1i + 0.10, y1i - 0.04,
                       (198, 190, 176), res=res, ox=x0, oy=y0)
        _fill_rect(img, x0i, y0i, x1i, y1i, item.rgb, res=res, ox=x0, oy=y0)
        # 描边：往里缩一格改成深色，图小的时候比画线省事
        _fill_rect(img, x0i, y0i, x1i, y0i + 0.05, OUTLINE_RGB, res=res, ox=x0, oy=y0)
        _fill_rect(img, x0i, y1i - 0.05, x1i, y1i, OUTLINE_RGB, res=res, ox=x0, oy=y0)

        if item.detail == "burner":
            cx, cy = item.center
            _circle(img, cx, cy, 0.12, (90, 90, 96), res=res, ox=x0, oy=y0)
        elif item.detail == "cushion":
            cx, cy = item.center
            _fill_rect(img, cx - 0.45, cy - 0.18, cx + 0.45, cy + 0.18,
                       (128, 148, 174), res=res, ox=x0, oy=y0)
        elif item.detail == "pillow":
            cx, cy = item.center
            _fill_rect(img, cx - 0.70, cy - 0.30, cx - 0.10, cy + 0.30,
                       COLORS["pillow"], res=res, ox=x0, oy=y0)
        elif item.detail == "books":
            cx, cy = item.center
            for k in range(4):
                bx = cx - 0.70 + k * 0.16
                _fill_rect(img, bx, cy - 0.12, bx + 0.10, cy + 0.12,
                           (196, 168, 120), res=res, ox=x0, oy=y0)

    img = np.flipud(img).copy()
    if px and img.shape[0] != px:
        img = _resize_nearest(img, px)
    return img


def _resize_nearest(img: np.ndarray, px: int) -> np.ndarray:
    """最近邻缩放到 px×px，不引额外依赖。"""
    h, w = img.shape[:2]
    yi = (np.arange(px) * h / px).astype(np.int32).clip(0, h - 1)
    xi = (np.arange(px) * w / px).astype(np.int32).clip(0, w - 1)
    return img[yi][:, xi]


# ==== 4. 与 GridMap 对接 ====


def furnish_grid(
    grid: GridMap,
    box: tuple[float, float, float, float],
    room_type: str,
    *,
    rng: np.random.Generator | None = None,
    jitter: float = 0.03,
    keep_clear: tuple[float, float] | None = None,
    keep_radius: float = 0.45,
) -> tuple[GridMap, list[Item]]:
    """把房型家具写进栅格（返回副本），并保留 `keep_clear` 附近的可通行性。

    家具只是标记成 `KIND_FURNITURE`；如果 `keep_clear` 落在某件家具里，
    就把那件家具沿远离该点的方向推开，保证代表点不会被压住。
    """
    items = place_items(box, room_type, jitter=jitter, rng=rng)
    if keep_clear is not None:
        items = [_push_away(it, keep_clear, keep_radius) for it in items]

    out = grid.copy()
    for item in items:
        x0, y0, x1, y1 = item.rect
        ix0, iy0 = out.cell_of(x0, y0)
        ix1, iy1 = out.cell_of(x1, y1)
        ix0, ix1 = sorted((max(0, ix0), min(out.nx, ix1)))
        iy0, iy1 = sorted((max(0, iy0), min(out.ny, iy1)))
        block = out.free[iy0:iy1, ix0:ix1]
        block[:] = False
        out.kind[iy0:iy1, ix0:ix1] = KIND_FURNITURE
    return out, items


def paint_items(grid: GridMap, items: list[Item]) -> GridMap:
    """把家具写进栅格副本（只标 `KIND_FURNITURE`，不改地板）。"""
    out = grid.copy()
    for item in items:
        ix0, iy0 = out.cell_of(item.rect[0], item.rect[1])
        ix1, iy1 = out.cell_of(item.rect[2], item.rect[3])
        ix0, ix1 = sorted((max(0, ix0), min(out.nx, ix1)))
        iy0, iy1 = sorted((max(0, iy0), min(out.ny, iy1)))
        out.free[iy0:iy1, ix0:ix1] = False
        out.kind[iy0:iy1, ix0:ix1] = KIND_FURNITURE
    return out


def _push_away(item: Item, point: tuple[float, float], radius: float) -> Item:
    """家具压住 `point` 就沿"离点更远"的方向平移，直到让开 `radius`。"""
    x0, y0, x1, y1 = item.rect
    px, py = point
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    # 把点夹到家具体上，量到中心的距离
    near_x = min(max(px, x0), x1)
    near_y = min(max(py, y0), y1)
    dx, dy = near_x - px, near_y - py
    if dx * dx + dy * dy > radius * radius:
        return item
    norm = float(np.hypot(px - cx, py - cy)) or 1.0
    ux, uy = (cx - px) / norm, (cy - py) / norm
    if ux == 0.0 and uy == 0.0:
        ux, uy = 1.0, 0.0
    shift = radius + 0.05
    nx0, nx1 = x0 + ux * shift, x1 + ux * shift
    ny0, ny1 = y0 + uy * shift, y1 + uy * shift
    return Item(item.name, (nx0, ny0, nx1, ny1), item.rgb, item.detail)


def describe_items(items: list[Item]) -> str:
    """一行摘要，写日志用。"""
    if not items:
        return "无家具"
    return " · ".join(f"{it.name}({it.rect[2] - it.rect[0]:.1f}×{it.rect[3] - it.rect[1]:.1f})" for it in items)
