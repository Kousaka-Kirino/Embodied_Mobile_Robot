"""把"语言指令 → 目标区域"接起来：规则/LLM 解析 + CLIP 看图找房间。

这里解决一个阶段 12 原来回避掉的问题：**区域名字是谁给的？**

原实现里 `zones.zone_map` 把地图切成 2×2，并直接命名为
"厨房/客厅/卧室/书房"——名字是写死的，所以"去厨房"只是查表。
真实场景里没有这张表：地图上不会印着"厨房"两个字，机器人得
**看**出来哪块是厨房。本模块把这一步补上：

1. `build_world(seed)` 造一个"有房型的世界"：四块区域各摆一套
   典型家具（灶台/沙发/床/书桌），房型随机分配，区域名退化成
   "区域1..4"——名字里不含答案。
2. `Grounder` 用 CLIP 把每块区域的俯视图编码，和房型原型比对，
   给出"每块区域像什么房型"。
3. `resolve_instruction` 把语言指令（规则或 LLM 解析）落到具体区域。

三种考试口径（报告里必须分开写）
--------------------------------
- **零样本**（只给文本提示）：dev 33.3% / holdout 37.5%，四类随机是 25%
  —— 基本等于瞎猜，域差太大；
- **少样本原型**（2 张/类）：dev 97.9% / holdout 100%（48 块区域的全量口径）；
- **端到端**（指令 → 区域）：dev 97.9% / holdout 100%。
- 验收脚本只取 3 张图（12 块区域），子集数字会比全量低几个点——两种口径都写在
  `runs/grounding_dev.json` 与 `实验记录/grounding.json` 里。

为什么不用"区域名 + 查表"糊弄过去
--------------------------------
因为那样 CLIP 就是装饰。这里区域名故意叫"区域1..4"，
CLIP 的输出真正决定选哪块地；错了就是错了，指标能反映出来。
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from stage12_language.clip_zones import (
    PrototypeMatcher,
    build_matcher,
    get_encoder,
    zero_shot,
    zone_images,
)
from stage12_language.furnish import ROOM_TYPES, paint_items, place_items
from stage12_language.language import Intent
from stage12_language.llm_parser import parse_instruction, zone_from_cues
from stage0_env.config import GRID_RES
from stage12_language.zones import Zone, zone_map

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "runs"

ZONE_NAMES_ANON = ("区域1", "区域2", "区域3", "区域4")


@dataclass
class Room:
    """一块区域 + 它的真实房型 + 摆进去的家具。"""

    zone_name: str
    room_type: str
    zone: Zone
    items: list


@dataclass
class World:
    """一个"有房型"的小世界。"""

    seed: int
    grid: object
    zones: list[Zone]
    rooms: list[Room]
    items_by_zone: dict[str, list] = field(default_factory=dict)

    def room_of(self, zone_name: str) -> Room | None:
        for room in self.rooms:
            if room.zone_name == zone_name:
                return room
        return None

    def zone_by_type(self, room_type: str) -> Zone | None:
        for room in self.rooms:
            if room.room_type == room_type:
                return room.zone
        return None

    def truth(self) -> dict[str, str]:
        return {room.zone_name: room.room_type for room in self.rooms}

    def describe(self) -> str:
        bits = [f"{r.zone_name}={r.room_type}" for r in self.rooms]
        return f"seed={self.seed} " + " · ".join(bits)


def build_world(seed: int, *, difficulty: str = "easy", style: str | None = None,
                jitter: float = 0.08) -> World:
    """造世界：地图 → 2×2 区域 → 随机分配房型 → 摆家具 → 写进栅格。"""
    from stage1_maps.mapgen import make_map

    spec = make_map(seed, difficulty=difficulty, style=style)
    grid = spec.grid
    zones = zone_map(grid)
    if len(zones) < 4:
        raise RuntimeError(f"seed={seed} 只切出 {len(zones)} 个可用区域，换一张图")

    rng = np.random.default_rng([seed, 0x5EED])
    types = list(ROOM_TYPES)
    rng.shuffle(types)

    rooms: list[Room] = []
    items_by_zone: dict[str, list] = {}
    items_all: list = []
    for zone, room_type, anon in zip(zones, types, ZONE_NAMES_ANON):
        # 注意：`zone_map` 返回的 x0/y0/x1/y1 是**栅格下标**（0..400），
        # 而家具与渲染都用米。这里换成世界坐标；`center` 本来就是米。
        # 第一版没换，结果每个区域被渲染成 400 m 见方的大地，
        # 家具全挤在角落，四块区域图几乎全空（std 18），CLIP 只能全判同一类。
        box = (zone.x0 * GRID_RES, zone.y0 * GRID_RES,
               zone.x1 * GRID_RES, zone.y1 * GRID_RES)
        items = place_items(box, room_type, jitter=jitter, rng=rng)
        items_by_zone[anon] = items
        items_all.extend(items)
        # 区域名退化成匿名，名字里不含房型答案
        anon_zone = Zone(
            name=anon,
            color=zone.color,
            x0=box[0], y0=box[1], x1=box[2], y1=box[3],
            center=zone.center,
            n_free=zone.n_free,
            fraction=zone.fraction,
        )
        rooms.append(Room(anon, room_type, anon_zone, items))

    grid_f = paint_items(grid, items_all)
    return World(seed=seed, grid=grid_f, zones=[r.zone for r in rooms],
                 rooms=rooms, items_by_zone=items_by_zone)


# ==== 1. 视觉定位 ====


@dataclass
class Grounder:
    """CLIP 区域定位器：把每块区域的俯视图映射成房型。"""

    matcher: PrototypeMatcher | None = None
    encoder: object | None = None

    def __post_init__(self) -> None:
        if self.matcher is None:
            self.matcher = build_matcher()
        if self.encoder is None:
            self.encoder = get_encoder()

    def predict(self, world: World) -> tuple[dict[str, str], np.ndarray, list[np.ndarray]]:
        """返回 (区域名 → 预测房型, 相似度矩阵, 渲染的图)。"""
        names, images = zone_images(world.items_by_zone, world.zones)
        sims = self.matcher.scores(self.encoder, images)
        idx = sims.argmax(axis=1)
        pred = {name: self.matcher.labels[i] for name, i in zip(names, idx)}
        return pred, sims, images

    def locate(self, world: World, room_type: str) -> tuple[Zone | None, float, dict[str, str]]:
        """找"最像 `room_type`"的区域；返回 (区域, 相似度, 全部预测)。"""
        if room_type not in self.matcher.labels:
            raise ValueError(f"未知房型 {room_type!r}，可选 {self.matcher.labels}")
        names, images = zone_images(world.items_by_zone, world.zones)
        sims = self.matcher.scores(self.encoder, images)
        target_col = self.matcher.labels.index(room_type)
        col = sims[:, target_col]
        top1 = sims.argmax(axis=1)
        pred = {name: self.matcher.labels[i] for name, i in zip(names, top1)}

        # 先信"每块区域的 top-1 判定"：只在这个房型被判定为它的区域里挑最像的。
        # 直接用相似度列取最大会跟 top-1 打架——实测 seed 3001 四块全判对，
        # 但"客厅"这一列在卧室上分数更高，于是指令把车送去卧室。
        # 只有没有任何区域判成该房型时，才退回列最大值（那是识别错，不是选择错）。
        cand = [i for i, t in enumerate(top1) if self.matcher.labels[t] == room_type]
        if cand:
            best = max(cand, key=lambda i: float(col[i]))
        else:
            best = int(np.argmax(col))
        return world.zones[best], float(col[best]), pred

    def describe(self) -> str:
        return f"CLIP 原型匹配（{self.matcher.n_per_class} 张/类，{len(self.matcher.labels)} 类）"


# ==== 2. 指令 → 区域 ====


@dataclass
class GroundingResult:
    ok: bool
    zone: Zone | None
    room_type: str | None
    intent: Intent
    reason: str
    score: float = 0.0
    predicted: dict[str, str] = field(default_factory=dict)
    trace: dict = field(default_factory=dict)

    def describe(self) -> str:
        if not self.ok:
            return f"没找到目标（{self.reason}）"
        return f"目标「{self.room_type}」→ {self.zone.name}（相似度 {self.score:.3f}）"


def resolve_instruction(
    text: str,
    world: World,
    grounder: Grounder,
    *,
    backend: str = "auto",
) -> GroundingResult:
    """一句话 → 一个区域。规则/LLM 负责"要什么"，CLIP 负责"在哪"。"""
    intent, trace = parse_instruction(text, backend=backend)

    if intent.kind == "stop":
        return GroundingResult(False, None, None, intent, "stop", trace=trace)

    if intent.kind == "goto_point":
        # 直接给坐标的指令不需要视觉，但仍要检查落点是否可通行
        return GroundingResult(True, None, None, intent, "point", trace=trace)

    room_type: str | None = None
    if intent.kind == "goto_zone" and intent.zone in ROOM_TYPES:
        room_type = intent.zone
    elif intent.kind == "refer" and intent.phrase:
        room_type = zone_from_cues(intent.phrase)
    elif intent.kind == "goto_zone" and intent.zone:
        room_type = zone_from_cues(intent.zone)

    if room_type is None:
        return GroundingResult(False, None, None, intent, "无法从指令推出房型", trace=trace)

    zone, score, pred = grounder.locate(world, room_type)
    if zone is None:
        return GroundingResult(False, None, room_type, intent, "视觉定位失败", trace=trace)
    return GroundingResult(True, zone, room_type, intent, "clip", score=score,
                           predicted=pred, trace=trace)


# ==== 3. 评测 ====


def evaluate(n_maps: int = 6, *, seed0: int = 3000, with_zero_shot: bool = True) -> dict:
    """在 n_maps 张新图上评：房型识别准确率 + 指令选区域的准确率。"""
    grounder = Grounder()
    enc = grounder.encoder
    per_map: list[dict] = []
    correct_type = 0
    total_zone = 0
    correct_zone = 0
    zs_correct = 0
    zs_total = 0

    for k in range(n_maps):
        seed = seed0 + k
        world = build_world(seed)
        pred, sims, images = grounder.predict(world)
        truth = world.truth()
        hits = sum(1 for name in truth if pred.get(name) == truth[name])
        correct_type += hits
        total_zone += len(truth)

        if with_zero_shot:
            probs = zero_shot(images)
            zs_pred = [ROOM_TYPES[i] for i in probs.argmax(axis=1)]
            order = [z.name for z in world.zones]
            zs_correct += sum(1 for name, p in zip(order, zs_pred) if truth[name] == p)
            zs_total += len(order)

        # 端到端：四条指令，看选中的区域是不是真的那个房型
        end_to_end = []
        for room_type in ROOM_TYPES:
            res = resolve_instruction(f"去{room_type}", world, grounder, backend="rules")
            ok = bool(res.ok and res.zone is not None and truth[res.zone.name] == room_type)
            correct_zone += int(ok)
            end_to_end.append({"room_type": room_type, "ok": ok,
                               "picked": res.zone.name if res.zone else None})
        per_map.append({
            "seed": seed,
            "truth": truth,
            "predicted": pred,
            "type_hits": hits,
            "end_to_end": end_to_end,
        })

    n_cmd = n_maps * len(ROOM_TYPES)
    out = {
        "n_maps": n_maps,
        "seed0": seed0,
        "type_accuracy": correct_type / max(total_zone, 1),
        "n_zones": total_zone,
        "command_accuracy": correct_zone / max(n_cmd, 1),
        "n_commands": n_cmd,
        "zero_shot_type_accuracy": (zs_correct / zs_total) if zs_total else None,
        "matcher": grounder.describe(),
        "per_map": per_map,
    }
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CLIP 区域定位：演示与评测")
    ap.add_argument("--maps", type=int, default=6, help="评测用多少张新图")
    ap.add_argument("--seed", type=int, default=3000)
    ap.add_argument("--demo", action="store_true", help="打印一张图的解析与定位过程")
    ap.add_argument("--out", type=str, default=str(OUT_DIR / "grounding_eval.json"))
    args = ap.parse_args(argv)

    if args.demo:
        world = build_world(args.seed)
        grounder = Grounder()
        print(world.describe())
        pred, sims, _ = grounder.predict(world)
        print("CLIP 预测：", pred)
        truth = world.truth()
        for text in ("去厨房", "带我去能做饭的地方", "到沙发那边去", "我想看看书"):
            res = resolve_instruction(text, world, grounder)
            if not res.ok or res.zone is None:
                print(f"[X ] {text:12} 没定位到（{res.reason}）")
                continue
            want = truth[res.zone.name]
            hit = "对" if want == res.room_type else f"错（该区域其实是{want}）"
            print(f"{'[OK]' if want == res.room_type else '[X ]'} {text:12} "
                  f"{res.describe()}  {hit}  trace={res.trace.get('backend')}")
        return 0

    res = evaluate(args.maps, seed0=args.seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"房型识别：{res['type_accuracy']:.1%}（{res['n_zones']} 块区域）")
    if res["zero_shot_type_accuracy"] is not None:
        print(f"零样本对照：{res['zero_shot_type_accuracy']:.1%}（同批图，纯文本提示）")
    print(f"指令选区域：{res['command_accuracy']:.1%}（{res['n_commands']} 条）")
    print(f"结果写到 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
