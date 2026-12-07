"""把 CLIP 接地的三组数字重新算一遍，写成 `runs/grounding.json`。

跑法：`python tools/eval_grounding.py`

三组：
1. dev（种子 3000–3011）与 holdout（3020–3031）上的房型识别 / 指令选区域 / 零样本；
2. 原型数量 1/2/3/5 张的对照（同一批图，同一套判据）；
3. 指令解析（规则 vs Qwen）的九条样例。

为什么单独一个脚本：README 里引用的每个百分数都要能一条命令复现，
而且**不许拿 test 种子调参**——这里用的是 dev 与 holdout 两套。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stage12_language.clip_zones import build_matcher, get_encoder, zero_shot, zone_images  # noqa: E402
from stage12_language.furnish import ROOM_TYPES  # noqa: E402
from stage12_language.grounding import build_world  # noqa: E402
from stage12_language.llm_parser import parse_instruction  # noqa: E402

OUT = ROOT / "runs" / "grounding.json"
DEV = list(range(3000, 3012))
HOLD = list(range(3020, 3032))
SAMPLES = (
    "去厨房",
    "带我去能做饭的地方",
    "到沙发那边去",
    "去坐标 12.0, 8.5",
    "停下",
    "今天天气不错",
    "我想看看书",
    "去睡一觉的地方",
    "带我去有个大书架的房间",
)


def accuracy(encoder, matcher, worlds, *, with_zero_shot: bool = True) -> dict:
    ok = tot = cmd = ncmd = 0
    zs_ok = zs_tot = 0
    for world in worlds:
        names, images = zone_images(world.items_by_zone, world.zones)
        sims = matcher.scores(encoder, images)
        truth = world.truth()
        top1 = sims.argmax(axis=1)
        ok += sum(1 for name, i in zip(names, top1) if truth[name] == matcher.labels[i])
        tot += len(names)
        for room_type in ROOM_TYPES:
            col = sims[:, matcher.labels.index(room_type)]
            cand = [i for i, t in enumerate(top1) if matcher.labels[t] == room_type]
            best = max(cand, key=lambda i: float(col[i])) if cand else int(sims.argmax(axis=1)[0])
            cmd += int(truth[names[best]] == room_type)
            ncmd += 1
        if with_zero_shot:
            probs = zero_shot(images, encoder=encoder)
            zs_pred = [ROOM_TYPES[i] for i in probs.argmax(axis=1)]
            zs_ok += sum(1 for name, p in zip(names, zs_pred) if truth[name] == p)
            zs_tot += len(names)
    out = {
        "n_maps": len(worlds),
        "n_zones": tot,
        "type_accuracy": round(ok / tot, 4),
        "command_accuracy": round(cmd / ncmd, 4),
    }
    if with_zero_shot:
        out["zero_shot_accuracy"] = round(zs_ok / zs_tot, 4)
    return out


def main() -> int:
    encoder = get_encoder()
    worlds = {
        "dev": [build_world(s) for s in DEV],
        "holdout": [build_world(s) for s in HOLD],
    }
    report: dict = {"seeds": {"dev": [DEV[0], DEV[-1]], "holdout": [HOLD[0], HOLD[-1]]}}

    for n in (1, 2, 3, 5):
        matcher = build_matcher(encoder, n_per_type=n)
        report[f"prototypes_{n}"] = {
            tag: accuracy(encoder, matcher, ws, with_zero_shot=(n == 2))
            for tag, ws in worlds.items()
        }
        print(f"n={n}: " + " ".join(
            f"{tag} type {v['type_accuracy']:.1%} cmd {v['command_accuracy']:.1%}"
            for tag, v in report[f"prototypes_{n}"].items()
        ))

    matcher = build_matcher(encoder, n_per_type=2)
    world = worlds["dev"][0]
    report["instruction_samples"] = []
    for text in SAMPLES:
        intent, trace = parse_instruction(text, backend="auto")
        report["instruction_samples"].append({
            "text": text,
            "kind": intent.kind,
            "zone": intent.zone,
            "backend": trace.get("backend"),
        })
        print(f"  {text:14} → {intent.kind:10} {intent.zone or '-'} [{trace.get('backend')}]")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写出 {OUT.relative_to(ROOT)}（{OUT.stat().st_size / 1024:.1f} KB）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
