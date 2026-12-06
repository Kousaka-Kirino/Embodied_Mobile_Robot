"""用本地小模型（Qwen2.5-0.5B-Instruct）把中文指令解析成结构化意图。

为什么不用规则
--------------
阶段 12 的 `language.parse_command` 是 12 条正则：能覆盖"去厨房"、
"到客厅去"，但换个说法就漏——"带我去能做饭的地方"、"我想看看书"、
"沙发在哪个屋"。规则的问题不是不够聪明，而是**每加一种说法就要改代码**。
小模型吃的是"指令 → JSON"这个映射，换说法不用重训。

为什么是 0.5B
-------------
本机 8 GB 显存，0.5B 的 fp32 权重约 2 GB，单条指令 0.2–0.6 s（GPU）
或 1–3 s（CPU），够用且不占显存。它不需要知道世界，只需要知道
"中文怎么说 → 哪个字段"，这是 0.5B 的舒适区；世界的部分交给
`grounding.py` 的视觉匹配。

失败怎么办
----------
**必须能退回规则解析**：`parse_instruction(text, backend="auto")` 先试模型，
模型吐不出合法 JSON 或给出不存在的区域，就记 `reason` 并退回 `parse_command`。
这条降级路径是本模块最重要的设计——模型是增强，不是单点依赖。
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any

from stage12_language.language import Intent, parse_command

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_NEW_TOKENS = 64

# 允许的区域名（与 zones.ZONE_SPECS 对齐；这里不 import 是为了让模块能单独跑）
ZONE_NAMES = ("厨房", "客厅", "卧室", "书房")

#: 房型的"线索词"：模型可以自由发挥，但给出的区域必须在这句话里有字面依据。
#: 0.5B 模型的典型错误不是"选错"，而是"没听懂也要给一个答案"——
#: 拿"今天天气不错"问它，它会答"客厅"。加一层词表校验就能把这类幻觉挡掉，
#: 而且校验是完全确定的，面试时能讲清楚"我不是靠模型自评置信度"。
CUES: dict[str, tuple[str, ...]] = {
    "厨房": ("厨房", "做饭", "烹饪", "灶", "冰箱", "水槽", "吃", "煮", "炒"),
    "客厅": ("客厅", "沙发", "电视", "茶几", "会客", "休息", "聊天"),
    "卧室": ("卧室", "床", "睡", "躺", "衣柜", "休息"),
    "书房": ("书房", "书", "桌", "学习", "工作", "看资料", "办公"),
}


def cue_supported(zone: str, text: str) -> bool:
    """句子里有没有支持这个房型的字面线索。"""
    if zone in text:
        return True
    return any(word in text for word in CUES.get(zone, ()))


def zone_from_cues(text: str) -> str | None:
    """纯词表兜底：文本里出现的最长线索词属于哪个房型。

    比模型弱，但完全确定；只在"模型被校验挡掉、规则也没解析出区域"时用。
    """
    best: tuple[int, str] | None = None
    for zone, words in CUES.items():
        for word in words:
            if word in text:
                if best is None or len(word) > best[0]:
                    best = (len(word), zone)
    return best[1] if best else None


SYSTEM_PROMPT = """你是室内移动机器人的指令解析器。把用户的一句话变成 JSON。

只输出一行 JSON，不要解释，不要代码块。字段：
- "action": "go"（去某个地方）| "stop"（停下）| "unknown"（听不懂）
- "zone": 只取 "厨房" / "客厅" / "卧室" / "书房" 之一，没有就 null
- "phrase": 当用户没说区域名、而是描述特征时，填描述本身（如 "有沙发的地方"），否则 null
- "point": 用户直接给坐标时填 [x, y]，否则 null

示例：
用户：去厨房 → {"action":"go","zone":"厨房","phrase":null,"point":null}
用户：带我去能做饭的地方 → {"action":"go","zone":null,"phrase":"能做饭的地方","point":null}
用户：到沙发那边去 → {"action":"go","zone":null,"phrase":"有沙发的地方","point":null}
用户：去坐标 12.0, 8.5 → {"action":"go","zone":null,"phrase":null,"point":[12.0,8.5]}
用户：停下 → {"action":"stop","zone":null,"phrase":null,"point":null}
用户：今天天气不错 → {"action":"unknown","zone":null,"phrase":null,"point":null}
用户：你叫什么名字 → {"action":"unknown","zone":null,"phrase":null,"point":null}
用户：这个项目最难的地方是什么 → {"action":"unknown","zone":null,"phrase":null,"point":null}

判断标准：只有用户在**要求机器人去哪里**或**要求停下**时才返回 go/stop；
闲聊、提问、评价一律 unknown。没提到的字段一律写 null，不要写 0 或"无"。
区域名只能从 厨房/客厅/卧室/书房 里选；用户没说区域名时 zone 写 null。
"""


@dataclass
class LLMResult:
    """一次模型调用的结果（含耗时与原始输出，便于排查）。"""

    intent: Intent
    raw: str
    ms: float
    ok: bool
    note: str = ""


_MODEL: Any = None
_TOKENIZER: Any = None


def load_model(model_id: str = DEFAULT_MODEL, *, device: str | None = None) -> tuple[Any, Any]:
    """懒加载并缓存模型；返回 (model, tokenizer)。"""
    global _MODEL, _TOKENIZER
    if _MODEL is not None and _TOKENIZER is not None:
        return _MODEL, _TOKENIZER

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32)
    model.to(device).eval()
    _MODEL, _TOKENIZER = model, tok
    return model, tok


def _extract_json(text: str) -> dict | None:
    """从模型输出里抠出第一个 JSON 对象；抠不出返回 None。

    模型偶尔会带 ```json 围栏或前后缀，所以先找 `{`，再按括号配平截断，
    不用贪婪正则（贪婪正则在多对象时会越界）。
    """
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                chunk = text[start:i + 1]
                try:
                    obj = json.loads(chunk)
                except json.JSONDecodeError:
                    return None
                return obj if isinstance(obj, dict) else None
    return None


def _clean(value: object) -> str | None:
    """把模型爱写的占位符（"无"、""、"none"）统一成 None。"""
    if value is None:
        return None
    text = str(value).strip()
    if text == "" or text.lower() in ("无", "none", "null", "n/a", "未知"):
        return None
    return text


def _to_intent(obj: dict, raw: str) -> tuple[Intent, str]:
    """校验模型给的字段；不合法就返回 unknown 并说明原因。

    顺序很重要：**先看 zone，再看 point**。0.5B 模型经常把没填的字段写成
    ``"point":[0,0]``（而不是 null），如果先判 point，一句"去厨房"会被解析成
    "去原点"，看起来还能用，实际上把车指到了地图角上。这类"看起来对的错误"
    比直接报错危险得多，所以这里按"语义更强的字段优先"来收。
    """
    action = _clean(obj.get("action")) or "unknown"
    action = action.lower()
    zone = _clean(obj.get("zone"))
    phrase = _clean(obj.get("phrase"))
    point = obj.get("point")

    if action == "stop":
        return Intent("stop", raw, confidence=0.95, reason="llm", matched=("action=stop",)), ""

    if zone is not None:
        if zone not in ZONE_NAMES:
            return Intent("unknown", raw, reason="llm_unknown_zone"), f"区域 {zone!r} 不在词表里"
        if not cue_supported(zone, raw):
            return Intent("unknown", raw, reason="llm_no_cue"), f"句子里没有支持「{zone}」的字面线索"
        return Intent("goto_zone", raw, zone=zone, confidence=0.9, reason="llm", matched=("zone",)), ""

    if isinstance(point, (list, tuple)) and len(point) == 2:
        try:
            x, y = float(point[0]), float(point[1])
        except (TypeError, ValueError):
            return Intent("unknown", raw, reason="llm_bad_point"), "point 不是数字"
        if abs(x) < 1e-9 and abs(y) < 1e-9:
            return Intent("unknown", raw, reason="llm_placeholder_point"), "point 是占位的 (0,0)"
        return Intent("goto_point", raw, point=(x, y), confidence=0.9, reason="llm", matched=("point",)), ""

    if phrase is not None:
        return Intent("refer", raw, phrase=phrase, confidence=0.7, reason="llm", matched=("phrase",)), ""

    if action == "go":
        return Intent("unknown", raw, reason="llm_missing_target"), "go 但没有 zone/phrase/point"
    return Intent("unknown", raw, reason="llm_unknown"), "action 不是 go/stop"


def parse_with_llm(
    text: str,
    *,
    model_id: str = DEFAULT_MODEL,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> LLMResult:
    """单条指令 → JSON → Intent。异常一律降级成 unknown，不抛。"""
    t0 = time.perf_counter()
    try:
        model, tok = load_model(model_id)
    except Exception as exc:  # 模型缺失/显存不足都走降级
        return LLMResult(Intent("unknown", text, reason="llm_unavailable"), "", 0.0, False, str(exc))

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": text},
    ]
    try:
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tok(prompt, return_tensors="pt").to(model.device)
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            pad_token_id=tok.eos_token_id,
        )
        gen = out[0][inputs["input_ids"].shape[-1]:]
        raw = tok.decode(gen, skip_special_tokens=True).strip()
    except Exception as exc:
        return LLMResult(Intent("unknown", text, reason="llm_error"), "", 0.0, False, str(exc))

    ms = (time.perf_counter() - t0) * 1000.0
    obj = _extract_json(raw)
    if obj is None:
        return LLMResult(Intent("unknown", text, reason="llm_bad_json"), raw, ms, False, "没抠出 JSON")
    intent, note = _to_intent(obj, text)
    return LLMResult(intent, raw, ms, note == "", note)


def parse_instruction(
    text: str,
    *,
    backend: str = "auto",
    model_id: str = DEFAULT_MODEL,
) -> tuple[Intent, dict]:
    """对外入口：auto = 先模型、失败退回规则；rules = 只用规则；llm = 只用模型。

    返回 `(intent, trace)`，trace 里有用的字段会写进任务日志。
    """
    if backend not in ("auto", "rules", "llm"):
        raise ValueError(f"backend 只能是 auto/rules/llm，收到 {backend!r}")

    t0 = time.perf_counter()
    rule_intent = parse_command(text)
    rule_ms = (time.perf_counter() - t0) * 1000.0

    if backend == "rules":
        return rule_intent, {"backend": "rules", "ms": round(rule_ms, 1), "fallback": False}

    res = parse_with_llm(text, model_id=model_id)

    if backend == "llm":
        trace = {
            "backend": "llm",
            "ms": round(res.ms, 1),
            "raw": res.raw,
            "fallback": False,
            "rule_kind": rule_intent.kind,
            "error": "" if res.ok else (res.note or res.intent.reason),
        }
        return res.intent, trace

    # ---- auto：两路都跑，按"字面 > 模型"合并 ----
    # 1) 显式坐标 / 停车：规则是确定性的，直接采信
    if rule_intent.kind in ("goto_point", "stop") and rule_intent.ok:
        chosen, why = rule_intent, "rules_literal"
    # 2) 模型给出了合法区域或描述
    elif res.ok and res.intent.kind in ("goto_zone", "refer"):
        chosen, why = res.intent, "llm"
    # 3) 规则能解析出区域（模型没给出可用结果时）
    elif rule_intent.ok:
        chosen, why = rule_intent, "rules_fallback"
    # 4) 规则也不行：用词表兜底（例如"大书架的房间"→书房）
    elif (zone := zone_from_cues(text)) is not None:
        chosen = Intent("goto_zone", text, zone=zone, confidence=0.5,
                        reason="cue", matched=("cue",))
        why = "cue"
    else:
        chosen, why = rule_intent, "unknown"

    trace = {
        "backend": why,
        "ms": round(res.ms, 1),
        "fallback": why != "llm",
        "rule_kind": rule_intent.kind,
        "llm_kind": res.intent.kind,
        "llm_raw": res.raw,
        "llm_error": "" if res.ok else (res.note or res.intent.reason),
    }
    return chosen, trace


def describe_backend() -> str:
    """一行说明当前可用的解析后端（写进 README 与 verify 的报告）。"""
    return f"LLM {DEFAULT_MODEL}（本机缓存）+ 规则解析兜底；规则兜底永远可用"


def _strip_code_fence(text: str) -> str:
    """去掉 ```json 围栏（`_extract_json` 兜底用不到，但留着手工调试）。"""
    return re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text.strip())
