"""
阶段 12 · 语言指令：把「去厨房」解析成目标点

范围先说清楚
------------
这是一个**规则解析器**：同义词表 + 正则，12 条模式，不接大模型、不接云端。
选它的理由不是「够用」，而是「可验收」：

- 每条规则都能写成单元测试，错在哪一行一眼看见；
- 不需要 GPU，答辩现场断网也能跑；
- 失败时能说清楚「为什么没听懂」（`reason` 字段），而不是「模型觉得不行」。

如果要做「任意自然语言」，这里会换成 LLM 或序列标注模型——那是另一个项目。
本文档在最后专门写了这条边界，面试时不要把它说成「语言理解」。

解析出来的东西
--------------
``Intent`` 有三种：

1. ``goto_zone``：去某个语义区域（交给 ``zones.Zone.center``）；
2. ``goto_point``：去某个坐标（「去 12.0, 8.5」）；
3. ``stop`` / ``unknown``：停或者听不懂。

置信度
------
``confidence`` 是「命中了多具体的规则」的粗糙度量：区域名精确命中 1.0、
同义词命中 0.9、坐标 1.0、只说了「去」但没说去哪 0.0。它不是概率，
不要拿它做阈值以外的决策。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

#: 区域名 → 同义词。键必须与 ``zones.ZONE_SPECS`` 里的名字一致。
ZONE_WORDS: dict[str, tuple[str, ...]] = {
    "厨房": ("厨房", "做饭", "下厨", "灶台", "kitchen"),
    "客厅": ("客厅", "大厅", "沙发", "起居室", "living", "lounge"),
    "卧室": ("卧室", "睡觉", "床", "bedroom", "bed"),
    "书房": ("书房", "书桌", "桌子", "办公", "study", "office", "desk"),
}

#: 「去」类动词。没有任何动词时，单独的「厨房」也算指令（口语习惯）。
GO_VERBS: tuple[str, ...] = ("去", "到", "前往", "走到", "开去", "goto", "go to", "go")
STOP_WORDS: tuple[str, ...] = ("停", "停下", "停止", "别动", "stop", "halt")

_NUM = r"[-+]?\d+(?:\.\d+)?"
_POINT_RE = re.compile(rf"[（(]?\s*({_NUM})\s*[,，]\s*({_NUM})\s*[)）]?")
#: 只去「句读」与空白，**保留逗号与小数点**——坐标 ``12.0, 8.5`` 靠它们切分。
#: 第一版把逗号也去了，结果 ``去 12.0, 8.5`` 变成 ``去12.08.5``，坐标规则永远匹配不上。
#: 全角逗号「，」不在删除表里，而是先换成半角——否则 ``_POINT_RE`` 里给全角写的那个分支
#: 永远走不到（`，` 已经被删了）。这是「删字符」与「归一化」的区别。
_PUNCT = "。！？、；：!?;: \t\n"


@dataclass(frozen=True)
class Intent:
    """一条指令的解析结果。"""

    kind: str  # "goto_zone" | "goto_point" | "refer" | "stop" | "unknown"
    raw: str
    zone: str | None = None
    point: tuple[float, float] | None = None
    confidence: float = 0.0
    reason: str = ""
    matched: tuple[str, ...] = field(default_factory=tuple)
    #: 描述型目标（"有沙发的地方"）。规则解析不用它，LLM 解析会填；
    #: 由 `grounding.py` 拿去做视觉匹配，再变成具体区域。
    phrase: str | None = None

    @property
    def ok(self) -> bool:
        return self.kind in ("goto_zone", "goto_point", "refer", "stop")

    def describe(self) -> str:
        if self.kind == "goto_zone":
            body = f"去「{self.zone}」"
        elif self.kind == "goto_point":
            body = f"去坐标 ({self.point[0]:.2f}, {self.point[1]:.2f})"
        elif self.kind == "refer":
            body = f"去找「{self.phrase}」"
        elif self.kind == "stop":
            body = "停车"
        else:
            body = "听不懂"
        return f"{body}（置信度 {self.confidence:.2f}，依据：{self.reason or '无'}）"


def normalize(text: str) -> str:
    """去空白与标点、转小写，保留数字与汉字。"""
    folded = text.lower().replace("，", ",")
    return "".join(ch for ch in folded if ch not in _PUNCT)


def _find_zone(norm: str) -> tuple[str, str, float] | None:
    """返回 (区域名, 命中的词, 置信度)；精确名优先于同义词。"""
    for name in ZONE_WORDS:
        if name.lower() in norm:
            return name, name, 1.0
    for name, words in ZONE_WORDS.items():
        for word in words:
            if word in norm:
                return name, word, 0.9
    return None


def parse_command(text: str) -> Intent:
    """把一句中文/英文指令解析成 ``Intent``。

    支持的形式（12 条模式，全部小写、去标点后匹配）::

        去厨房 / 到客厅去 / 厨房在哪 / 厨房          → goto_zone
        去 12, 8.5 / 前往(12.0, 8.5) / 去 12.0,8.5   → goto_point
        （``goto 12 8.5`` 这种「空格分坐标」的写法**不支持**：normalize 会把空格去掉，
         变成 ``goto128.5``；要支持得先按空格切词再归一化。）
        停下 / 停 / stop                             → stop
        你好 / 去                                    → unknown
    """
    raw = str(text)
    norm = normalize(raw)
    if not norm:
        return Intent("unknown", raw, confidence=0.0, reason="空指令")

    if any(word in norm for word in STOP_WORDS):
        return Intent("stop", raw, confidence=1.0, reason="命中停车词", matched=("stop",))

    hit = _find_zone(norm)
    if hit is not None:
        name, word, conf = hit
        verb = next((v for v in GO_VERBS if v in norm), "")
        # 没有动词但只说了一个区域名，也当指令（口语里就是这样）
        reason = f"区域名「{word}」" + (f" + 动词「{verb}」" if verb else "（省略动词）")
        return Intent("goto_zone", raw, zone=name, confidence=conf, reason=reason, matched=(word,))

    m = _POINT_RE.search(norm)
    if m is not None:
        x, y = float(m.group(1)), float(m.group(2))
        return Intent(
            "goto_point",
            raw,
            point=(x, y),
            confidence=1.0,
            reason=f"坐标 ({x:.2f}, {y:.2f})",
            matched=("point",),
        )

    return Intent("unknown", raw, confidence=0.0, reason="没有命中任何区域名、坐标或停车词")


def parse_many(texts: list[str]) -> list[Intent]:
    return [parse_command(t) for t in texts]


def describe_vocabulary() -> str:
    """给文档与 UI 用的「我会听什么」说明。"""
    lines = ["我会听这些说法："]
    for name, words in ZONE_WORDS.items():
        lines.append(f"  去{name}：" + "、".join(words[:4]))
    lines.append("  去坐标：去 12.0, 8.5 / 前往(12.0, 8.5)")
    lines.append("  停下：停 / 停下 / stop")
    return "\n".join(lines)


__all__ = [
    "GO_VERBS",
    "STOP_WORDS",
    "ZONE_WORDS",
    "Intent",
    "describe_vocabulary",
    "normalize",
    "parse_command",
    "parse_many",
]
