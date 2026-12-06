"""
阶段 12 · 一句话回家：语义区域 + 语言指令 + 任务状态机

这是整个项目的最后一块：前面十一个阶段都在回答「怎么走」，
这一阶段回答「走去哪、到了没有、谁说了算」。

三句话概括
----------
1. **语义区域**把 20 m × 20 m 的栅格切成四个有名字的象限（厨房/客厅/卧室/书房），
   每个区域给出一个「代表点」——它不是房间中心，而是**该象限里离中心最近的可通行格**，
   所以不会指到墙里。
2. **语言指令**是一个规则解析器（同义词表 + 正则，12 条模式）：
   「去厨房」「到客厅去」「去 12.0, 8.5」「停下」，解析结果是一个 ``Intent``。
   它不接大模型——理由是「可验收」：每条规则都能写成单元测试，错在哪一行一眼看见。
3. **视觉-语言接地**（``grounding.py`` + ``clip_zones.py`` + ``llm_parser.py``）
   把"区域"从写死的名字变成"看图判断的房型"：CLIP 的图像编码器给出
   区域嵌入，和"每类房型 2 张原型图"比余弦相似度；指令侧可以走规则，
   也可以走本地 Qwen2.5-0.5B 解析成 JSON。两种用法在 ``grounding.py`` 里
   合成一条 ``resolve_instruction``，并带线索校验（模型说要"厨房"，
   句子里得真出现"厨房/做饭/灶"之类的词）。
4. **任务状态机**把 ``PARSE → PLAN → DRIVE → ARRIVED``（或 ``FAILED``）串起来，
   每一拍返回 ``TaskStep``，整个回合可以存成 JSON 复盘。它与阶段 6 的 Gym 环境**无关**：
   状态机要的是「给位姿、回动作」，Gym 接口是「给动作、回观测」，所以这里直接驱动
   ``DwaController``，阶段 6 一行没改。

边界（必须说清楚）
------------------
- 区域的**位置**是规则划分（2×2 象限），区域的**名字**在 ``grounding.py`` 里
  才由 CLIP 判断——两者要分开说：划分方法很朴素，接地是真的在跑。
- 原型只有 2 张/类，且是合成渲染图；换真实相机要重采原型（这是已知边界，
  写进了 REPORT §7）。
- 解析器只认 12 类句式，换个说法就听不懂——``Intent.reason`` 会写明「没命中任何区域名」。
- 没有语音输入。``demo.py`` 的输入是命令行字符串；接 ASR 是另一件事。

模块地图
--------
``zones.py``
    象限划分、代表点、``zone_overlay``（只在空地上色的 RGBA 覆盖层）。
``language.py``
    ``Intent`` + ``parse_command`` + 同义词表 ``ZONE_WORDS``。
``task.py``
    ``TaskRunner``（状态机）、``TaskStep``、``TaskResult``、失败理由常量。
``demo.py``
    ``run_demo`` / ``transcript`` / ``draw_demo``：四条指令的对话式日志与 2×2 复盘图。
``furnish.py``
    房型模板（厨房/客厅/卧室/书房各 3–4 件家具）与俯视图渲染器。
``clip_zones.py``
    ``ClipEncoder``、``PrototypeMatcher``、``zero_shot``、``zone_images``。
``llm_parser.py``
    Qwen2.5-0.5B 指令解析（JSON）、线索校验、与规则解析的合并。
``grounding.py``
    ``build_world``（匿名区域 + 真实房型）、``Grounder``、``resolve_instruction``、``evaluate``。
"""
from __future__ import annotations

from stage12_language.demo import DEFAULT_COMMANDS, draw_demo, run_demo, transcript
from stage12_language.grounding import (
    Grounder,
    GroundingResult,
    Room,
    World,
    build_world,
    resolve_instruction,
)
from stage12_language.language import (
    GO_VERBS,
    STOP_WORDS,
    ZONE_WORDS,
    Intent,
    describe_vocabulary,
    normalize,
    parse_command,
    parse_many,
)
from stage12_language.task import (
    ARRIVED,
    DRIVE,
    FAILED,
    PARSE,
    PLAN,
    REASON_BAD_INTENT,
    REASON_BAD_TARGET,
    REASON_NO_PATH,
    REASON_STUCK,
    REASON_TIMEOUT,
    STATES,
    TaskResult,
    TaskRunner,
    TaskStep,
    approach_angle,
    route_length,
)
from stage12_language.zones import (
    MIN_ZONE_FRACTION,
    ZONE_SPECS,
    Zone,
    describe_zones,
    nearest_zone,
    usable_zones,
    zone_at,
    zone_map,
    zone_overlay,
)

__all__ = [
    # zones
    "MIN_ZONE_FRACTION",
    "ZONE_SPECS",
    "Zone",
    "describe_zones",
    "nearest_zone",
    "usable_zones",
    "zone_at",
    "zone_map",
    "zone_overlay",
    # language
    "GO_VERBS",
    "STOP_WORDS",
    "ZONE_WORDS",
    "Intent",
    "describe_vocabulary",
    "normalize",
    "parse_command",
    "parse_many",
    # task
    "ARRIVED",
    "DRIVE",
    "FAILED",
    "PARSE",
    "PLAN",
    "REASON_BAD_INTENT",
    "REASON_BAD_TARGET",
    "REASON_NO_PATH",
    "REASON_STUCK",
    "REASON_TIMEOUT",
    "STATES",
    "TaskResult",
    "TaskRunner",
    "TaskStep",
    "approach_angle",
    "route_length",
    # demo
    "DEFAULT_COMMANDS",
    "draw_demo",
    "run_demo",
    "transcript",
    "Room",
    "World",
    "Grounder",
    "GroundingResult",
    "build_world",
    "resolve_instruction",
]
