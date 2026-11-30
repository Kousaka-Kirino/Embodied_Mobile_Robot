"""
============================================================================
阶段 12 · 作业 3：12 条指令的期望表（★★☆）
============================================================================

目标
----
`verify_stage12.py` 里那份 `CASES` 只写了「指令 → kind → 区域」，没写
「为什么是这一条规则命中的」。这道题把 12 条指令的期望补全，逐条跑
`parse_command`，把 kind / 区域 / 置信度 / 依据一起打出来：

1. 自己填一张 12 行的期望表（指令 → kind → 区域）；
2. 逐条解析、判定 PASS/FAIL；
3. 数一遍置信度分布：1.00 有几条、0.90 有几条、0.00 有几条。

原理
----
    parse_command() 的判定顺序（先命中先返回）：

        空指令                → unknown, conf 0.0
        STOP_WORDS 命中       → stop,    conf 1.0
        ZONE_WORDS 精确命中   → goto_zone, conf 1.0
        ZONE_WORDS 同义词命中 → goto_zone, conf 0.9
        _POINT_RE 命中        → goto_point, conf 1.0
        其余                  → unknown, conf 0.0

    12 条的置信度分布 8 / 3 / 1 就是「规则解析」的指纹：
    1.0 是字面命中，0.9 是猜的，0.0 是没听懂。

运行
----
    python stage12_language/homework/hw3_parse_table.py

产出
----
    终端 1) 12 条各两行：判定 + kind / 区域 / 置信度，第二行是命中依据
         2) 「12 条中错 0 条」与置信度分布
         3) 三行 SELF CHECK + 一行 [PASS]/[FAIL]；没实现时退出码 1
============================================================================
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]  # homework 是两级
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stage0_env.config import LINE_WIDTH
from stage12_language.language import Intent, normalize, parse_command

# ==== 1. 常量 ====

#: 12 条指令，顺序与 verify_stage12.py 的 CASES 完全相同
CASES: tuple[str, ...] = (
    "去厨房",
    "到客厅去",
    "卧室在哪",
    "去书房",
    "我要去厨房做饭",
    "去沙发那边",
    "去床",
    "去桌子那",
    "去 12.0, 8.5",
    "前往(3, 4)",
    "停下",
    "你好呀",
)

#: 置信度分布（来自 stage12_language/outputs/stage12_report.txt 第 6 项）
EXPECTED_MIX: tuple[int, int, int] = (8, 3, 1)  # 1.00 / 0.90 / 0.00 各几条


# ==== 2. 待实现 ====


def build_expected() -> tuple[tuple[str, str, str | None], ...]:
    """12 行期望表：``(指令, kind, 区域)``。

    ``goto_point`` / ``stop`` / ``unknown`` 的区域填 ``None``。
    顺序与 :data:`CASES` 一一对应 —— 判定时是按下标 zip 的。
    """
    raise NotImplementedError("请先实现 build_expected()")


def judge(intent: Intent, kind: str, zone: str | None) -> bool:
    """一条算不算对：kind 必须相同；期望区域为 ``None`` 时只看 kind。

    注意「期望区域是 None」不等于「实际区域必须是 None」：
    ``goto_point`` 本来就没有区域，但 ``unknown`` 也一样，只能比 kind。
    """
    raise NotImplementedError("请先实现 judge()")


# ==== 3. 主流程 ====


def main() -> int:
    print("=" * LINE_WIDTH)
    print(" 作业 3：12 条指令的期望表")
    print("=" * LINE_WIDTH)
    try:
        expected = build_expected()
        if len(expected) != len(CASES):
            print(f"\n [FAIL] 期望表有 {len(expected)} 行，CASES 有 {len(CASES)} 条")
            return 1

        print("\n 解析器：stage12_language/language.py 的 parse_command()")
        print(" 判定顺序：空 → 停车词 → 区域名 → 坐标 → unknown\n")

        rows: list[tuple[str, str, str | None, Intent, bool]] = []
        for text, want_kind, want_zone in expected:
            it = parse_command(text)
            ok = judge(it, want_kind, want_zone)
            rows.append((text, want_kind, want_zone, it, ok))
            got_zone = it.zone if it.zone is not None else "—"
            print(
                f" [{'PASS' if ok else 'FAIL'}] 「{text}」→ {it.kind} / {got_zone}"
                f"  置信度 {it.confidence:.2f}"
            )
            print(f"        依据：{it.reason}")

        wrong = [text for text, _, _, _, ok in rows if not ok]
        print(f"\n 12 条中错 {len(wrong)} 条" + (f"：{wrong}" if wrong else ""))

        conf = {1.0: 0, 0.9: 0, 0.0: 0}
        for _, _, _, it, _ in rows:
            conf[it.confidence] = conf.get(it.confidence, 0) + 1
        for c in (1.0, 0.9, 0.0):
            print(f" 置信度 {c:.2f}：{conf[c]} 条")

        weak = [text for text, _, _, it, _ in rows if it.confidence == 0.9]
        print(f" 0.90 的三条：{'、'.join(weak)}（全是同义词命中的）")

        nm = normalize("去 12.0, 8.5")
        print(f"\n normalize('去 12.0, 8.5') = {nm!r}")
        print(" 逗号和小数点都必须留着，否则坐标规则永远匹配不上")

        print("\n  SELF CHECK（答案写在这里，别只写「是」）")
        print("  " + "-" * 74)
        print(
            f"  1) 置信度 1.00 的 {conf[1.0]} 条里，有几条其实「没听懂人话」"
            f"（只靠一个名词或一个逗号）？"
        )
        print("  2) 「卧室在哪」一个字都不是动词，凭什么也算 goto_zone？")
        print(
            "  3) 「停下」的 1.00 和「你好呀」的 0.00 差在哪："
            "一个表示确定，另一个表示什么？"
        )

        mix = (conf[1.0], conf[0.9], conf[0.0])
        pt = parse_command("去 12.0, 8.5").point
        ok = (
            not wrong
            and mix == EXPECTED_MIX
            and pt is not None
            and abs(pt[0] - 12.0) < 1e-9
            and abs(pt[1] - 8.5) < 1e-9
            and normalize("去 12.0, 8.5") == "去12.0,8.5"
        )
        print(
            f"\n  [{'PASS' if ok else 'FAIL'}] 判据：12 条全对、置信度分布 "
            f"{EXPECTED_MIX[0]} / {EXPECTED_MIX[1]} / {EXPECTED_MIX[2]}、"
            f"坐标指令解析出 (12.0, 8.5)"
        )
        return 0 if ok else 1
    except NotImplementedError as exc:  # 唯一允许的 try/except
        print(f"\n 还没做完：{exc}")
        print(" 提示：期望表直接照 verify_stage12.py 的 CASES 抄，区域名要写中文；")
        print("       判定只比 kind，区域不是 None 时才比区域。")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
