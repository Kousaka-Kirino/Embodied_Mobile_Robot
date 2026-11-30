"""
============================================================================
阶段 12 · 作业 5：手写一个任务状态机（★★★）
============================================================================

目标
----
`task.py` 的 `TaskRunner` 有一个 `step()`，每拍被调一次，内部自己跳状态。
这道题把那个状态机抽出来，只留「状态 + 事件 → 下一状态」，手写一遍：

    idle ──cmd_ok──▶ parse ──intent_ok──▶ plan ──path_ok──▶ drive
                       │                    │                  │
                       └─intent_bad─▶ failed ◀─path_fail───────┤
                                                              ├──stuck──▶ failed
                                                              ├──timeout▶ failed
                                                              └──arrive─▶ arrived

写完之后用两串事件验证两件事：

    「到达后不再接受动作」  —— arrived 是终态，后面的事件全部忽略
    「失败后不重试」        —— failed 也是终态，cmd_ok 不会把它拉回 idle

要注意：这道题**不 import TaskRunner**。状态机本身不认识 Gym，也不认识
地图 —— 这是它能在验收里 0.45 秒跑完 21 项的前提（见报告第 17 项）。

原理
----
    transition: (state, event) → state'      表里没有的组合 = 忽略
    terminal:   state ∈ {arrived, failed}    终态不查表，直接原地返回
    changes:    只有 state' ≠ state 才 +1（tick 的自环不算）

    为什么 tick 在 drive 里是自环：控制器每拍都要给一组 (v, ω)，
    「这一拍没到、没卡、没超时」不是状态变化，只是时间往前走了一格。

运行
----
    python stage12_language/homework/hw5_fsm_trace.py

产出
----
    终端 1) 转移表（按状态分组）
         2) 序列 1 的逐事件表 + 终态统计（4 次变化 / 3 个忽略）
         3) 序列 2 的逐事件表 + 终态统计（3 次变化 / 2 个忽略）
         4) 三行 SELF CHECK + 一行 [PASS]/[FAIL]；没实现时退出码 1
============================================================================
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]  # homework 是两级
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stage0_env.config import LINE_WIDTH

# ==== 1. 常量 ====

#: 五个状态（与 task.py 的 PARSE/PLAN/DRIVE/ARRIVED/FAILED 一一对应，外加一个 idle）
STATES: tuple[str, ...] = ("idle", "parse", "plan", "drive", "arrived", "failed")

#: 终态：进得去、出不来
TERMINAL: tuple[str, ...] = ("arrived", "failed")

#: 事件 → 中文说明（只用于打印，不参与判定）
NOTES: dict[str, str] = {
    "cmd_ok": "收到指令",
    "intent_ok": "意图可执行",
    "intent_bad": "意图听不懂",
    "path_ok": "A* 找到路",
    "path_fail": "A* 找不到路",
    "tick": "推进一拍",
    "arrive": "到达目标",
    "stuck": "卡住超时",
    "timeout": "总时长超限",
}

#: 序列 1：一路成功，到达之后又塞进来三个事件
EVENTS_OK: tuple[str, ...] = (
    "cmd_ok", "intent_ok", "path_ok", "tick", "tick",
    "arrive", "tick", "path_fail", "cmd_ok",
)

#: 序列 2：解析成功、规划失败；失败之后又塞进来两个事件
EVENTS_BAD: tuple[str, ...] = ("cmd_ok", "intent_ok", "path_fail", "cmd_ok", "tick")


# ==== 2. 待实现 ====


def build_table() -> dict[tuple[str, str], str]:
    """转移表：``(状态, 事件) → 下一状态``。终态不要进表。

    一共 9 条：idle 1 条、parse 2 条、plan 2 条、drive 4 条。
    ``drive`` 收到 ``tick`` 时下一状态仍是 ``drive`` —— 自环，但表里要写，
    不然「推进一拍」会被当成非法事件。
    """
    raise NotImplementedError("请先实现 build_table()")


class MiniFSM:
    """手写小状态机。只需实现 :meth:`step`，其余是给定的小工具。"""

    def __init__(self, table: dict[tuple[str, str], str]) -> None:
        self.table = table
        self.state = "idle"
        self.changes = 0
        self.ignored = 0
        self.history: list[tuple[str, str]] = []

    def step(self, event: str) -> tuple[str, str, str]:
        """推进一步，返回 ``(from, to, note)``。

        规则：
        1. 当前是终态 → 原地不动，``self.ignored += 1``，note 写「终态忽略」；
        2. 表里查不到 → 原地不动，``self.ignored += 1``，note 写「无此事件」；
        3. 否则跳到表里那格，``self.state = 新状态``；只有新旧不同才
           ``self.changes += 1``，并把 ``(旧, 新)`` 记进 ``self.history``。
        """
        raise NotImplementedError("请先实现 MiniFSM.step()")

    def run(self, events: tuple[str, ...]) -> list[tuple[str, str, str]]:
        """跑一串事件并逐步打印（给定的，不用改）。"""
        out: list[tuple[str, str, str]] = []
        for event in events:
            this = self.step(event)
            out.append(this)
            print(
                f"  {len(out):>2}  {event:<11} {this[0]:<8} → {this[1]:<8} {this[2]}"
            )
        return out


# ==== 3. 主流程 ====


def main() -> int:
    print("=" * LINE_WIDTH)
    print(" 作业 5：手写一个任务状态机")
    print("=" * LINE_WIDTH)
    try:
        table = build_table()
        print(f"\n 转移表（{len(table)} 条）：")
        for src in STATES:
            outs = [f"{ev}→{dst}" for (s, ev), dst in table.items() if s == src]
            if outs:
                print(f"  {src:<9} " + "、".join(outs))
            else:
                print(f"  {src:<9} （终态，不进表）")

        print("\n 序列 1：一路成功，到达后又来了三个事件")
        fsm1 = MiniFSM(table)
        fsm1.run(EVENTS_OK)
        print(
            f"\n 终态 {fsm1.state}，状态变化 {fsm1.changes} 次，"
            f"被忽略的事件 {fsm1.ignored} 个"
        )
        print(f" 转移历史：{' → '.join(['idle'] + [b for _, b in fsm1.history])}")

        print("\n 序列 2：解析成功、规划失败；失败后又来了两个事件")
        fsm2 = MiniFSM(table)
        fsm2.run(EVENTS_BAD)
        print(
            f"\n 终态 {fsm2.state}，状态变化 {fsm2.changes} 次，"
            f"被忽略的事件 {fsm2.ignored} 个"
        )
        print(f" 转移历史：{' → '.join(['idle'] + [b for _, b in fsm2.history])}")

        print("\n  SELF CHECK（答案写在这里，别只写「是」）")
        print("  " + "-" * 74)
        print(
            f"  1) 序列 1 的 {len(EVENTS_OK)} 个事件里，只有 {fsm1.changes} 次真正改变了状态。"
            f"「tick」走的是哪种转移？它为什么不算变化？"
        )
        print(
            f"  2) 序列 2 里 failed 之后又来了 cmd_ok 和 tick，终态还是 {fsm2.state}。"
            f"这正是「失败后不重试」—— 那真实系统的重试该写在哪一层？"
        )
        print(
            "  3) 如果把终态检查删掉，到达后再 tick 会走到哪个分支？"
            "这会和验收的哪一条判据打架？"
        )

        ok = (
            len(table) == 9
            and table.get(("parse", "intent_bad")) == "failed"
            and table.get(("drive", "tick")) == "drive"
            and fsm1.state == "arrived"
            and fsm1.changes == 4
            and fsm1.ignored == 3
            and fsm2.state == "failed"
            and fsm2.changes == 3
            and fsm2.ignored == 2
        )
        print(
            f"\n  [{'PASS' if ok else 'FAIL'}] 判据：表 9 条、序列 1 到 arrived"
            f"（4 次变化 / 3 个忽略）、序列 2 到 failed（3 次变化 / 2 个忽略）"
        )
        return 0 if ok else 1
    except NotImplementedError as exc:  # 唯一允许的 try/except
        print(f"\n 还没做完：{exc}")
        print(" 提示：先不管打印，把 9 条转移一行一条写进字典；")
        print("       再写 step 的三个分支：终态 → 查表 → 都没有，就是忽略。")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
