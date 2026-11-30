"""
============================================================================
阶段 12 · 作业 4：边界用例与解析优先级（★★☆）
============================================================================

目标
----
`parse_command()` 只有 60 行，但验收时最容易被问倒的不是「去厨房」，
而是这些输入：空串、纯动词「去」、逗号写成全角的坐标、以及
「去厨房然后停下」这种一句话里既有区域又有停车词的。

这道题做三件事：

1. 用 10 行写一个**迷你解析器**（只认停车词、区域词、坐标），
   拿 12 条边界输入和 `parse_command` 对拍 —— 对不上就说明你还没读懂规则；
2. 打印三条输入，看清「停车词 > 区域名」的优先级；
3. 把落在墙里的坐标吸附到最近的可通行格，量一下走了多远。

原理
----
    normalize: 删掉 _PUNCT 里的字符
               ，。！？、；：!?;: 空格 制表 换行
               —— 全角逗号也在里面，所以「去 3，4」归一化后是「去34」

    判定顺序: 空 → 停车词 → 区域名（精确 1.0 / 同义 0.9）→ 坐标 → unknown

    吸附:     目标格不可通行时，从 r = 1 开始一圈一圈找最近的 free 格
              （task.py 的 _do_plan 就这么干，r 最大 39 圈）

运行
----
    python stage12_language/homework/hw4_intent_edges.py

产出
----
    终端 1) 12 条边界各两行：预测 / 实际 / 依据
         2) 三条输入看「停车词优先」
         3) 两个坐标的吸附结果（一个在墙里、一个本来就在空地）
         4) 三行 SELF CHECK + 一行 [PASS]/[FAIL]；没实现时退出码 1
============================================================================
"""
from __future__ import annotations

import math
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]  # homework 是两级
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stage0_env.config import LINE_WIDTH, ROBOT_RADIUS
from stage1_maps.grid import GridMap
from stage1_maps.mapgen import make_map
from stage12_language.language import STOP_WORDS, ZONE_WORDS, normalize, parse_command

# ==== 1. 常量 ====

SEED = 2001
DIFFICULTY = "easy"
STYLE = "rooms"

#: 12 条边界输入。前 4 条是「什么都不像」，第 5、6 条是逗号的坑，
#: 第 7、8 条是正常坐标，第 9、10 条考优先级，第 11 条只有一个区域名，第 12 条带空格
EDGES: tuple[str, ...] = (
    "",
    "   ",
    "去",
    "去 12 8.5",
    "去 3，4",
    "去（3，4）",
    "去12,8.5",
    "去 12.0, 8.5",
    "去厨房然后停下",
    "停车去厨房",
    "去厨房，然后去客厅",
    "去 0.03, 0.03",
)

#: 迷你解析器用的坐标正则：数字 + **半角**逗号 + 数字
POINT_RE = re.compile(r"[-+]?\d+(?:\.\d+)?\s*,\s*[-+]?\d+(?:\.\d+)?")


# ==== 2. 待实现 ====


def predict(text: str) -> tuple[str, str | None]:
    """迷你解析器：返回你的预测 ``(kind, zone)``。

    **不许调用 `parse_command()`**。只允许用 :func:`normalize` 和上面那些
    词表/正则，按「空 → 停车词 → 区域名 → 坐标 → unknown」的顺序判。
    （提示：一共不到 10 行。）
    """
    raise NotImplementedError("请先实现 predict()")


def snap_to_free(
    grid: GridMap, xy: tuple[float, float], *, max_r: int = 40
) -> tuple[float, float] | None:
    """把世界坐标吸附到最近的可通行格格心；``max_r`` 圈内找不到返回 None。

    已经落在可通行格上时只对齐格心（相当于 r = 0）。
    环的扫法必须与 `task.py` 的 `_do_plan` 一致，否则吸附出来的格子可能不同：

        r = 1, 2, …
            先扫上下两行：dy = ±r，dx 从 −r 到 r
            再扫左右两列：dx = ±r，dy 从 −r+1 到 r−1
            第一个 free 的格就返回

    注意这里的「可通行」是 ``grid.is_free_cell``（不是净空 ≥ 车半径）——
    task.py 就这么定的，半径约束交给 A* 的膨胀去管。
    """
    raise NotImplementedError("请先实现 snap_to_free()")


# ==== 3. 主流程 ====


def main() -> int:
    print("=" * LINE_WIDTH)
    print(" 作业 4：边界用例与解析优先级")
    print("=" * LINE_WIDTH)
    try:
        print(f"\n 边界：先自己预测，再和 parse_command 对账（共 {len(EDGES)} 条）\n")
        rows: list[tuple[str, str, str | None, bool]] = []
        for text in EDGES:
            it = parse_command(text)
            want_kind, want_zone = predict(text)
            ok = it.kind == want_kind and (want_zone is None or it.zone == want_zone)
            rows.append((text, want_kind, want_zone, ok))
            print(
                f" [{'PASS' if ok else 'FAIL'}] 输入 {text!r}"
                f"  预测 {want_kind}/{want_zone or '—'}"
                f"  实际 {it.kind}/{it.zone or '—'}"
            )
            print(f"        {it.reason}（置信度 {it.confidence:.2f}）")

        wrong = [text for text, _, _, ok in rows if not ok]
        print(f"\n 12 条中错 {len(wrong)} 条" + (f"：{wrong}" if wrong else ""))

        print("\n 优先级：停车词比区域名先判")
        for text in ("去厨房", "去厨房然后停下", "停车去厨房"):
            it = parse_command(text)
            print(f"  {text:<10} → {it.kind:<10} {it.zone or '—'}   （{it.reason}）")

        grid = make_map(SEED, DIFFICULTY, STYLE).grid
        print(f"\n 坐标落在墙里：吸附到最近的 free 格（车半径 {ROBOT_RADIUS} m）")
        snaps: list[tuple[float, float]] = []
        for req in ((0.03, 0.03), (12.0, 8.5)):
            got = snap_to_free(grid, req)
            if got is None:
                print(f"  请求 ({req[0]:.2f}, {req[1]:.2f}) → 40 圈内没有 free 格")
                continue
            snaps.append(got)
            moved = math.hypot(got[0] - req[0], got[1] - req[1])
            print(
                f"  请求 ({req[0]:>5.2f}, {req[1]:>5.2f})  格 {grid.cell_of(*req)}"
                f"  原本可通行：{'是' if grid.is_free_xy(*req) else '否'}"
            )
            print(
                f"       吸附到 ({got[0]:>5.2f}, {got[1]:>5.2f})  格 {grid.cell_of(*got)}"
                f"  位移 {moved:.3f} m"
            )

        n_unknown = sum(1 for text in EDGES if parse_command(text).kind == "unknown")
        mv0 = math.hypot(snaps[0][0] - 0.03, snaps[0][1] - 0.03) if snaps else 0.0
        print("\n  SELF CHECK（答案写在这里，别只写「是」）")
        print("  " + "-" * 74)
        print(
            f"  1) 12 条里有 {n_unknown} 条 unknown，失败原因并不相同。"
            f"「去」「去 12 8.5」「去 3，4」归一化后分别是什么？"
        )
        print(
            "  2) 「停车去厨房」返回 stop 而不是 goto_zone。"
            "如果改成区域优先，验收的哪一项会挂？"
        )
        print(
            f"  3) 请求 (0.03, 0.03) 被吸附到 ({snaps[0][0]:.2f}, {snaps[0][1]:.2f})，"
            f"位移 {mv0:.3f} m（约 {mv0 / 0.05:.1f} 格）。为什么最近的空地不在一格之外？"
        )

        ok_edges = not wrong
        ok_snap = (
            len(snaps) == 2
            and abs(snaps[0][0] - 0.225) < 1e-9
            and abs(snaps[0][1] - 0.225) < 1e-9
            and grid.is_free_xy(*snaps[0])
            and parse_command("去厨房然后停下").kind == "stop"
            and parse_command("停车去厨房").kind == "stop"
        )
        ok = ok_edges and ok_snap
        print(
            f"\n  [{'PASS' if ok else 'FAIL'}] 判据：12 条预测全对、"
            f"「去厨房然后停下」与「停车去厨房」都是 stop、"
            f"墙点吸附到格心 (0.225, 0.225)"
        )
        return 0 if ok else 1
    except NotImplementedError as exc:  # 唯一允许的 try/except
        print(f"\n 还没做完：{exc}")
        print(" 提示：predict 里第一件事是 normalize，然后按词表顺序 if；")
        print("       snap 的两层循环顺序在 docstring 里，照抄即可。")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
