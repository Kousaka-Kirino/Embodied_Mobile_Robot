"""
============================================================================
阶段 12 · 作业 6：重放 demo 的 JSON（★★★）
============================================================================

目标
----
`stage12_language/outputs/stage12_demo.json` 是 demo 跑完留下的「成绩单」：
4 条指令、每条用时 / 拍数 / 路程 / 状态切换次数。这道题做两件事：

1. 把 JSON 读出来，压成一张「每条指令用时 / 路程 / 切换次数」的表；
2. 用同样的地图和起点**重跑一遍**，逐字段和 JSON 比 —— 一致才说明
   这份成绩单不是手改的，也说明整条链路（地图 → 区域 → 语言 → 规划 → 控制）
   在两次运行之间是确定的。

重跑时只用 JSON 里的 `map_seed`、`difficulty`、`controller`、`command` 四个字段，
**不能偷看** `t`、`steps`、`travelled` —— 否则就是拿答案对答案。

原理
----
    JSON 里的浮点都过了 round(·, 3)：
        t          = round(result.t, 3)
        travelled  = round(result.travelled, 3)
    所以重跑对账时浮点容差取 5e-4（三位小数的半个末位），
    而 steps / switches 是整数，必须严格相等。

    重跑：make_map(seed, difficulty, None) → zone_map → usable_zones
          → TaskRunner(grid, spec.start, spec.start_yaw, controller=...)
          → runner.run(zones, parse_command(command))

运行
----
    python stage12_language/homework/hw6_demo_replay.py

产出
----
    终端 1) JSON 里的四条指令一张表（用时 / 拍数 / 路程 / 切换 / 结果）
         2) 合计与平均速度
         3) 重跑后的最大偏差 + JSON 与重跑逐字段对比结论
         4) 三行 SELF CHECK + 一行 [PASS]/[FAIL]；没实现时退出码 1
============================================================================
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]  # homework 是两级
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stage0_env.config import LINE_WIDTH, V_MAX
from stage1_maps.mapgen import make_map
from stage12_language.language import parse_command
from stage12_language.task import TaskRunner
from stage12_language.zones import usable_zones, zone_map

# ==== 1. 常量 ====

#: demo.py 的产物；路径写死，免得从别的目录跑时找不到
DEMO_JSON = ROOT / "stage12_language" / "outputs" / "stage12_demo.json"

#: JSON 里的浮点是 round(·, 3)，所以对账容差取半个末位
TOL = 5e-4

#: 表里要比的字段：(键, 是否浮点)
FIELDS: tuple[tuple[str, bool], ...] = (
    ("command", False),
    ("steps", False),
    ("travelled", True),
    ("switches", False),
    ("success", False),
)


# ==== 2. 给定的小工具 ====


def _pad(text: str, width: int) -> str:
    """按显示宽度补空格（中文算 2 列），让表头和数据对齐。"""
    w = sum(2 if ord(ch) > 127 else 1 for ch in text)
    return text + " " * max(0, width - w)


def print_table(rows: list[dict]) -> None:
    """打印表头和每行数据（给定的，不用改）。"""
    head = "  " + _pad("指令", 12) + _pad("用时(s)", 9) + _pad("拍数", 7)
    head += _pad("路程(m)", 10) + _pad("切换", 6) + "结果"
    print(head)
    print("  " + "-" * 58)
    for row in rows:
        line = "  " + _pad(str(row["command"]), 12)
        line += _pad(f"{row['t']:.1f}", 9) + _pad(str(row["steps"]), 7)
        line += _pad(f"{row['travelled']:.3f}", 10) + _pad(str(row["switches"]), 6)
        line += "到达" if row["success"] else "失败"
        print(line)


# ==== 3. 待实现 ====


def load_demo(path: pathlib.Path) -> dict:
    """读 JSON，返回整个字典。文件不存在时抛 FileNotFoundError（不在这里处理）。"""
    raise NotImplementedError("请先实现 load_demo()")


def summarize(data: dict) -> list[dict]:
    """把 ``data["runs"]`` 压成一张表：每条一行，键固定为

        command / t / steps / travelled / switches / success

    ``switches`` 就是 ``len(run["transitions"])`` —— JSON 里存的是三元组的
    列表 ``[t, from, to]``，只数个数。
    """
    raise NotImplementedError("请先实现 summarize()")


def replay(data: dict) -> list[dict]:
    """按 JSON 的种子与指令重跑，返回和 :func:`summarize` 同构的表。

    只允许读 ``map_seed`` / ``difficulty`` / ``controller`` / ``command``；
    ``t``、``steps``、``travelled`` 一个字都不能用。
    地图的 style 传 ``None``（demo.py 也是这么调的，归一化后是 rooms）。
    """
    raise NotImplementedError("请先实现 replay()")


def compare(a: list[dict], b: list[dict], *, tol: float = TOL) -> list[str]:
    """逐行逐字段比，返回不一致的说明文本；空列表表示完全一致。

    整数和字符串严格相等；``t`` / ``travelled`` 允许 ``tol`` 的浮点误差。
    """
    raise NotImplementedError("请先实现 compare()")


# ==== 4. 主流程 ====


def main() -> int:
    print("=" * LINE_WIDTH)
    print(" 作业 6：重放 demo 的 JSON")
    print("=" * LINE_WIDTH)
    if not DEMO_JSON.exists():
        print(f"\n [FAIL] 找不到 {DEMO_JSON}")
        print(" 先跑一次：python -m stage12_language.demo")
        return 1
    try:
        data = load_demo(DEMO_JSON)
        rows = summarize(data)
        print(
            f"\n JSON：地图 #{data['map_seed']}（{data['difficulty']}）、"
            f"控制器 {data['controller']}、{len(rows)} 条指令、"
            f"成功率 {data['success_rate']:.0%}"
        )
        print()
        print_table(rows)

        sum_t = sum(row["t"] for row in rows)
        sum_steps = sum(int(row["steps"]) for row in rows)
        sum_trav = sum(row["travelled"] for row in rows)
        sum_sw = sum(int(row["switches"]) for row in rows)
        print(
            f"\n 合计 {sum_t:.1f} s、{sum_steps} 拍、{sum_trav:.3f} m、"
            f"状态切换 {sum_sw} 次"
        )
        print(
            f" 平均速度 = {sum_trav:.3f} / {sum_t:.1f} = {sum_trav / sum_t:.3f} m/s"
            f"（V_MAX {V_MAX} m/s 的 {sum_trav / sum_t / V_MAX:.0%}）"
        )

        rerun = replay(data)
        diffs = compare(rows, rerun)
        max_dt = max(abs(a["t"] - b["t"]) for a, b in zip(rows, rerun))
        max_ds = max(abs(a["travelled"] - b["travelled"]) for a, b in zip(rows, rerun))
        print(f"\n 重跑 {len(rerun)} 条：最大 |Δt| = {max_dt:.1e} s、最大 |Δ路程| = {max_ds:.1e} m")
        if diffs:
            print(f" 不一致 {len(diffs)} 处：")
            for line in diffs:
                print(f"   - {line}")
        else:
            print(" JSON 与重跑逐字段一致（steps / switches 严格相等，浮点容差 5e-4）")

        n_ok = sum(1 for row in rows if row["success"])
        print("\n  SELF CHECK（答案写在这里，别只写「是」）")
        print("  " + "-" * 74)
        print(
            f"  1) 四条指令的切换次数都是 {rows[0]['switches']}，可状态有 5 个。"
            f"为什么不是 4 次？哪一次切换被省掉了？"
        )
        print(
            f"  2) 平均速度 {sum_trav / sum_t:.3f} m/s 是 V_MAX 的 "
            f"{sum_trav / sum_t / V_MAX:.0%}。剩下的那一截花在哪了？"
        )
        print(
            f"  3) 重跑的 |Δt| 是 {max_dt:.1e} s —— 为什么不是严格 0？"
            f"如果 JSON 里存的是原始 float，容差该取多少？"
        )

        ok = (
            len(rows) == 4
            and n_ok == 4
            and not diffs
            and sum_steps == 681
            and abs(sum_t - 68.1) < 0.05
            and abs(sum_trav - 36.765) < 5e-3
            and sum_sw == 12
        )
        print(
            f"\n  [{'PASS' if ok else 'FAIL'}] 判据：4 条全部到达、合计 "
            f"68.1 s / 681 拍 / 36.765 m / 切换 12 次、JSON 与重跑逐字段一致"
        )
        return 0 if ok else 1
    except NotImplementedError as exc:  # 唯一允许的 try/except
        print(f"\n 还没做完：{exc}")
        print(" 提示：先只做 load_demo + summarize，把表打出来；")
        print("       重跑就是把 demo.run_demo 里那几行搬过来，别调用 run_demo 本身。")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
