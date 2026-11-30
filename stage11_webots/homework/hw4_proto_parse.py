"""
============================================================================
阶段 11 · 作业 4：把 PROTO 解析回来，和 config 对一遍
============================================================================
目标
----
``robot_proto_text()`` 把 config 里的尺寸写进 Webots 的 PROTO 文件；但生成
完就没人检查了 —— 改了 ``WHEEL_RADIUS`` 却忘了重新生成，PROTO 里还是旧值，
仿真里车轮半径不对，路径跟踪会慢慢跑偏。所以本阶段生成之后，立刻用正则把
8 个字段**解析回来**，和 config 逐项比对：相对差 > 1e-12 就红。

这道题要求你实现 ``parse_proto(text)``，用**定向正则**从 PROTO 文本里抠出
8 个字段，并验证「故意把轮半径改坏」能被立刻抓到。

原理
----
    PROTO 是 VRML 语法，不是 XML：值之间用空格分隔，节点用 ``{ }``，字段名
    既没有引号也没有等号。所以 ``xml.etree`` 用不了，只能定向正则：

        Cylinder { radius 0.05 height 0.04 }        → wheel_radius
        axis 0 1 0 anchor 0 0.17 0                  → 轮距 = 2×|anchor|
        geometry Box { size 0.40 0.34 0.16 }        → body_length/width
        horizontalResolution 360                    → lidar_resolution
        minRange 0.1 / maxRange 8.0                 → 量程
        width 96 height 96                          → camera_pixels

    每个模式都要带足上下文（``Cylinder { radius``、``Box { size``），否则会
    匹配到 boundingObject 里重复出现的同一个数字。轮子在文件里出现两次
    （左右各一），取第一个即可，但要另数 ``HingeJoint`` / ``RotationalMotor``
    的个数确认「确实是 2 轮 2 电机」。

    举个最小的例子，下面这行要用「Cylinder、空白、花括号、radius」开头的
    模式匹配（花括号在正则里要转义）：

        Cylinder { radius 0.05 height 0.04 }
                 ^^^^^^ 必须带上，否则会先撞上 boundingObject 里的同名节点

    ``re.search`` 只返回第一个匹配；找不到时返回 ``None``，所以要显式
    ``raise ValueError``，不能让 ``None.group()`` 变成 AttributeError。
    返回的 8 个值统一用 ``float``（``EXPECTED_FIELDS`` 也是 float），
    整数计数 ``n_wheels`` / ``n_motors`` 另放两个键，方便一眼查结构。

运行
----
    python stage11_webots/homework/hw4_proto_parse.py

产出
----
    终端：8 个字段的「解析值 / config 值 / 相对差」表、2 轮 2 电机的计数，
          以及把 0.05 改成 0.06 后的相对差（证明这个检查真的会红）
============================================================================
"""
from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]   # homework 是两级
sys.path.insert(0, str(ROOT))

from stage11_webots.proto import EXPECTED_FIELDS, robot_proto_text


def _rel(got: float, want: float) -> float:
    """相对差；分母取 ``|want|`` 与 1e-9 的较大者，小尺寸也能被放大。"""
    return abs(got - want) / max(abs(want), 1e-9)


def parse_proto(text: str) -> dict[str, float]:
    """从 PROTO 文本里抽出 8 个尺寸字段，外加 ``n_wheels`` / ``n_motors``。

    提示：用 ``re.search(pattern, text)`` 逐个抠，每个模式都带上足够的上文
    （``Cylinder { radius``、``geometry Box { size``、``horizontalResolution``）；
    找不到就 ``raise ValueError(字段名)``，不要让 ``None`` 静默变成 0。
    轮距不是现成字段：取两个 ``anchor 0 ±0.17 0``，``2 * 0.17`` 才是 0.34。
    """
    raise NotImplementedError("请先实现 parse_proto()")


def main() -> int:
    print("=" * 78)
    print(" 作业 4：把 PROTO 解析回来，和 config 对一遍")
    print("=" * 78)

    text = robot_proto_text()
    mutated = text.replace("Cylinder { radius 0.05", "Cylinder { radius 0.06")
    try:
        values = parse_proto(text)
        broken = parse_proto(mutated)
    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        return 1

    print()
    print(f" PROTO 文本 {len(text)} 字符，{len(text.splitlines())} 行；"
          f"字段表 {len(EXPECTED_FIELDS)} 项")
    print()
    print(" 1) PROTO 开头 6 行（VRML：值之间是空格，不是 XML 的标签）")
    for line in text.splitlines()[:6]:
        print(f"    {line}")
    print()
    print(" 2) 8 个字段逐个对 config：")
    print()
    print(f" {'字段':<18}{'解析值':>12}{'config 值':>14}{'相对差':>12}")
    print(" " + "-" * 56)
    worst = 0.0
    worst_name = ""
    for name, want in EXPECTED_FIELDS.items():
        got = values[name]
        rel = _rel(got, want)
        worst = max(worst, rel)
        if rel > 1e-12:
            worst_name = name
        print(f" {name:<18}{got:>12.6g}{want:>14.6g}{rel:>12.2e}")
    n_wheels = int(values["n_wheels"])
    n_motors = int(values["n_motors"])
    print(f" {'n_wheels':<18}{n_wheels:>12d}{'—':>14}{'—':>12}")
    print(f" {'n_motors':<18}{n_motors:>12d}{'—':>14}{'—':>12}")
    print(f"    最差字段：{worst_name or '无'}（阈值 1e-12）")

    print()
    print(" 3) 故意把轮半径 0.05 改成 0.06（模拟「改了 config 忘重新生成」）：")
    got_r = broken["wheel_radius"]
    rel_r = _rel(got_r, EXPECTED_FIELDS["wheel_radius"])
    print(f"    解析值 {got_r:.3f}，相对差 {rel_r:.2%} → 应当立刻"
          f"{'红' if rel_r > 0.1 else '绿'}")
    print(f"    其他字段也跟着变吗？body_length "
          f"{broken['body_length']:.3f}（应仍为 0.40）")

    max_rel = worst
    ok = (
        max_rel <= 1e-12
        and n_wheels == 2
        and n_motors == 2
        and got_r == 0.06
        and rel_r >= 0.1
    )
    print()
    print(" SELF CHECK（答案写在这里，别只写「是」）")
    print("  1. 为什么模式要写成「Cylinder { radius」，只写「radius ([0-9.]+)」会怎样？")
    print("  2. 轮距在 PROTO 里并不是一个字段，parse_proto 是从哪两个数算出来的？")
    print("  3. 如果 PROTO 里轮子从两个变成四个，哪些检查会立刻发现？")
    print()
    print(f" [{'PASS' if ok else 'FAIL'}] 判据：8 个字段最大相对差 {max_rel:.1e} ≤ 1e-12、"
          f"2 轮 2 电机、改坏后相对差 {rel_r:.0%}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
