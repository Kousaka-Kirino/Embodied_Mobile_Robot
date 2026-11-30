"""
============================================================================
阶段 5 · 作业 1：自己算一遍动态窗口（★☆☆）
============================================================================

目标
----
`dynamic_window` 是整个 DWA 的第一道闸门：它决定这一拍「物理上允许」的
速度范围。窗口算错，后面 135 条轨迹全撒在不可能的速度上，打分再准也没用。

这道题不调 `stage5_dwa.window.dynamic_window`，用三行公式自己算，
再和真源逐项对照 6 组工况，并覆盖三种边界：

    1. 满了夹住：v 已经到上限，v_hi 必须被 min 夹住，而不是继续长；
    2. 脏数据：v 比 v_max 还大，v_hi < v_lo，必须夹成一个点而不是负宽度；
    3. dt <= 0：必须抛 ValueError，而不是悄悄返回一个空窗口。

原理
----
    一个控制周期 dt 内，线速度最多变 a_max*dt，角速度最多变 alpha_max*dt：

        v_lo = max(0,   v - a_max * dt)        # 下界 0：差速车不倒车
        v_hi = min(v_max, v + a_max * dt)
        w_lo = max(-w_max, w - alpha_max * dt)
        w_hi = min( w_max, w + alpha_max * dt)

    若 v_hi < v_lo（输入超出 [0, v_max]），说明这一拍「怎么算都不合法」，
    真源把两端都夹到 clip(v, 0, v_max)，得到一个退化成点的窗口 ——
    既不倒车，也不越界，代价是这一拍没有选择余地。

运行
----
    python stage5_dwa/homework/hw1_window_limits.py

产出
----
    终端：6 组工况的手算/真源对照表、a_max=1e6 时下界仍是 0 的证据、
          2 个非法 dt 的报错原文、一行 [PASS]/[FAIL]
============================================================================
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]   # homework 是两级
sys.path.insert(0, str(ROOT))

from stage0_env.config import ALPHA_MAX, A_MAX, CONTROL_DT, V_MAX, W_MAX
from stage5_dwa.window import Window, dynamic_window

#: 对照工况。`a_max` / `alpha_max` 缺省时用 config 里的真值。
CASES: tuple[dict[str, float | str], ...] = (
    {"name": "静止起步", "v": 0.0, "w": 0.0, "dt": CONTROL_DT},
    {"name": "满速直行", "v": V_MAX, "w": 0.0, "dt": CONTROL_DT},
    {"name": "满速满转", "v": V_MAX, "w": W_MAX, "dt": CONTROL_DT},
    {"name": "脏数据：超上限", "v": 1.50, "w": 2.00, "dt": CONTROL_DT},
    {"name": "短周期 dt=0.02", "v": 0.30, "w": 0.60, "dt": 0.02},
    {"name": "无限加速度", "v": 0.0, "w": 0.0, "dt": CONTROL_DT,
     "a_max": 1e6, "alpha_max": 1e6},
)
#: dt<=0 的非法用例：必须抛 ValueError。
BAD_DT: tuple[float, ...] = (0.0, -0.1)
#: 判定两组窗口一致的阈值（m/s、rad/s）。
TOL = 1e-12


def my_dynamic_window(
    v: float,
    w: float,
    dt: float,
    *,
    v_max: float = V_MAX,
    w_max: float = W_MAX,
    a_max: float = A_MAX,
    alpha_max: float = ALPHA_MAX,
) -> Window:
    """手算动态窗口，返回一个 `Window`。

    提示
    ----
    - 加速度是「每秒最多改变多少」，所以一个 dt 内能改 `a_max * dt`；
    - 线速度下界用 `max(0.0, ...)`：这是「不倒车」的硬约束，不是笔误；
    - 脏数据会让 `v_hi < v_lo`，此时把两端都夹到 `clip(v, 0, v_max)`；
    - `dt <= 0` 直接 `raise ValueError(...)`，消息里带上收到的值。

    返回
    ----
    `Window(v_lo, v_hi, w_lo, w_hi)`。
    """
    raise NotImplementedError("请先实现 my_dynamic_window()")


def window_table() -> list[dict[str, object]]:
    """跑完 6 组工况，返回 [{'case', 'mine', 'ref', 'diff'}, ...]。"""
    rows: list[dict[str, object]] = []
    for case in CASES:
        kwargs = {k: v for k, v in case.items() if k != "name"}
        name = str(case["name"])
        mine = my_dynamic_window(**kwargs)          # type: ignore[arg-type]
        ref = dynamic_window(**kwargs)              # type: ignore[arg-type]
        diff = max(
            abs(mine.v_lo - ref.v_lo),
            abs(mine.v_hi - ref.v_hi),
            abs(mine.w_lo - ref.w_lo),
            abs(mine.w_hi - ref.w_hi),
        )
        rows.append({"case": name, "mine": mine, "ref": ref, "diff": diff})
    return rows


def bad_dt_rows() -> list[tuple[float, str]]:
    """对 BAD_DT 逐个调用，返回 [(dt, 'ValueError: ...' 或 '没有抛错'), ...]。"""
    out: list[tuple[float, str]] = []
    for dt in BAD_DT:
        try:
            my_dynamic_window(0.3, 0.0, dt)
        except ValueError as exc:
            out.append((dt, f"{type(exc).__name__}: {exc}"))
        else:
            out.append((dt, "没有抛错"))
    return out


def main() -> int:
    try:
        rows = window_table()
        bad = bad_dt_rows()
    except NotImplementedError as exc:  # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        print(" 提示：三行就是 max(0, v-a*dt)、min(v_max, v+a*dt)、")
        print("       以及 v_hi<v_lo 时把两端夹到 clip(v)；dt<=0 先抛 ValueError。")
        return 1

    print(" 1) 手算 vs dynamic_window（6 组，差值为 0 表示逐位相同）")
    print(f"    {'工况':<16}{'手算 v 区间':<18}{'手算 ω 区间':<20}{'差':>8}")
    worst = 0.0
    for row in rows:
        mine = row["mine"]
        assert isinstance(mine, Window)
        diff = float(row["diff"])                     # type: ignore[arg-type]
        worst = max(worst, diff)
        print(
            f"    {str(row['case']):<16}"
            f"[{mine.v_lo:+.3f},{mine.v_hi:+.3f}]  "
            f"[{mine.w_lo:+.3f},{mine.w_hi:+.3f}]  {diff:8.1e}"
        )
    print(f"    最大差 {worst:.1e}（阈值 {TOL:.0e}）")

    print()
    print(" 2) 三个边界")
    still = rows[0]["mine"]
    full = rows[2]["mine"]
    dirty = rows[3]["mine"]
    assert isinstance(still, Window) and isinstance(full, Window) and isinstance(dirty, Window)
    print(f"    满了夹住：v={V_MAX:.2f} 时 v_hi = {full.v_hi:.3f}，等于 v_max，没有变成 "
          f"{V_MAX + A_MAX * CONTROL_DT:.3f}")
    print(f"    脏数据  ：v=1.50 时窗口 [{dirty.v_lo:.3f},{dirty.v_hi:.3f}]，宽度 "
          f"{dirty.width_v:.3f}（夹成一个点，不是负的）")
    print(f"    静止起步：窗口 [{still.v_lo:.3f},{still.v_hi:.3f}]，宽度 {still.width_v:.3f}")

    print()
    print(" 3) 无限加速度：下界仍然是 0（不倒车是约束，不是加速度的函数）")
    big = rows[5]["mine"]
    assert isinstance(big, Window)
    print(f"    a_max=1e6、v=0 → v_lo = {big.v_lo:.3f}；"
          f"裸公式会给 {0.0 - 1e6 * CONTROL_DT:.0f}")

    print()
    print(" 4) 非法 dt")
    for dt, msg in bad:
        print(f"    dt={dt:+.1f} → {msg}")

    ok = (
        worst <= TOL
        and len(bad) == len(BAD_DT)
        and all("ValueError" in msg for _, msg in bad)
        and abs(full.v_hi - V_MAX) <= TOL
        and abs(dirty.width_v) <= TOL
        and abs(big.v_lo) <= TOL
    )
    print()
    print(" SELF CHECK（答案写在这里，别只写「是」）")
    print(f"  1. 为什么下界是 max(0, ...) 而不是 v-a*dt？a_max=1e6 时下界 = {big.v_lo:.3f}")
    print(f"  2. 脏数据 v=1.50 的窗口宽度是 {dirty.width_v:.3f}；"
          f"如果只写 min 不写 clip，会得到 {min(V_MAX, 1.5 + A_MAX * CONTROL_DT) - max(0.0, 1.5 - A_MAX * CONTROL_DT):+.3f}")
    print(f"  3. dt<=0 为什么必须抛错而不是返回空窗口？空窗口会让下游 135 条轨迹全变成 0 条")
    print()
    print(f" [{'PASS' if ok else 'FAIL'}] 判据：6 组窗口与真源差 < {TOL:.0e}、"
          f"2 个非法 dt 都抛 ValueError、脏数据窗口宽度 = 0")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
