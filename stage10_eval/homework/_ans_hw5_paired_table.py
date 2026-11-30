"""==============================================================================
阶段 10 · 作业 5：跑一次真仿真，画配对表，数出 b 和 c（★★☆）

目标
    用项目自己的 benchmark 跑两个策略（各 4 张图），把结果落成 JSON 再读回来，
    然后手动画一张配对表、数出 b / c、算 McNemar，并与 benchmark.compare() 对账。

原理
    同一批地图上比较两个策略，只有「一成一败」的格子提供信息：

                     random 成    random 败
        dwa 成           都成          b=只有 dwa 成
        dwa 败            c=只有 random 成    都败

    零假设下 b ~ Binomial(b + c, 1/2)。b=4、c=0 时
        p = 2 · (1/2)⁴ = 2/16 = 0.125
    （注意这是精确二项的双侧 p；4:0 时才 0.125，不是 0.0625。）

    「画配对表」不需要 matplotlib：行是地图种子、列是策略，格子里写 成/败，
    竖着看就能看出哪几张图两个策略不一致。

运行
    python stage10_eval/homework/hw5_paired_table.py

产出
    终端 1) 两个策略各自的 Rate（点估计 + 区间 + n）
         2) 配对表（4 行 × 2 列）
         3) 2×2 计数、自己算的 p、benchmark.compare() 的 p
         4) 三行 SELF CHECK，最后一行 [PASS] 才算做完
    文件 stage10_eval/homework/outputs/hw5_bench.json（落盘再读回的凭据）
=============================================================================="""

from __future__ import annotations

import importlib
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]  # homework 是两级
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stage0_env import config as C  # noqa: E402

# 注意：不能写 `from stage10_eval import benchmark`——那拿到的是 __init__ 里
# 同名的函数，不是模块（verify_stage10.py:52 的注释说的就是这件事）。
B = importlib.import_module("stage10_eval.benchmark")
S = importlib.import_module("stage10_eval.stats")

# ==== 1. 常量 ====

#: 每个策略跑几张图（后台有 PPO 在训练，别超过 4）
N_MAPS: int = 4

#: 套件名（C.BENCHMARK 的键）
SUITE: str = "easy50"

#: 要比较的两个策略（A 是基准，B 是对照）
POLICY_A: str = "dwa"
POLICY_B: str = "random"

#: JSON 落盘位置
OUT_DIR: pathlib.Path = ROOT / "stage10_eval" / "homework" / "outputs"
OUT_JSON: pathlib.Path = OUT_DIR / "hw5_bench.json"


# ==== 2. 待实现 ====


def run_two_policies(n: int = N_MAPS) -> "B.BenchResult":
    """跑两个策略，把 cases 合并成一个 BenchResult 返回。

    要求
    ----
    - factories = B.build_factories()，取 factories[POLICY_A] / factories[POLICY_B]。
    - 各自调 B.run_suite(factory, name, SUITE, n=n, verbose=False)；
      run_suite 内部会自己新建 env 与策略实例，别在外面复用。
    - 合并：B.BenchResult(cases=res_a.cases + res_b.cases, wall_s=两段时间之和)。
    - 返回的对象里每个 Case.policy 必须是它自己的名字（run_suite 会设好）。

    返回
    ----
    BenchResult
    """
    factories = B.build_factories()
    t0 = time.perf_counter()
    cases_a = B.run_suite(factories[POLICY_A], POLICY_A, SUITE, n=n, verbose=False)
    cases_b = B.run_suite(factories[POLICY_B], POLICY_B, SUITE, n=n, verbose=False)
    wall = time.perf_counter() - t0
    return B.BenchResult(cases=list(cases_a) + list(cases_b), wall_s=float(wall))


def roundtrip(res: "B.BenchResult", path: pathlib.Path) -> "B.BenchResult":
    """落盘成 JSON 再读回来，返回读回的对象。

    要求
    ----
    - path.parent 不存在就 mkdir(parents=True, exist_ok=True)。
    - 写：json.dumps(res.to_dict(), ensure_ascii=False, indent=2)。
    - 读：json.loads(...) 后交给 B.BenchResult.from_dict()，别手工拼 Case。
    - 返回读回来的对象；调用方会拿它和原对象的 cases 数量对账。

    返回
    ----
    BenchResult
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(res.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    return B.BenchResult.from_dict(payload)


def paired_counts(res: "B.BenchResult", a: str, b: str) -> tuple[int, int, int]:
    """按 map_seed 对齐两个策略，返回 (both_success, only_a, only_b)。

    要求
    ----
    - 只取 res.subset(policy=a) 与 res.subset(policy=b) 里同属 SUITE 的回合。
    - 用 map_seed 做键建两个字典，不要靠列表顺序对齐（顺序是巧合，不是契约）。
    - 缺一边的种子直接跳过（main 里已经打印过总回合数，缺了会在 rate 里看出来）。
    - only_a 就是 McNemar 的 b，only_b 就是 c。

    返回
    ----
    (both, only_a, only_b)
    """
    by_a = {c.map_seed: c for c in res.subset(policy=a) if c.suite == SUITE}
    by_b = {c.map_seed: c for c in res.subset(policy=b) if c.suite == SUITE}
    both = only_a = only_b = 0
    for seed in sorted(set(by_a) & set(by_b)):
        ca, cb = by_a[seed], by_b[seed]
        if ca.success and cb.success:
            both += 1
        elif ca.success:
            only_a += 1
        elif cb.success:
            only_b += 1
    return (both, only_a, only_b)


def grid_lines(res: "B.BenchResult", a: str, b: str) -> list[str]:
    """画配对表：每行一个 map_seed，两列分别是策略 a、策略 b 的 成/败。

    要求
    ----
    - 返回的每一行用这个格式，宽度和表头对齐：
      f" #{seed:<7}{'成' if ca.success else '败':>12}{'成' if cb.success else '败':>12}"
    - 顺序按 map_seed 升序。
    - 表头不在这里生成（main 里打印），这里只管数据行。

    返回
    ----
    list[str]
    """
    by_a = {c.map_seed: c for c in res.subset(policy=a) if c.suite == SUITE}
    by_b = {c.map_seed: c for c in res.subset(policy=b) if c.suite == SUITE}
    lines: list[str] = []
    for seed in sorted(set(by_a) & set(by_b)):
        ca, cb = by_a[seed], by_b[seed]
        lines.append(
            f" #{seed:<7}{'成' if ca.success else '败':>12}"
            f"{'成' if cb.success else '败':>12}"
        )
    return lines


# ==== 3. 主流程 ====


def main() -> int:
    print("=" * C.LINE_WIDTH)
    print(" 阶段 10 · 作业 5：真仿真 → JSON → 配对表 → McNemar")
    print("=" * C.LINE_WIDTH)

    try:
        t0 = time.perf_counter()
        res = run_two_policies(N_MAPS)
        print()
        print(f" 跑了 {len(res.cases)} 个回合、用时 {time.perf_counter() - t0:.1f} s"
              f"（{POLICY_A} 与 {POLICY_B} 各 {N_MAPS} 张，套件 {SUITE}）")

        back = roundtrip(res, OUT_JSON)
        print(f" JSON 落盘/读回：{OUT_JSON.relative_to(ROOT)}，"
              f"{OUT_JSON.stat().st_size} 字节，cases {len(res.cases)} → {len(back.cases)}")

        print()
        for name in (POLICY_A, POLICY_B):
            rate = back.rate(name, SUITE)
            print(f" {name:<10} {rate.text()}")

        print()
        print(" 配对表（同一行是同一张地图）")
        print(" " + "-" * (C.LINE_WIDTH - 2))
        print(f" {'seed':<8}{POLICY_A:>12}{POLICY_B:>12}")
        for line in grid_lines(back, POLICY_A, POLICY_B):
            print(line)

        both_n, only_a, only_b = paired_counts(back, POLICY_A, POLICY_B)
        print()
        print(" 2×2 计数（只有『一成一败』进 McNemar）")
        print(" " + "-" * (C.LINE_WIDTH - 2))
        print(f" 都成 {both_n}、只有 {POLICY_A} 成 (b={only_a})、"
              f"只有 {POLICY_B} 成 (c={only_b})")
        n_disc = only_a + only_b
        p_hand = S.mcnemar(only_a, only_b)[1]
        print(f" 不一致对 n=b+c={n_disc}；p={p_hand:.6f}")

        cmp = B.compare(back, POLICY_A, POLICY_B, suite=SUITE)
        print(f" compare()：only_a={cmp['only_a']}、only_b={cmp['only_b']}、"
              f"p={cmp['mcnemar_p']:.6f}、{cmp['diff_text']}")

        # ---- SELF CHECK（答案写在这里，别只写「是」） ----
        print()
        print(" SELF CHECK（答案写在这里，别只写「是」）")
        print(" " + "-" * (C.LINE_WIDTH - 2))

        print(f" 1) b={only_a}、c={only_b}、n={n_disc}。"
              f"如果 n=1（只跑 1 张图），p 最小能到多少？")
        print(f" 2) {POLICY_A} 的成功率区间是 {back.rate(POLICY_A, SUITE).text()}，"
              f"宽度 {back.rate(POLICY_A, SUITE).interval[1] - back.rate(POLICY_A, SUITE).interval[0]:.3f}。"
              f"这么宽的区间还能不能支持「比 {POLICY_B} 好」？")
        print(f" 3) JSON 读回来的 cases 与内存里的差 {abs(len(back.cases) - len(res.cases))} 个。"
              f"为什么不许手工拼 Case？")

        ok1 = len(back.cases) == len(res.cases)
        ok2 = int(cmp["only_a"]) == only_a and int(cmp["only_b"]) == only_b
        ok3 = abs(float(cmp["mcnemar_p"]) - p_hand) < 1e-12
        ok = ok1 and ok2 and ok3
        print()
        print(
            f" [{'PASS' if ok else 'FAIL'}] 判据：JSON 往返 cases 数相等"
            f"（{len(back.cases)} = {len(res.cases)}）；b/c 与 compare() 一致"
            f"（{only_a}/{only_b} vs {cmp['only_a']}/{cmp['only_b']}）；"
            f"p 误差 {abs(float(cmp['mcnemar_p']) - p_hand):.2e} < 1e-12"
        )
        return 0 if ok else 1
    except NotImplementedError as exc:  # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        print(" 提示：run_two_policies() 里先只跑一个策略，跑通再加第二个。")
        print("       卡住时看 stage10_eval/homework/HW10_提示.md 第 5 题。")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
