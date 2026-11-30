"""全仓验收总控：按顺序跑 13 个阶段的 verify 脚本，汇总成一张表。

用法：
    python verify_all.py              # 跑全部
    python verify_all.py --only 0 4 7 # 只跑指定阶段
    python verify_all.py --keep-going # 某个阶段失败也继续（默认就是继续）

退出码：0 = 全部通过；1 = 有阶段失败；3 = 环境缺依赖。
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable

# 阶段号 → (模块名, 额外参数, 期望项数)
STAGES: dict[int, tuple[str, list[str], int]] = {
    0: ("stage0_env.verify_stage0", [], 12),
    1: ("stage1_maps.verify_stage1", [], 13),
    2: ("stage2_perception.verify_stage2", [], 14),
    3: ("stage3_control.verify_stage3", [], 27),
    4: ("stage4_astar.verify_stage4", [], 16),
    5: ("stage5_dwa.verify_stage5", [], 30),
    6: ("stage6_env.verify_stage6", [], 20),
    7: ("stage7_ppo.verify_stage7", [], 14),
    8: ("stage8_dynamic.verify_stage8", [], 15),
    9: ("stage9_vision.verify_stage9", [], 18),
    10: ("stage10_eval.verify_stage10", [], 18),
    11: ("stage11_webots.verify_stage11", ["--dry-run"], 18),
    12: ("stage12_language.verify_stage12", [], 21),
}

# 两种汇总行都要认：阶段 5–12 打「总计 N 项，失败 M 项」，阶段 0–4 打「合计: N PASS / M FAIL」。
# 都认不出来时退回「数 [PASS]/[FAIL] 标记」，免得一张表里出现「0 过 / 0 败」这种看起来没跑的数字。
TOTAL_RE = re.compile(r"总计\s*(\d+)\s*项[，,]\s*失败\s*(\d+)\s*项")
LEGACY_RE = re.compile(r"合计[:：]\s*(\d+)\s*PASS\s*/\s*(\d+)\s*FAIL")
PASS_RE = re.compile(r"^\s*\[PASS\]", re.MULTILINE)
FAIL_RE = re.compile(r"^\s*\[FAIL\]", re.MULTILINE)


def parse_counts(output: str, returncode: int) -> tuple[int, int]:
    """从输出里数出 (通过, 失败)。三套格式依次尝试。"""
    m = TOTAL_RE.search(output) or LEGACY_RE.search(output)
    if m:
        total, failed = int(m.group(1)), int(m.group(2))
        return total - failed, failed
    n_pass = len(PASS_RE.findall(output))
    n_fail = len(FAIL_RE.findall(output))
    if n_pass or n_fail:
        return n_pass, n_fail
    return 0, int(returncode != 0)


def run_one(stage: int) -> tuple[int, int, float, int]:
    """返回 (通过项数, 失败项数, 墙钟秒, 退出码)。"""
    module, extra, _ = STAGES[stage]
    cmd = [PY, "-m", module, *extra]
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    dt = time.perf_counter() - t0
    passed, failed = parse_counts((proc.stdout or "") + (proc.stderr or ""), proc.returncode)
    return passed, failed, dt, proc.returncode


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", type=int, default=None)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    stages = sorted(STAGES) if args.only is None else sorted(set(args.only))
    bad = []
    print("=" * 78)
    print("全仓验收：13 个阶段")
    print("=" * 78)
    print(f"{'阶段':<6}{'通过':>6}{'失败':>6}{'耗时':>10}  模块")
    print("-" * 78)

    t_all = time.perf_counter()
    for s in stages:
        module, extra, expected = STAGES[s]
        passed, failed, dt, code = run_one(s)
        flag = "OK" if failed == 0 and code == 0 else "XX"
        note = "" if passed == expected else f"  ← 期望 {expected} 项，实际 {passed} 项"
        print(
            f"{s:>3} {flag:<3}{passed:>6}{failed:>6}{dt:>9.1f}s  {module}{note}",
            flush=True,
        )
        if failed or code != 0:
            bad.append((s, passed, failed, code))
        elif passed != expected:
            # 项数对不上也是问题：说明有人删了检查项、或汇总行坏了
            bad.append((s, passed, failed, code))

    total = time.perf_counter() - t_all
    print("-" * 78)
    if bad:
        for s, passed, failed, code in bad:
            why = f"退出码 {code}" if code != 0 else "项数与期望不符"
            print(f"[FAIL] 阶段 {s}：{passed} 过 / {failed} 败（{why}）")
        print(f"总计 {len(stages)} 个阶段，{len(bad)} 个未通过，墙钟 {total:.1f} s")
        return 1
    print(f"总计 {len(stages)} 个阶段全部通过，墙钟 {total:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
