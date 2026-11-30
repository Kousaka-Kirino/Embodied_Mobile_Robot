"""
============================================================================
阶段 1 · 作业 6：种子与复现 —— 为什么不能用 hash(str)
============================================================================
目标
----
``mapgen`` 的注释里有一句很重的话：

    不能用内置 hash(str)，受 PYTHONHASHSEED 影响。

这句话不是在念经。踩了这个坑，症状是：**同一份代码、同一个种子，今天
生成的地图和明天的不一样**，而你自己那张图永远是对的 —— 错的是别人的
机器。这道题要你把这件事在跨进程的层面复现一次，然后换成稳定哈希。

原理
----
    Python 的 ``hash(str)`` 默认在每次启动时加盐（salt）：

        PYTHONHASHSEED 未设置 / =random  ->  每次进程的 hash 都不同
        PYTHONHASHSEED=0                 ->  关闭随机化（但仍然只在本机、
                                             本 Python 版本内有效）
        PYTHONHASHSEED=<整数 n>          ->  用 n 当盐，同 n 才一致

    于是 ``np.random.default_rng(hash("stage1/easy/0"))`` 派生出的种子
    每次都变，地图自然每次都变。而 CRC32（cyclic redundancy check）是
    一个纯函数：

        seed = crc32(key.encode("utf-8")) & 0x7FFFFFFF

    它不受进程、机器、PYTHONHASHSEED 影响，只取决于字符串本身。

运行
----
    python stage1_maps/homework/hw6_seed_reproducibility.py

产出
----
    终端：本进程里两种派生的取值、三个子进程（PYTHONHASHSEED=0/1/random）
          的结果对比、用它生成的地图是否一致
============================================================================
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import zlib

ROOT = pathlib.Path(__file__).resolve().parents[2]   # homework 是两级
sys.path.insert(0, str(ROOT))

from stage1_maps.mapgen import make_map

#: 三个「配置字符串」。真实项目里它们长这样：数据集/难度/索引 拼起来。
KEYS: tuple[str, ...] = (
    "emr/stage1/train/easy/0",
    "emr/stage1/train/easy/1",
    "emr/stage1/val/hard/1000",
)
#: 子进程要试的 PYTHONHASHSEED 取值。random 表示「不设，让 Python 自己加盐」。
HASHSEEDS: tuple[str, ...] = ("0", "1", "random")
#: 派生出的种子对 900 取模，落到 demo 区（9000..9099）之前的一个小范围里，
#: 保证生成的图小、快、可控。
SEED_MOD = 900
#: 生成地图时使用的难度。
MAP_DIFFICULTY = "easy"
#: 子进程里跑的探针：把两种派生和两张图的自由格数打成一行 JSON。
PROBE = """
import json, sys
sys.path.insert(0, {here!r})
import hw6_seed_reproducibility as h
from stage1_maps.mapgen import make_map
out = {{}}
for k in h.KEYS:
    out[k] = [h.seed_builtin(k), h.seed_stable(k)]
out["_free_builtin"] = int(make_map(h.seed_builtin(h.KEYS[0]) % h.SEED_MOD,
                                    h.MAP_DIFFICULTY).grid.free.sum())
out["_free_stable"] = int(make_map(h.seed_stable(h.KEYS[0]) % h.SEED_MOD,
                                   h.MAP_DIFFICULTY).grid.free.sum())
print(json.dumps(out))
"""


def seed_builtin(key: str) -> int:
    """用内置 ``hash`` 派生种子 —— **这是错误示范**，只为了让你看见它坏在哪。

    步骤提示：
        1. ``hash`` 只保证「同一进程内相同字符串的哈希相同」，不保证跨进程。
        2. 取低 31 位（``& 0x7FFFFFFF``）变成非负整数，喂给 numpy。
        3. 别在这里加 ``abs()``：``abs(hash(x))`` 在极小概率下仍可能重复，
           而且掩盖了「负数是正常输出」这个事实。

    自检：同一进程里连调两次，返回值必须相等；跨进程就不一定了。
    """
    raise NotImplementedError("请先实现 seed_builtin()")


def seed_stable(key: str) -> int:
    """用 CRC32 派生种子 —— 跨进程、跨机器、跨版本都稳定的纯函数。

    步骤提示：
        1. ``zlib.crc32(key.encode("utf-8"))``，注意先编码成 bytes。
        2. 结果取 ``& 0x7FFFFFFF``：crc32 是 32 位无符号，numpy 要的是
           非负整数（其实 int 也行，但统一成正数更好排查）。
        3. 想更「像哈希」可以用 ``hashlib.blake2b(digest_size=8)``，效果一样，
           只是慢一点。

    自检：对同一个 key 连调两次相等；跨进程也必须相等。
    """
    raise NotImplementedError("请先实现 seed_stable()")


def run_probe(hashseed: str) -> dict[str, object]:
    """起一个子进程跑 ``PROBE``，返回解析后的字典。"""
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    if hashseed != "random":
        env["PYTHONHASHSEED"] = hashseed
    else:
        env.pop("PYTHONHASHSEED", None)
    here = str(pathlib.Path(__file__).resolve().parent)
    proc = subprocess.run(
        [sys.executable, "-c", PROBE.format(here=here)],
        cwd=str(ROOT), env=env, capture_output=True, text=True, encoding="utf-8",
        check=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def main() -> int:
    print("=" * 78)
    print(" 作业 6：种子与复现 —— 为什么不能用 hash(str)")
    print("=" * 78)
    try:
        # ---- 1. 本进程里的两种派生 ----
        base = {k: (seed_builtin(k), seed_stable(k)) for k in KEYS}
        print("  1. 本进程内的派生结果")
        for k in KEYS:
            b, s = base[k]
            print(f"     {k:<32} hash={b:>12}  crc32={s:>12}  -> "
                  f"取模后 {b % SEED_MOD:>4} / {s % SEED_MOD:>4}")

        # ---- 2. 三个子进程：0 / 1 / random ----
        runs = {hs: run_probe(hs) for hs in HASHSEEDS}
        print("\n  2. 三个子进程（PYTHONHASHSEED=0 / 1 / 未设置）")
        print("     key                              hash: 0 / 1 / random      "
              "crc32: 0 / 1 / random")
        n_hash_unstable = 0
        n_crc_unstable = 0
        for k in KEYS:
            hvals = [int(runs[hs][k][0]) for hs in HASHSEEDS]
            cvals = [int(runs[hs][k][1]) for hs in HASHSEEDS]
            if len(set(hvals)) > 1:
                n_hash_unstable += 1
            if len(set(cvals)) > 1:
                n_crc_unstable += 1
            print(f"     {k:<32} {hvals[0]:>11} {hvals[1]:>11} {hvals[2]:>11}   "
                  f"{cvals[0]:>11} {cvals[1]:>11} {cvals[2]:>11}")

        # ---- 3. 后果：同一串配置，生成出不同的地图 ----
        free_b = [int(runs[hs]["_free_builtin"]) for hs in HASHSEEDS]
        free_s = [int(runs[hs]["_free_stable"]) for hs in HASHSEEDS]
        print("\n  3. 用它生成同一张图（key[0]，难度 easy），自由格数：")
        print(f"     hash 派生  : {free_b}  一致={len(set(free_b)) == 1}")
        print(f"     crc32 派生 : {free_s}  一致={len(set(free_s)) == 1}")

        # ---- 4. 结论 ----
        ok = (n_hash_unstable == len(KEYS) and n_crc_unstable == 0
              and len(set(free_s)) == 1)
        print(f"\n  判据：hash 在 3 个进程里全部抖动 且 crc32 全部一致 ｜ "
              f"{'[PASS]' if ok else '[FAIL]'}")
        print(f"      hash 抖动 {n_hash_unstable}/{len(KEYS)} 个 key，"
              f"crc32 抖动 {n_crc_unstable}/{len(KEYS)} 个 key")
        if not ok:
            return 1
    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        print("  提示：seed_stable 用 zlib.crc32(key.encode('utf-8')) & 0x7FFFFFFF")
        return 1

    print("-" * 78)
    print(" SELF CHECK（答案写在这里，别只写「是」）")
    print("  1. 为什么 PYTHONHASHSEED=0 也不能拿来当「可复现」的方案？")
    print("  2. crc32 只改一个字符（easy/0 -> easy/1），派生出的种子会「相邻」吗？")
    print("  3. 如果训练集用 train 种子、测试集用 test 种子，该从哪一级派生，才不会撞车？")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
