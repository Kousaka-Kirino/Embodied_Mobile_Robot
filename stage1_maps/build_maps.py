"""
阶段 1 · 离线批量造图：把地图缓存到磁盘。

训练时每个 episode 都要一张地图。如果每步都现造，800 张 × 10 毫秒的训练
会变成 800 × 10 毫秒的等待 —— 而且真正的代价不是时间，是**不可复现性**：
训练日志里的「第 41 个 episode 用的什么地图」将无迹可查。

所以生成的图一律存盘，用「种子命名」，谁都能重建出来。

用法::

    python stage1_maps/build_maps.py                # 训练集 200 张 × 4 档
    python stage1_maps/build_maps.py --benchmark    # 另加 4 个评测 suite（各 50 张）
    python stage1_maps/build_maps.py --force        # 全部重建（改了生成器才需要）
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stage0_env.config import BENCHMARK, DIFFICULTIES, N_TRAIN_MAPS, SPLITS  # noqa: E402
from stage1_maps.mapgen import build_cache, cache_path  # noqa: E402

STAGE_DIR = pathlib.Path(__file__).resolve().parent


def _build_one(difficulty: str, n: int, start_seed: int, force: bool) -> tuple[float, float]:
    path = cache_path(difficulty, n, STAGE_DIR, start_seed=start_seed)
    if path.exists() and not force:
        kb = path.stat().st_size / 1024
        print(f"  [OK] {difficulty:<8s} s{start_seed:<5d} n={n:<3d} 已有缓存 {kb:6.1f} KB")
        return 0.0, kb
    t0 = time.perf_counter()
    build_cache(difficulty, n, STAGE_DIR, start_seed=start_seed, verbose=False)
    dt = time.perf_counter() - t0
    kb = path.stat().st_size / 1024
    print(f"  [OK] {difficulty:<8s} s{start_seed:<5d} n={n:<3d} {dt:5.1f} s  {dt/n*1000:5.1f} ms/图  {kb:6.1f} KB")
    return dt, kb


def main() -> int:
    ap = argparse.ArgumentParser(description="批量生成并缓存地图")
    ap.add_argument("--n", type=int, default=N_TRAIN_MAPS, help=f"每档训练图数量（默认 {N_TRAIN_MAPS}）")
    ap.add_argument("--benchmark", action="store_true", help="同时生成四个评测 suite")
    ap.add_argument("--force", action="store_true", help="忽略已有缓存，全部重建")
    ap.add_argument("--only", default="", help="只造某一档，例如 --only hard")
    args = ap.parse_args()

    diffs = [args.only] if args.only else list(DIFFICULTIES)
    for d in diffs:
        if d not in DIFFICULTIES:
            print(f"[XX] 未知难度 {d!r}，可选 {DIFFICULTIES}")
            return 2

    train_start = SPLITS["train"][0]
    print("=" * 78)
    print(f"阶段 1 · 造图：训练集 {args.n} 张/档，种子从 {train_start} 开始")
    print("=" * 78)
    t_all = time.perf_counter()
    total_kb = 0.0
    for d in diffs:
        _, kb = _build_one(d, args.n, train_start, args.force)
        total_kb += kb

    if args.benchmark:
        print("-" * 78)
        print("评测 suite（test 区间，跑之前不要动）")
        for name, cfg in BENCHMARK.items():
            if args.only and cfg["difficulty"] != args.only:
                continue
            _, kb = _build_one(cfg["difficulty"], cfg["count"], cfg["start"], args.force)
            total_kb += kb
            print(f"        └─ {name}")

    print("-" * 78)
    print(f"完成，总耗时 {time.perf_counter()-t_all:.1f} s，磁盘占用 {total_kb/1024:.2f} MB")
    print(f"缓存目录 {STAGE_DIR / 'outputs' / '_cache'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
