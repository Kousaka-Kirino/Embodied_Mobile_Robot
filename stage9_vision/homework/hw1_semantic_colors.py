"""==============================================================================
阶段 9 · 作业 1：五种颜色，五个名字
==============================================================================

目标
----
把语义 id 变成能看的颜色，再回答三个问题：

1. 验证集里每一类各占多少像素？
2. 相机拍到的平均颜色离「基色」有多远（成像扰动到底有多大）？
3. 模型最常把哪一类认成哪一类？

原理
----
颜色是 ``camera.SEM_RGB`` 那张表，占比是一次 ``bincount``：

    share[c] = #{pixel == c} / (H · W · N)

平均颜色是**按类别分组求均值**，不是对整张图求均值：

    mean[c] = mean( pixel | label == c )

「最容易混淆的一对」不是看混淆矩阵里最大的那一格——那一格永远是「空→空」
（背景占八成）。要先按**真值行归一**：

    rate[i→j] = C[i, j] / Σ_j C[i, j]

它回答的是「第 i 类里有多大比例被认成了 j」。家具的召回决定了车会不会
撞椅子，所以这一行比 mIoU 更值得盯。

运行
----
    python stage9_vision/homework/hw1_semantic_colors.py

产出
----
终端：
    1) 5 行「id / 名称 / 基色 / 占比 / 平均 RGB / 通道偏差」表
    2) 3 行「最容易混淆的对」，带像素数与占比
    3) 一条 [PASS] 判据行与三问 SELF CHECK
"""
from __future__ import annotations

import pathlib
import sys
import unicodedata

ROOT = pathlib.Path(__file__).resolve().parents[2]      # homework 是两级
sys.path.insert(0, str(ROOT))

import numpy as np

from stage0_env.config import SEM_CLASSES, SEM_NAMES
from stage2_perception.camera import SEM_RGB
from stage9_vision.dataset import VAL_SEEDS, build_samples
from stage9_vision.model import confusion, load_weights, predict

# ==== 1. 常量 ====
#: 验证集地图种子：1000–1999 是 val 区，这里只用前 8 张。
VAL = list(VAL_SEEDS)
#: 每张图取 4 个位姿，再截前 24 张——和 verify_stage9 第 7 项用的是同一批。
PER_MAP = 4
#: 判据：每类平均 RGB 与基色的平均通道偏差上限（和验收第 2 项同口径）。
COLOR_TOL = 40.0
#: 判据：家具召回。它低于 1 就意味着「有的椅子没被看见」。
FURNITURE_RECALL_MIN = 0.95
#: 「最容易混淆」看前几名。
TOP_K = 3


# ==== 2. 待实现 ====
def class_share(sems: np.ndarray, *, n_classes: int = SEM_CLASSES) -> np.ndarray:
    """每一类的像素占比，形状 ``(n_classes,)``，和恰好是 1。

    要求
    ----
    - ``sems`` 是 ``(N, H, W)`` 的 uint8；返回 float64；
    - 用一次 ``np.bincount(sems.ravel(), minlength=n_classes)``，不要写五层循环；
    - 除以总像素数，不是除以 N。
    """
    raise NotImplementedError("请先实现 class_share()")


def mean_color(
    rgbs: np.ndarray, sems: np.ndarray, *, n_classes: int = SEM_CLASSES
) -> np.ndarray:
    """每一类的平均 RGB，形状 ``(n_classes, 3)``。

    要求
    ----
    - ``rgbs`` 是 ``(N, H, W, 3)`` 的 uint8，``sems`` 是 ``(N, H, W)``；
    - 某一类一个像素都没有时，那一行填 ``nan``（不要填 0，0 是黑色，会骗人）；
    - 结果是**按类别**分的均值：先把 ``(N, H, W)`` 摊平成 ``(N·H·W,)`` 再用布尔掩码。
    """
    raise NotImplementedError("请先实现 mean_color()")


def confusion_pairs(
    conf: np.ndarray, *, top: int = TOP_K, min_pixels: int = 30
) -> list[tuple[int, int, int, float]]:
    """最容易被混淆的 ``top`` 对，按「真值行归一」的占比降序。

    返回 ``[(真值类, 预测类, 像素数, 占比), ...]``。要求
    ----
    - 先 ``np.fill_diagonal(off, 0)`` 把对角线挖掉（否则第一名永远是「空→空」）；
    - 占比的分母是**这一类的总像素数**（``conf[i].sum()``），不是全图；
    - 只保留真值像素数 ``>= min_pixels`` 的类（2 个像素的类能凑出 100% 的假榜首）。
    """
    raise NotImplementedError("请先实现 confusion_pairs()")


def recall_per_class(conf: np.ndarray) -> np.ndarray:
    """每一类的召回 ``C[i, i] / C[i].sum()``，形状 ``(n_classes,)``；没像素的类填 nan。"""
    raise NotImplementedError("请先实现 recall_per_class()")


# ==== 3. 主流程 ====
def pad(text: str, width: int) -> str:
    """按显示宽度左对齐（中文占两格，``str.ljust`` 会算错）。不用你写。"""
    wide = sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)
    return text + " " * max(0, width - wide)


def main() -> int:
    print("=" * 78)
    print(" 作业 1：五种颜色，五个名字")
    print("=" * 78)
    print()

    try:
        samples = build_samples(VAL, per_map=PER_MAP)[:24]
        sems = np.stack([s.sem for s in samples])
        rgbs = np.stack([s.rgb for s in samples])
        n, h, w = sems.shape
        print(f" 验证集 {n} 张（{len(VAL)} 张地图 × {PER_MAP} 个位姿，取前 {n} 张），"
              f"每张 {h}×{w}，共 {n * h * w:,} 个像素")
        print(" 类别：" + "  ".join(f"{SEM_NAMES[c]}={c}" for c in range(SEM_CLASSES)))
        print()

        model = load_weights()
        pred = predict(model, rgbs)
        conf = confusion(pred, sems)

        shares = class_share(sems)
        colors = mean_color(rgbs, sems)
        recalls = recall_per_class(conf)

        # ---- 3.1 五类各占多少、颜色离基色多远 ----
        print("  " + pad("id", 3) + pad("名称", 7) + pad("基色 RGB", 16)
              + pad("占比", 9) + pad("平均 RGB", 21) + "通道偏差")
        print("  " + "-" * 70)
        devs = []
        for c in range(SEM_CLASSES):
            base = np.asarray(SEM_RGB[c], dtype=float)
            if np.isnan(colors[c, 0]):
                dev = float("nan")
                mean_txt = "       (nan)"
            else:
                dev = float(np.abs(colors[c] - base).mean())
                mean_txt = (f"({colors[c, 0]:5.1f},{colors[c, 1]:5.1f},"
                            f"{colors[c, 2]:5.1f})")
            devs.append(dev)
            base_txt = f"({base[0]:3.0f},{base[1]:3.0f},{base[2]:3.0f})"
            print("  " + pad(str(c), 3) + pad(SEM_NAMES[c], 7) + pad(base_txt, 16)
                  + pad(f"{shares[c] * 100:.2f}%", 9) + pad(mean_txt, 21) + f"{dev:8.2f}")
        devs_arr = np.asarray(devs, dtype=float)
        worst_dev = float(np.nanmax(devs_arr))
        print(f"  占比之和 = {shares.sum():.12f}（必须是 1）；"
              f"最大通道偏差 {worst_dev:.2f}（判据 ≤ {COLOR_TOL:.0f}）")
        print()

        # ---- 3.2 最容易被混淆的三对 ----
        pair_all = confusion_pairs(conf, top=6)
        pairs = pair_all[:TOP_K]
        print(f"  最容易混淆的 {TOP_K} 对（按真值行归一，分母是该类像素数）")
        print("  " + pad("真值", 7) + pad("→ 预测", 8) + pad("像素数", 9)
              + pad("占该类", 10) + "该类总数")
        print("  " + "-" * 70)
        for i, j, cnt, rate in pairs:
            tot = int(conf[i].sum())
            print("  " + pad(SEM_NAMES[i], 7) + pad(SEM_NAMES[j], 8)
                  + pad(str(cnt), 9) + pad(f"{rate * 100:.2f}%", 10) + f"{tot:>8d}")
        print()

        # ---- 3.3 家具召回：决定撞不撞的那一个数 ----
        fur_recall = float(recalls[2])
        print(f"  家具召回 {fur_recall:.4f} = {int(conf[2, 2])} / {int(conf[2].sum())}"
              f"（判据 ≥ {FURNITURE_RECALL_MIN:.2f}）")
        print(f"  行人召回 {float(recalls[3]):.4f}；目标区召回 {float(recalls[4]):.4f}"
              f"（只有 {int(conf[4].sum())} 个像素，见 SELF CHECK 第 3 问）")
        print()

        present = [c for c in range(SEM_CLASSES) if conf[c].sum() > 0]
        ok = (len(present) == SEM_CLASSES
              and abs(shares.sum() - 1.0) <= 1e-12
              and worst_dev <= COLOR_TOL
              and fur_recall >= FURNITURE_RECALL_MIN)
        empty_to_fur = next(p for p in pair_all if p[0] == 0 and p[1] == 2)
        print(" SELF CHECK（答案写在这里，别只写「是」）")
        print(f"  1. 哪一类最容易被混淆？{SEM_NAMES[pairs[0][0]]}→{SEM_NAMES[pairs[0][1]]}，"
              f"占该类 {pairs[0][3] * 100:.1f}%（{pairs[0][2]}/{int(conf[pairs[0][0]].sum())}）。"
              f"但真正会害人的是「空→家具」：{empty_to_fur[2]} 个格子被认成家具"
              f"（只占空地的 {empty_to_fur[3] * 100:.2f}%，绝对数却是目标区全部像素的 "
              f"{empty_to_fur[2] / int(conf[4].sum()):.1f} 倍）——§7 的幻影墙就是它们。"
              f"谈「容易混淆」必须同时看比例和绝对数。")
        print(f"  2. 平均 RGB 的偏差最大是 {worst_dev:.2f}，来自"
              f"{SEM_NAMES[int(np.nanargmax(devs_arr))]}：它只有 "
              f"{shares[int(np.nanargmax(devs_arr))] * 100:.2f}% 的像素、又总贴在墙和家具边上，"
              f"抗锯齿把红色和背景混在一起，均值就偏；「空」占 {shares[0] * 100:.2f}%，"
              f"偏差 {devs_arr[0]:.2f} 也主要来自贴着墙的那一圈，纯空地的均值本来几乎等于基色。")
        print(f"  3. 目标区 IoU 只有 0.05，是模型差吗？验证集 24 张里只有 2 张有目标区像素"
              f"（共 {int(conf[4].sum())} 个，占 {shares[4] * 100:.2f}%），其余 22 张它都在 3 m 视场外——"
              f"样本少到学不会，但它不参与「绕椅子」这件事（README §4.3）。")
        print()
        print(f" [{'PASS' if ok else 'FAIL'}] 判据：五类都出现（{len(present)}/5）；"
              f"占比和 |{shares.sum():.6f} − 1| ≤ 1e-12；最大通道偏差 "
              f"{worst_dev:.2f} ≤ {COLOR_TOL:.0f}；家具召回 {fur_recall:.4f} "
              f"≥ {FURNITURE_RECALL_MIN:.2f}")
        return 0 if ok else 1

    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        print(" 提示：三个函数都只需要一两行 numpy。先看 ``class_share`` 的 docstring，"
              "再想「为什么分母是 H·W·N 而不是 N」。")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
