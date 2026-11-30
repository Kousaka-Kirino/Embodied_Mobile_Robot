"""==============================================================================
阶段 9 · 作业 2：把 mIoU 手算一遍
==============================================================================

目标
----
不调用 ``model.iou_per_class`` / ``model.mean_iou``，自己从预测图和真值图
算出一张混淆矩阵、五个 IoU、一个 mIoU、一个像素准确率，再和库里的函数
逐位对照（判据：差 ≤ 1e-9，实际应该是 0.0）。

原理
----
混淆矩阵 ``C[i, j]``：真值是 ``i``、被预测成 ``j`` 的像素个数。

    C[i, j] = #{ pixel : target == i 且 pred == j }

一次 ``bincount`` 就能算完，不用双重循环：把 ``target * 5 + pred`` 摊平后
统计，再 ``reshape(5, 5)``。

逐类 IoU 的分母不是「行和」，是三个数的和：

    IoU[i] = TP / (TP + FP + FN)
           = C[i, i] / (C[i, :].sum() + C[:, i].sum() - C[i, i])

    mIoU   = mean_i IoU[i]        （某一类一个像素都没有时，那一类不参与）
    acc    = Σ_i C[i, i] / Σ C

mIoU 是所有类**等权**平均，所以只有 163 个像素的「目标区」和占了八成的
「空」是同一票——这就是 0.719 里那个 0.049 为什么能把总分拉下来。

运行
----
    python stage9_vision/homework/hw2_iou_by_hand.py

产出
----
终端：
    1) 5×5 混淆矩阵（行是真值，列是预测，对角线加 *）
    2) 5 行「类 / 对角 / 行和 / 列和 / 分母 / 手算 IoU / 库 IoU / 差」表
    3) 三条对照：mIoU、剔除目标区后的 mIoU、像素准确率，各带差值
"""
from __future__ import annotations

import pathlib
import sys
import unicodedata

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np

from stage0_env.config import SEM_CLASSES, SEM_NAMES
from stage9_vision.dataset import VAL_SEEDS, build_samples
from stage9_vision.model import (
    confusion,
    iou_per_class,
    load_weights,
    mean_iou,
    pixel_accuracy,
    predict,
)

# ==== 1. 常量 ====
#: 和 verify_stage9 第 7 项同一批 24 张。
VAL = list(VAL_SEEDS)
PER_MAP = 4
#: 判据：手算与库函数的差。两者都是浮点累加 + 除法，应当逐位相同。
DIFF_TOL = 1e-9
#: 判据：mIoU 的合理区间（验收第 7 项的判据是 ≥ 0.60）。
MIOU_LO, MIOU_HI = 0.60, 0.80
#: 判据：把目标区剔掉以后，mIoU 至少要涨这么多，否则说明短板不在目标区。
IGNORE_GAIN = 0.15


# ==== 2. 待实现 ====
def confusion_by_hand(
    pred: np.ndarray, target: np.ndarray, *, n_classes: int = SEM_CLASSES
) -> np.ndarray:
    """从两张标签图算 ``(n_classes, n_classes)`` 的混淆矩阵。

    要求
    ----
    - ``pred`` / ``target`` 都是 ``(N, H, W)`` 的 uint8；
    - 用 ``np.bincount(target * n + pred, minlength=n * n)`` 一次算完，不许双重循环；
    - 返回值是 int64，``reshape(n, n)``，行是真值、列是预测。
    """
    raise NotImplementedError("请先实现 confusion_by_hand()")


def iou_from_confusion(conf: np.ndarray) -> np.ndarray:
    """逐类 IoU，形状 ``(n_classes,)``；某一类在真值与预测里都没出现时填 ``nan``。

    要求
    ----
    - 分母是 ``行和 + 列和 − 对角``，不是行和；
    - 用 ``np.errstate`` 或先算 mask，别让 0/0 的 warning 污染终端输出。
    """
    raise NotImplementedError("请先实现 iou_from_confusion()")


def miou_from_confusion(conf: np.ndarray, *, ignore: tuple[int, ...] = ()) -> float:
    """``ignore`` 里的类不参与平均；其余类取 ``nanmean``。

    要求
    ----
    - 用 ``np.nanmean``，不要用 ``np.mean``（缺席的类是 nan，会把结果变成 nan）；
    - ``ignore`` 是类 id 的元组，比如 ``(4,)`` 表示剔除目标区。
    """
    raise NotImplementedError("请先实现 miou_from_confusion()")


def accuracy_from_confusion(conf: np.ndarray) -> float:
    """像素准确率 = 对角和 / 总和。"""
    raise NotImplementedError("请先实现 accuracy_from_confusion()")


# ==== 3. 主流程 ====
def pad(text: str, width: int) -> str:
    """按显示宽度左对齐（中文占两格）。不用你写。"""
    wide = sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)
    return text + " " * max(0, width - wide)


def main() -> int:
    print("=" * 78)
    print(" 作业 2：把 mIoU 手算一遍")
    print("=" * 78)
    print()

    try:
        samples = build_samples(VAL, per_map=PER_MAP)[:24]
        sems = np.stack([s.sem for s in samples])
        rgbs = np.stack([s.rgb for s in samples])
        model = load_weights()
        pred = predict(model, rgbs)
        print(f" 验证集 {len(samples)} 张，每张 {sems.shape[1]}×{sems.shape[2]}，"
              f"共 {sems.size:,} 个像素")
        print()

        conf = confusion_by_hand(pred, sems)
        conf_lib = confusion(pred, sems)

        # ---- 3.1 混淆矩阵 ----
        print(" 混淆矩阵 C[真值, 预测]（对角线加 * 号）")
        print("   " + pad("真值\\预测", 12) + "".join(pad(SEM_NAMES[j], 10)
                                                     for j in range(SEM_CLASSES))
              + pad("行和", 10))
        print("   " + "-" * 72)
        for i in range(SEM_CLASSES):
            cells = ""
            for j in range(SEM_CLASSES):
                mark = "*" if i == j else " "
                cells += pad(f"{conf[i, j]}{mark}", 10)
            print("   " + pad(SEM_NAMES[i], 12) + cells + pad(str(int(conf[i].sum())), 10))
        print()

        # ---- 3.2 逐类 IoU ----
        iou_hand = iou_from_confusion(conf)
        iou_lib = iou_per_class(conf_lib)
        print(" 逐类 IoU：分母 = 行和 + 列和 − 对角（TP+FP+FN）")
        print("   " + pad("类", 9) + pad("对角", 10) + pad("行和", 10) + pad("列和", 10)
              + pad("分母", 10) + pad("手算", 10) + pad("库", 10) + "差")
        print("   " + "-" * 72)
        for c in range(SEM_CLASSES):
            diag = int(conf[c, c])
            row = int(conf[c].sum())
            col = int(conf[:, c].sum())
            print("   " + pad(SEM_NAMES[c], 9) + pad(str(diag), 10) + pad(str(row), 10)
                  + pad(str(col), 10) + pad(str(row + col - diag), 10)
                  + pad(f"{iou_hand[c]:.6f}", 10) + pad(f"{iou_lib[c]:.6f}", 10)
                  + f"{abs(iou_hand[c] - iou_lib[c]):.1e}")
        print()

        # ---- 3.3 三个总分 ----
        m_hand = miou_from_confusion(conf)
        m_lib = mean_iou(conf_lib)
        m_ignore = miou_from_confusion(conf, ignore=(4,))
        m_ignore_lib = mean_iou(conf_lib, ignore=(4,))
        acc_hand = accuracy_from_confusion(conf)
        acc_lib = pixel_accuracy(conf_lib)
        share0 = float(conf[0].sum()) / float(conf.sum())
        print(f" mIoU（五类等权）      手算 {m_hand:.9f}   库 {m_lib:.9f}   "
              f"差 {abs(m_hand - m_lib):.1e}")
        print(f" mIoU（剔除目标区）    手算 {m_ignore:.9f}   库 {m_ignore_lib:.9f}   "
              f"差 {abs(m_ignore - m_ignore_lib):.1e}")
        print(f" 像素准确率            手算 {acc_hand:.9f}   库 {acc_lib:.9f}   "
              f"差 {abs(acc_hand - acc_lib):.1e}")
        print(f" 混淆矩阵本身          最大差 {int(np.abs(conf - conf_lib).sum())} 个像素"
              f"（矩阵是整数，差必须是 0）")
        print()

        d_iou = float(np.nanmax(np.abs(iou_hand - iou_lib)))
        d_m = max(abs(m_hand - m_lib), abs(m_ignore - m_ignore_lib), abs(acc_hand - acc_lib))
        d_c = int(np.abs(conf - conf_lib).sum())
        ok = (d_c == 0 and d_iou <= DIFF_TOL and d_m <= DIFF_TOL
              and MIOU_LO <= m_hand <= MIOU_HI
              and (m_ignore - m_hand) >= IGNORE_GAIN)
        print(" SELF CHECK（答案写在这里，别只写「是」）")
        print(f"  1. 手算和库函数差多少？混淆矩阵差 {d_c} 个像素、IoU 最大差 {d_iou:.1e}、"
              f"总分最大差 {d_m:.1e}——两者是同一套定义，差只可能来自浮点顺序，"
              f"这里连浮点顺序都一样（bincount 是整数）。")
        print(f"  2. 为什么 mIoU {m_hand:.4f} 比像素准确率 {acc_hand:.4f} 低这么多？"
              f"准确率被 {share0:.2%} 的「空」撑起来了：就算把五类全猜成空，准确率也有 {share0:.2f}；"
              f"mIoU 是五类等权的均值，{SEM_NAMES[4]}只有 {iou_hand[4]:.4f}，"
              f"它一票就把总分从 {m_ignore:.4f} 拉到 {m_hand:.4f}"
              f"（差 {m_ignore - m_hand:.4f}）。")
        print(f"  3. 剔除目标区后 {m_ignore:.4f}，涨了 {m_ignore - m_hand:.4f}——"
              f"它到底该不该剔？不该：目标区不参与避障（规划只问「哪里不能走」），"
              f"但把它剔掉再报数，就是拿掉短板给自己看。README §4.3 给的做法是"
              f"「如实报 0.049，并说明它为什么低」，不是「剔掉再报 0.887」。")
        print()
        print(f" [{'PASS' if ok else 'FAIL'}] 判据：混淆矩阵差 = 0；IoU/总分差 ≤ {DIFF_TOL:.0e}"
              f"（实测 {max(d_iou, d_m):.1e}）；mIoU ∈ [{MIOU_LO:.2f}, {MIOU_HI:.2f}]"
              f"（{m_hand:.4f}）；剔除目标区后涨幅 {m_ignore - m_hand:.4f} ≥ {IGNORE_GAIN:.2f}")
        return 0 if ok else 1

    except NotImplementedError as exc:          # 唯一允许的 try/except
        print(f" 还没做完：{exc}")
        print(" 提示：四个函数都只用 numpy。``confusion_by_hand`` 一行 bincount + reshape；"
              "``iou_from_confusion`` 先算 row_sum、col_sum，再套 TP/(TP+FP+FN)。")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
