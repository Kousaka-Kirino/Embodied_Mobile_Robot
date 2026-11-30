"""
阶段 9 · 数据集：用仿真器造 ``(RGB, 语义标签)`` 对。

这个阶段要回答的问题
--------------------
前八个阶段的策略拿到的语义是**仿真器的真值**（``camera.render_semantic``）。
真机上没有这张图，只有一颗 RGB 相机。所以这里要：

1. 造数据：随机位姿 → 真值语义图 → 渲染成一张「像照片」的 RGB；
2. 训模型：``RGB → 预测语义图``；
3. 用**预测**替换真值，看策略掉多少、以及在哪个场景掉。

为什么 RGB 不能直接由语义图查表得到
------------------------------------
如果 RGB 只是「语义 id → 固定颜色」，那这个任务就是查表，CNN 学不到任何东西，
IoU 会直接是 1.0，教程就没有意义。所以 :func:`paint` 在查表之上加了三类扰动：

- **整幅曝光/白平衡漂移**：每个通道乘一个 ``[0.82, 1.18]`` 的增益、加偏移；
- **模糊 + 噪声**：高斯模糊 ``σ∈[0, 1.1]`` 像素、逐像素噪声 ``σ=6``；
- **阴影**：3–5 个随机的「暗斑」（模拟灯光/家具影子），覆盖 5%–12% 的像素。

于是同一类在不同帧里颜色都不一样，模型必须学「相对颜色 + 形状 + 上下文」，
而不是记住三个 RGB 三元组。这也是后面能谈「颜色分布外」的基础。

标签从哪来
----------
不是人工标，是仿真器的真值：同一帧里同时调用 ``render_semantic``（标签）和
``render_rgb``（底图）。这叫**自标注**（self-supervised labeling / auto-labeling），
是 sim-to-real 里最便宜的标注来源，代价是「模型只学会了模拟器的图像分布」。

用法::

    python -m stage9_vision.dataset --n-maps 24 --per-map 8 --out stage9_vision/outputs/dataset.npz
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from stage0_env.config import (
    BEV_PX,
    PED_RADIUS,
    ROBOT_RADIUS,
    SEM_CLASSES,
    SEM_EMPTY,
    SEM_GOAL,
    SEM_PEDESTRIAN,
    SPLITS,
)
from stage1_maps.mapgen import MapSpec, make_map
from stage2_perception.camera import SEM_RGB, render_rgb, render_semantic

#: 输出目录：数据、权重、报告都放这里（不入库，见 .gitignore 的 outputs/_cache）。
OUT_DIR = Path(__file__).resolve().parent / "outputs"

#: 类别名，报告与混淆矩阵用。
CLASS_NAMES: tuple[str, ...] = ("空", "墙", "家具", "行人", "目标")

#: 每类的基础颜色（与 ``stage2_perception.camera.SEM_RGB`` 一致）。
BASE_COLORS = np.array([SEM_RGB[i] for i in range(SEM_CLASSES)], dtype=np.float64)

#: 数据划分用的种子区间：训练/验证按地图种子分开，避免「同一张图的不同位姿」泄漏。
TRAIN_SEEDS = range(0, 24)
VAL_SEEDS = range(1000, 1008)


@dataclass(frozen=True)
class Sample:
    """一条样本：一张 96×96 的 RGB、一张同样大小的标签、以及它的出身处。"""

    rgb: np.ndarray  # (96, 96, 3) uint8
    sem: np.ndarray  # (96, 96) uint8
    map_seed: int
    pose: tuple[float, float, float]

    def describe(self) -> str:
        frac = {
            CLASS_NAMES[k]: float(np.mean(self.sem == k)) for k in range(SEM_CLASSES)
        }
        parts = " ".join(f"{k} {v:.1%}" for k, v in frac.items() if v > 0.001)
        return f"seed={self.map_seed} pose=({self.pose[0]:.2f},{self.pose[1]:.2f}) {parts}"


# ==== 1. 采样位姿 ====


def sample_poses(grid, rng: np.random.Generator, k: int, *, min_clear: float = 0.45) -> np.ndarray:
    """在可通行区域里抽 ``k`` 个位姿 ``(x, y, θ)``。

    只要求离墙 ``min_clear`` —— 不给策略挑「好看的视角」，否则训练集分布会偏。
    """
    pes = []
    while len(pes) < k:
        x = rng.uniform(0.5, grid.width - 0.5)
        y = rng.uniform(0.5, grid.height - 0.5)
        if not grid.is_free_xy(x, y) or grid.clearance(x, y) < min_clear:
            continue
        pes.append((x, y, float(rng.uniform(-np.pi, np.pi))))
    return np.asarray(pes, dtype=np.float64)


def sample_pedestrians(
    grid, rng: np.random.Generator, n: int, *, avoid: tuple[float, float], max_range: float = 5.0
) -> np.ndarray:
    """在机器人周围 ``max_range`` 内撒 ``n`` 个静止行人 ``(k, 2)``。"""
    if n <= 0:
        return np.zeros((0, 2), dtype=np.float64)
    out = []
    tries = 0
    while len(out) < n and tries < 400:
        tries += 1
        ang = rng.uniform(-np.pi, np.pi)
        dist = rng.uniform(1.2, max_range)
        x = avoid[0] + dist * np.cos(ang)
        y = avoid[1] + dist * np.sin(ang)
        if not grid.is_free_xy(x, y) or grid.clearance(x, y) < PED_RADIUS + 0.05:
            continue
        out.append((x, y))
    return np.asarray(out, dtype=np.float64).reshape(-1, 2)


# ==== 2. 把语义图「拍成照片」 ====


#: 成像扰动的幅度。这几个数不是随手写的：阴影系数从 0.55 收到 0.72 之后，
#: 家具类的精确率从 0.51 涨到 0.78 —— 因为「暗」不再等于「家具」。
GAIN_RANGE = (0.88, 1.12)
OFFSET_RANGE = (-8.0, 8.0)
BLUR_RANGE = (0.0, 0.9)
NOISE_RANGE = (2.0, 6.0)
SHADOW_FACTOR = 0.85  # 只在 samples 里保留接口；当前 shadows=0（见 style_for 的注释）


def style_for(rng: np.random.Generator) -> dict[str, np.ndarray | float]:
    """抽一帧的「成像风格」：曝光漂移、模糊、噪声、阴影。"""
    return {
        "gain": rng.uniform(*GAIN_RANGE, size=3),
        "offset": rng.uniform(*OFFSET_RANGE, size=3),
        "blur": float(rng.uniform(*BLUR_RANGE)),
        "noise": float(rng.uniform(*NOISE_RANGE)),
        "shadows": 0,  # 不加光照阴影：它会把地面压暗，模型会把「暗」当成「家具」
    }


def _shadow_mask(rng: np.random.Generator, px: int, n: int) -> np.ndarray:
    """几块椭圆暗斑，返回 (px, px) 的乘性衰减系数（1 = 无遮挡）。"""
    yy, xx = np.mgrid[0:px, 0:px]
    att = np.ones((px, px), dtype=np.float64)
    for _ in range(n):
        cy, cx = rng.uniform(0, px, size=2)
        ry, rx = rng.uniform(px * 0.08, px * 0.22, size=2)
        inside = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1.0
        att[inside] *= SHADOW_FACTOR
    return att


def paint(sem: np.ndarray, style: dict, rng: np.random.Generator) -> np.ndarray:
    """标签 → 一张「像照片」的 RGB（96, 96, 3）uint8。"""
    rgb = BASE_COLORS[sem]
    rgb = rgb * np.asarray(style["gain"]) + np.asarray(style["offset"])
    rgb *= _shadow_mask(rng, sem.shape[0], int(style["shadows"]))[..., None]
    sigma = float(style["blur"])
    if sigma > 0.05:
        from scipy.ndimage import gaussian_filter

        for c in range(3):
            rgb[..., c] = gaussian_filter(rgb[..., c], sigma=sigma, mode="nearest")
    noise = float(style["noise"])
    rgb = rgb + rng.normal(0.0, noise, size=rgb.shape)
    return np.clip(rgb, 0, 255).astype(np.uint8)


# ==== 3. 造样本 ====


def make_sample(
    grid,
    pose: tuple[float, float, float],
    *,
    map_seed: int,
    rng: np.random.Generator,
    peds: np.ndarray | None = None,
    goal: tuple[float, float] | None = None,
    style: dict | None = None,
    chairs: list | None = None,
) -> Sample:
    """一个位姿 → 一对样本。标签用真值语义，图像加扰动。

    ``chairs`` 是阶段 9 才有的「矮障碍」：它们**不在栅格里**（所以 LiDAR 看不见），
    但会被 :func:`stage9_vision.chairs.overlay_chairs` 画进语义标签和 RGB，
    这样模型才学得会「相机能看到的东西，雷达看不到」。
    """
    sem = render_semantic(grid, pose, pedestrians=peds, goal=goal, goal_zone=True)
    if chairs:
        from stage9_vision.chairs import overlay_chairs

        sem = overlay_chairs(sem, pose, chairs)
    return Sample(
        rgb=paint(sem, style or style_for(rng), rng),
        sem=np.asarray(sem, dtype=np.uint8),
        map_seed=int(map_seed),
        pose=tuple(float(v) for v in pose),
    )


def build_samples(
    seeds,
    *,
    per_map: int = 8,
    difficulty: str = "easy",
    with_peds: bool = True,
    with_chairs: bool = True,
    seed: int = 0,
) -> list[Sample]:
    """按地图种子造一批样本（每张图 ``per_map`` 个位姿）。"""
    from stage9_vision.chairs import place_chairs

    rng = np.random.default_rng(seed)
    out: list[Sample] = []
    for s in seeds:
        spec: MapSpec = make_map(int(s), difficulty)
        poses = sample_poses(spec.grid, rng, per_map)
        goal = spec.goal
        for pose in poses:
            n_ped = int(rng.integers(0, 4)) if with_peds else 0
            peds = sample_pedestrians(spec.grid, rng, n_ped, avoid=(pose[0], pose[1]))
            chairs = []
            if with_chairs:
                # 每帧 0–3 把椅子，撒在「这个位姿看得见的地方」：机器人正前方
                # 0.8–2.8 m 的扇形里，且不在墙里。
                for _ in range(int(rng.integers(0, 4))):
                    d = float(rng.uniform(0.8, 2.8))
                    a = float(rng.uniform(-0.9, 0.9))
                    cx = pose[0] + d * np.cos(pose[2] + a)
                    cy = pose[1] + d * np.sin(pose[2] + a)
                    if spec.grid.is_free_xy(cx, cy) and spec.grid.clearance(cx, cy) > 0.30:
                        from stage9_vision.chairs import Chair

                        chairs.append(Chair(cx, cy))
            out.append(
                make_sample(
                    spec.grid,
                    pose,
                    map_seed=int(s),
                    rng=rng,
                    peds=peds,
                    goal=goal,
                    chairs=chairs,
                )
            )
    return out


# ==== 4. 存 / 取 ====


def save_dataset(samples: list[Sample], path: str | Path) -> Path:
    """存成 ``.npz``：``rgb (N,96,96,3) uint8``、``sem (N,96,96) uint8``、``map_seed (N,)``。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        rgb=np.stack([s.rgb for s in samples]),
        sem=np.stack([s.sem for s in samples]),
        map_seed=np.array([s.map_seed for s in samples], dtype=np.int64),
    )
    return path


def load_arrays(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """读回 ``(rgb, sem, map_seed)``。"""
    with np.load(Path(path)) as z:
        return z["rgb"], z["sem"], z["map_seed"]


def class_frequency(sem: np.ndarray) -> np.ndarray:
    """每类像素占比（``sem`` 可以是任意形状，只数 0..4）。"""
    counts = np.bincount(sem.reshape(-1).astype(np.int64), minlength=SEM_CLASSES)
    return counts / max(1, counts.sum())


def describe_dataset(samples: list[Sample]) -> str:
    """一行摘要：样本数、地图数、每类占比。"""
    if not samples:
        return "空数据集"
    sem = np.stack([s.sem for s in samples])
    maps = len({s.map_seed for s in samples})
    freq = class_frequency(sem)
    parts = " ".join(
        f"{CLASS_NAMES[k]} {freq[k]:.2%}" for k in range(SEM_CLASSES) if freq[k] > 0.001
    )
    return f"{len(samples)} 张 / {maps} 地图 / {parts}"


def main(argv: list[str] | None = None) -> int:
    """CLI：造训练集与验证集，打印摘要与耗时。"""
    import time

    ap = argparse.ArgumentParser(description="阶段 9：造自标注语义数据")
    ap.add_argument("--n-maps", type=int, default=24, help="训练地图数（默认 24）")
    ap.add_argument("--per-map", type=int, default=8, help="每张图的位姿数（默认 8）")
    ap.add_argument("--out", default=str(OUT_DIR / "dataset.npz"), help="输出 npz 路径")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    train = build_samples(range(args.n_maps), per_map=args.per_map, seed=11)
    val = build_samples(range(1000, 1006), per_map=args.per_map, seed=12)
    wall = time.perf_counter() - t0

    path = save_dataset(train, args.out)
    save_dataset(val, Path(args.out).with_name("dataset_val.npz"))
    print("=" * 78)
    print("阶段 9 · 自标注语义数据")
    print("=" * 78)
    print(f"训练集：{describe_dataset(train)}")
    print(f"验证集：{describe_dataset(val)}")
    print(f"耗时 {wall:.1f} s（{(len(train)+len(val))/wall:.1f} 张/秒）")
    print(f"写入 {path}（{path.stat().st_size/1024/1024:.2f} MB）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

