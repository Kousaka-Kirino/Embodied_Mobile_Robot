"""环境自检：把当前机器的 Python / 依赖 / 硬件写成 ENVIRONMENT.md。

用法：
    python env_check.py            # 写 ENVIRONMENT.md
    python env_check.py --print    # 只打印，不写文件

为什么要有这个脚本：教程里所有数字都绑在具体环境上（比如「激光单帧 1.4 ms」）。
别人复现时第一件事是确认环境没差太远，所以这份文件必须是**生成**的，不能手写。
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

OUT = ROOT / "ENVIRONMENT.md"

# 名字 → import 名（版本号用 importlib.metadata 拿）
PACKAGES: list[tuple[str, str]] = [
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("matplotlib", "matplotlib"),
    ("pandas", "pandas"),
    ("opencv-python", "cv2"),
    ("gymnasium", "gymnasium"),
    ("stable-baselines3", "stable_baselines3"),
    ("torch", "torch"),
    ("pyyaml", "yaml"),
    ("tqdm", "tqdm"),
    ("pytest", "pytest"),
    ("imageio", "imageio"),
    ("pillow", "PIL"),
]

REQUIRED = ["numpy", "scipy", "matplotlib"]


def _version(dist: str, module: str) -> str:
    try:
        from importlib.metadata import version

        return version(dist)
    except Exception:
        try:
            mod = importlib.import_module(module)
            return str(getattr(mod, "__version__", "?"))
        except Exception:
            return "未安装"


def _cpu() -> str:
    name = platform.processor() or ""
    try:
        out = subprocess.run(
            ["wmic", "cpu", "get", "name"],
            capture_output=True,
            text=True,
            timeout=20,
        ).stdout
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        if len(lines) >= 2:
            name = lines[1]
    except Exception:
        pass
    return name or platform.machine()


def _ram_gb() -> float:
    try:
        out = subprocess.run(
            ["wmic", "ComputerSystem", "get", "TotalPhysicalMemory"],
            capture_output=True,
            text=True,
            timeout=20,
        ).stdout
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        if len(lines) >= 2:
            return int(lines[1]) / (1024**3)
    except Exception:
        pass
    return 0.0


def _gpu() -> str:
    if shutil.which("nvidia-smi") is None:
        return "未检测到 nvidia-smi"
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
             "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=20,
        ).stdout.strip()
        return out or "nvidia-smi 无输出"
    except Exception as exc:  # pragma: no cover
        return f"查询失败：{exc}"


def _config_fingerprint() -> tuple[str, int]:
    from stage0_env import config as C

    blob = json.dumps(
        {k: v for k, v in vars(C).items() if k.isupper()},
        sort_keys=True,
        default=str,
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16], len(json.loads(blob))


def _is_git_dirty() -> str:
    git = shutil.which("git")
    if not git:
        return "未找到 git"
    try:
        # 显式 utf-8：Windows 上 text=True 会按 GBK 解码，而 git 输出的是 UTF-8 字节，
        # 仓库里一有中文文件名（本仓库到处都是）就会 UnicodeDecodeError。
        rev = subprocess.run(
            [git, "rev-parse", "--short", "HEAD"],
            cwd=str(ROOT), capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=20,
        ).stdout.strip()
        dirty = subprocess.run(
            [git, "-c", "core.quotepath=false", "status", "--porcelain"],
            cwd=str(ROOT), capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=20,
        ).stdout.strip()
        return f"{rev}{'（有未提交改动）' if dirty else '（干净）'}"
    except Exception:
        return "不是 git 仓库"


def collect() -> dict[str, object]:
    fingerprint, n_const = _config_fingerprint()
    packs = {dist: _version(dist, mod) for dist, mod in PACKAGES}
    missing = [d for d in REQUIRED if packs[d] == "未安装"]
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu": _cpu(),
        "ram_gb": round(_ram_gb(), 1),
        "gpu": _gpu(),
        "packages": packs,
        "missing": missing,
        "fingerprint": fingerprint,
        "n_const": n_const,
        "git": _is_git_dirty(),
    }


def render(info: dict[str, object]) -> str:
    packs = info["packages"]
    assert isinstance(packs, dict)
    lines = [
        "# 环境存档（自动生成，不要手改）",
        "",
        "> 由 `python env_check.py` 生成。换机器后重跑一次，所有数字都会更新。",
        f"> 生成时间：{__import__('datetime').datetime.now():%Y-%m-%d %H:%M}",
        "",
        "## 1. Python",
        "",
        f"- 版本：**{info['python']}**",
        f"- 依赖清单：`requirements.txt`",
        f"- 平台：{info['platform']}",
        f"- 仓库状态：{info['git']}",
        "",
        "## 2. 依赖",
        "",
        "| 包 | 版本 | 哪个阶段开始需要 |",
        "| --- | --- | --- |",
    ]
    need = {
        "numpy": "0（全程）",
        "scipy": "1（距离场 / 连通块）",
        "matplotlib": "0（出图）",
        "pandas": "10（结果表）",
        "opencv-python": "12（演示图）",
        "gymnasium": "6（Gym 环境）",
        "stable-baselines3": "7（PPO）",
        "torch": "7（PPO / 9 分割）",
        "pyyaml": "0（配置导出）",
        "tqdm": "7（训练进度）",
        "pytest": "0（可选）",
        "imageio": "12（GIF）",
        "pillow": "9（图像）",
    }
    for dist, ver in packs.items():
        lines.append(f"| {dist} | {ver} | {need.get(dist, '—')} |")
    lines += [
        "",
        "## 3. 硬件",
        "",
        f"- CPU：{info['cpu']}",
        f"- 内存：**{info['ram_gb']} GB**",
        f"- GPU：{info['gpu']}",
        "",
        "说明：本项目**全部阶段都不需要 GPU**。阶段 7 的 PPO 用 CPU 训练"
        "（单环境 470–550 步/秒，8 个并行约 4000–4400）；阶段 9 的分割网络只有 10 万参数，"
        "CPU 上 20 个 epoch 约 60 秒。GPU 只在你想加速微调时有用。",
        "",
        "## 4. 契约常量指纹",
        "",
        f"- `stage0_env/config.py` 里 {info['n_const']} 个全大写常量，"
        f"排序后 SHA-256 前 16 位：`{info['fingerprint']}`",
        "",
        "> 这个指纹变了，说明有人改了契约（轮距、雷达量程、奖励权重……）。",
        "> 教程里所有数字都基于上表的环境 + 这个指纹，两者任一改变都要重跑验收。",
        "",
        "## 5. 复现命令",
        "",
        "```powershell",
        "# 1) 建环境（约 3 分钟；conda / venv 任选）",
        "python -m venv .venv",
        ".\\.venv\\Scripts\\Activate.ps1        # Windows；Linux/macOS 用 source .venv/bin/activate",
        "pip install -r requirements.txt",
        "",
        "# 2) 一次跑完全部 13 个阶段的验收（约 4 分钟）",
        "python verify_all.py",
        "",
        "# 3) 三分钟演示",
        "python -m emr demo --seed 2001",
        "```",
        "",
    ]
    if info["missing"]:
        lines += [
            "## 6. 缺依赖",
            "",
            "以下**必需**依赖未安装，先跑 `pip install -r requirements.txt`：",
            "",
        ]
        lines += [f"- {m}" for m in info["missing"]]  # type: ignore[union-attr]
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--print", action="store_true", help="只打印不写文件")
    args = ap.parse_args()

    info = collect()
    text = render(info)
    if args.print:
        print(text)
    else:
        OUT.write_text(text, encoding="utf-8")
        print(f"[OK] 已写入 {OUT}（Python {info['python']}）")
    if info["missing"]:
        print(f"[XX] 缺必需依赖：{', '.join(info['missing'])}")  # type: ignore[arg-type]
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
