"""把 EMR 项目填进「文成考研」项目介绍模板（只取一页）。

做法：
1. 复制模板（不动源文件），只保留一页内容页（第 3 页，AI 复试项目页）；
2. 按位置和名字认出六个文本框与一张配图，逐个替换文字、保留原段落的
   字体 / 字号 / 颜色 / 项目符号，只把字号按新内容微调；
3. 配图换成项目自己的架构图（等比缩放进原图位置）；
4. 存成 `项目介绍/EMR_复试项目介绍.pptx`。

文本里 `**...**` 之间加粗，与模板里「关键词加粗」的排版习惯一致。
"""

from __future__ import annotations

import copy
import os
import sys
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches

ROOT = Path(__file__).resolve().parents[1]
_default_tpl = ROOT.parent / "文成考研项目介绍(1).pptx"
SRC = Path(os.environ.get("EMR_TEMPLATE_PPTX", _default_tpl))
OUT = ROOT / "项目介绍" / "EMR_复试项目介绍.pptx"
FIG = ROOT / "项目介绍" / "复试_技术栈图.png"

LATIN = "Times New Roman"
EAST_ASIAN = "宋体"
KEEP_INDEX = 2  # 第 3 页：AI 复试项目：VIT 模型的分类攻击


def _rebuild(tf, specs: list[tuple[int, str]], size: float | None = None) -> None:
    """按模板段落重建文本。specs = [(模板段落下标, 带 ** 标记的文本), ...]。"""
    paras = tf.paragraphs
    templates = [copy.deepcopy(p._p) for p in paras]
    txBody = tf._txBody
    for p in txBody.findall(qn("a:p")):
        txBody.remove(p)

    for tmpl_i, text in specs:
        newp = copy.deepcopy(templates[tmpl_i])
        runs = newp.findall(qn("a:r"))
        base_rpr = None
        if runs:
            rpr = runs[0].find(qn("a:rPr"))
            if rpr is not None:
                base_rpr = copy.deepcopy(rpr)
        for r in runs:
            newp.remove(r)

        for i, seg in enumerate(text.split("**")):
            if not seg:
                continue
            run = etree.SubElement(newp, qn("a:r"))
            if base_rpr is not None:
                rpr = copy.deepcopy(base_rpr)
            else:  # 模板段落没有 run（极少见）：自己建一个
                rpr = etree.SubElement(run, qn("a:rPr"))
                rpr.set("lang", "zh-CN")
            for tag, face in (("a:latin", LATIN), ("a:ea", EAST_ASIAN), ("a:cs", LATIN)):
                el = rpr.find(qn(tag))
                if el is None:
                    el = etree.SubElement(rpr, qn(tag))
                el.set("typeface", face)
            rpr.set("b", "1" if i % 2 else "0")
            if size:
                rpr.set("sz", str(int(round(size * 100))))
            run.append(rpr)
            t = etree.SubElement(run, qn("a:t"))
            t.text = seg

        # endParaRPr 必须留在最后
        epr = newp.find(qn("a:endParaRPr"))
        if epr is not None:
            newp.remove(epr)
            if size:
                epr.set("sz", str(int(round(size * 100))))
                epr.set("b", "0")
            newp.append(epr)

        txBody.append(newp)


def _shape(slide, name: str):
    for sh in slide.shapes:
        if sh.name == name:
            return sh
    raise KeyError(name)


def _fit_width(x: float, y: float, w: float, h: float, path: Path) -> tuple[float, float, float]:
    """等比放进 (x, y, w, h) 区域，返回 (left, top, width) 英寸。"""
    from PIL import Image

    with Image.open(path) as im:
        ratio = im.width / im.height
    width = w
    height = w / ratio
    if height > h:
        height = h
        width = h * ratio
    left = x + (w - width) / 2
    top = y + (h - height) / 2
    return left, top, width


def _strip_embedded_fonts(prs: Presentation) -> None:
    """删掉模板里内嵌的两个字体（合计 20 MB），只留系统字体。"""
    pres = prs.part._element
    for el in pres.findall(qn("p:embeddedFontLst")):
        pres.remove(el)
    for rid, rel in list(prs.part.rels.items()):
        if rel.reltype.endswith("/font"):
            prs.part.drop_rel(rid)


def main() -> int:
    if not SRC.exists():
        print(f"缺少模板副本：{SRC}")
        return 1

    prs = Presentation(SRC)
    sld_ids = list(prs.slides._sldIdLst)
    if not (0 <= KEEP_INDEX < len(sld_ids)):
        print(f"模板只有 {len(sld_ids)} 页，取不到第 {KEEP_INDEX + 1} 页")
        return 1

    keep = sld_ids[KEEP_INDEX]
    for sld in sld_ids:
        if sld is keep:
            continue
        prs.part.drop_rel(sld.get(qn("r:id")))
        prs.slides._sldIdLst.remove(sld)

    slide = prs.slides[0]

    # ---- 标题 -----------------------------------------------------------
    _rebuild(_shape(slide, "文本框 3").text_frame, [(0, "复试项目：多模态感知的具身导航")], size=28)

    # ---- 项目简介 -------------------------------------------------------
    _rebuild(
        _shape(slide, "文本框 5").text_frame,
        [
            (
                0,
                "项目简介：纯NumPy的2D差速机器人仿真 + 完整导航栈。"
                "**CLIP** 做区域接地（少样本原型 97.9%–100%）、**Qwen2.5** 解析中文指令；"
                "**U-Net** 分割5类；**PPO**（Actor-Critic + GAE）输出连续动作；"
                "**纯跟踪 + PID + 安全层**落轮速。13 阶段、239 项验收。",
            )
        ],
        size=17,
    )

    _shape(slide, "文本框 5").top = Inches(1.16)
    _shape(slide, "文本框 15").top = Inches(2.22)
    _shape(slide, "文本框 1").top = Inches(2.66)

    # ---- 适合复试方向 ---------------------------------------------------
    _rebuild(
        _shape(slide, "文本框 15").text_frame,
        [(0, "适合复试方向：**机器人 / 具身智能**，强化学习，运动规划与控制")],
        size=18,
    )

    # ---- 亮点 -----------------------------------------------------------
    _rebuild(
        _shape(slide, "文本框 1").text_frame,
        [
            (
                0,
                "亮点：语言层真接入了模型——**CLIP**（ViT-B/32）区域接地，零样本 25–38% → "
                "2 张/类原型 **97.9%–100%**；**Qwen2.5-0.5B** 解析中文指令（0.6–1.7 s/条，"
                "线索校验防幻觉）。自建栈：123 维多模态观测、U-Net、BC+PPO、A*/DWA 与安全层。",
            )
        ],
        size=16,
    )

    # ---- 学习计划 -------------------------------------------------------
    plan = _shape(slide, "文本框 6")
    _rebuild(
        plan.text_frame,
        [
            (0, "学习计划：（预计**四周**，每周一次 1v1 交流）"),
            (1, "按个人背景定制，需要依次掌握："),
            (2, "差速运动学与仿真：积分器、电机惯性、里程计"),
            (3, "栅格地图与全局规划：距离场、A*、膨胀、路径平滑"),
            (4, "局部规划与控制：DWA 打分、纯跟踪、PID、安全层"),
            (5, "视觉-语言：CLIP 区域匹配、Qwen 指令解析"),
            (5, "强化学习：BC 预训练、PPO、GAE、势函数塑形陷阱"),
        ],
        size=17,
    )

    # ---- 参考文献 -------------------------------------------------------
    refs = _shape(slide, "文本框 4")
    _rebuild(
        refs.text_frame,
        [
            (0, "【1】Fox, D., et al. (1997). The Dynamic Window Approach to Collision Avoidance. IEEE RAM."),
            (0, "【2】Hart, P. E., et al. (1968). A Formal Basis for the Heuristic Determination of Minimum Cost Paths."),
            (0, "【3】Raffin, A., et al. (2021). Stable-Baselines3: Reliable RL Implementations. JMLR."),
            (0, "【4】Ng, A. Y., et al. (1999). Policy Invariance Under Reward Transformations. ICML."),
        ],
        size=9,
    )
    refs.height = Inches(0.62)

    # ---- 配图：换成主结果图 ---------------------------------------------
    for sh in list(slide.shapes):
        if sh.shape_type is not None and int(sh.shape_type) == 13:  # PICTURE
            left, top, width, height = Inches(7.05), Inches(3.28), Inches(5.55), Inches(3.10)
            sh._element.getparent().remove(sh._element)
            l, t, w = _fit_width(left.inches, top.inches, width.inches, height.inches, FIG)
            slide.shapes.add_picture(str(FIG), Inches(l), Inches(t), width=Inches(w))

    _strip_embedded_fonts(prs)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUT)
    print(f"写出 {OUT.relative_to(ROOT)}（{OUT.stat().st_size / 1024 / 1024:.1f} MB，{len(prs.slides)} 页）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
