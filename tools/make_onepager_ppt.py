"""生成一页 PPT：EMR 具身导航项目介绍（16:9，可编辑）。

参照 `PPT示例/` 里两张「一页讲清一个项目」的板式：左上项目标签 + 技术型标题、
两句话交代做什么与分几步、中间一条四段式框图、一行模型清单、底部一句强调。

用法（项目根目录）：

    python tools/make_onepager_ppt.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "项目介绍" / "EMR_一页介绍.pptx"

from pptx import Presentation  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.enum.shapes import MSO_SHAPE  # noqa: E402
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN  # noqa: E402
from pptx.oxml.ns import qn  # noqa: E402
from pptx.util import Emu, Inches, Pt  # noqa: E402

FONT = "微软雅黑"
INK = RGBColor(0x1C, 0x1C, 0x22)
MUTED = RGBColor(0x55, 0x5B, 0x63)
BLUE = RGBColor(0x1F, 0x6F, 0xD0)
DEEP = RGBColor(0x13, 0x2A, 0x3F)
RED = RGBColor(0xC0, 0x39, 0x2B)
FILL = RGBColor(0xF2, 0xF6, 0xFB)
LINE = RGBColor(0xC9, 0xD6, 0xE6)


def _font(run, size=16, bold=False, color=INK, name=FONT):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    run.font.name = name
    rpr = run._r.get_or_add_rPr()
    for tag in ("a:ea", "a:cs"):
        el = rpr.find(qn(tag))
        if el is None:
            el = rpr.makeelement(qn(tag), {})
            rpr.append(el)
        el.set("typeface", name)


def textbox(slide, x, y, w, h, *, anchor=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    return box


def para(tf, first=False):
    return tf.paragraphs[0] if first else tf.add_paragraph()


def run(p, text, **kw):
    r = p.add_run()
    r.text = text
    _font(r, **kw)
    return r


def rounded(slide, x, y, w, h, *, fill, line, width=1.0, radius=0.08):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.adjustments[0] = radius
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    shp.line.color.rgb = line
    shp.line.width = Pt(width)
    shp.shadow.inherit = False
    shp.text_frame.text = ""
    return shp


def arrow(slide, x, y, w, h, color):
    shp = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = color
    shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def main() -> int:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    # 白底
    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    # ---- 顶部：项目标签 + 标题 -----------------------------------------
    t = textbox(slide, 0.62, 0.30, 1.5, 0.6)
    p = para(t.text_frame, True)
    run(p, "项目：", size=20, bold=True, color=BLUE)

    t = textbox(slide, 1.55, 0.26, 11.2, 0.7)
    p = para(t.text_frame, True)
    run(p, "多模态感知的具身导航：", size=30, bold=True, color=DEEP)
    run(p, "深度学习 + 强化学习", size=30, bold=True, color=BLUE)

    t = textbox(slide, 1.58, 0.95, 11.2, 0.4)
    p = para(t.text_frame, True)
    run(p, "差速移动机器人 · 室内自主导航 · 语言指令驱动", size=13.5, color=MUTED)

    # ---- 两句话 ---------------------------------------------------------
    t = textbox(slide, 0.62, 1.48, 12.1, 0.95)
    p = para(t.text_frame, True)
    p.space_after = Pt(6)
    run(p, "做什么　", size=17, bold=True, color=BLUE)
    run(p, "对机器人说一句「去厨房」，它自己完成感知、决策与控制，走到目标房间。", size=17, color=INK)

    p = para(t.text_frame)
    run(p, "分几步　", size=17, bold=True, color=BLUE)
    run(p, "多模态感知 → 深度学习语义分割 → 强化学习决策 → 控制执行，闭环行驶到目标。", size=17, color=INK)

    # ---- 四段式框图 -----------------------------------------------------
    labels = [
        ("多模态感知", "LiDAR + RGB + 里程计"),
        ("深度学习 · U-Net", "编码-解码 · 5 类分割"),
        ("强化学习 · PPO", "Actor-Critic + GAE + 裁剪"),
        ("运动控制", "纯跟踪 + PID + 安全层"),
    ]
    notes = [
        ("LiDAR 点云 · RGB 语义图 · 轮速里程计", "拼接 123 维观测，3 帧时序堆叠"),
        ("U-Net 编解码，5 类逐像素分类", "图像 → 可通行 / 家具 / 行人 / 目标"),
        ("两层 128 的 MLP，输出 (v, ω) 的 μ/σ", "BC 预训练 → PPO 微调（GAE + 裁剪）"),
        ("纯跟踪 + PID 控速，安全层兜底", "速度指令 → 差速轮转速"),
    ]
    x0, y0, w, h, gap = 0.75, 2.62, 2.66, 1.16, 0.50
    for i, (title, sub) in enumerate(labels):
        x = x0 + i * (w + gap)
        rounded(slide, x, y0, w, h, fill=FILL, line=LINE, width=1.2, radius=0.12)
        tf = slide.shapes[-1].text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.margin_left = Inches(0.08)
        tf.margin_right = Inches(0.08)
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        run(p, title, size=17, bold=True, color=DEEP)
        p2 = tf.add_paragraph()
        p2.alignment = PP_ALIGN.CENTER
        p2.space_before = Pt(3)
        run(p2, sub, size=12, color=BLUE)

        if i < 3:
            arrow(slide, x + w + 0.09, y0 + h / 2 - 0.15, 0.36, 0.30, RGBColor(0x9E, 0xC1, 0xE8))

        t = textbox(slide, x - 0.32, y0 + h + 0.12, w + 0.64, 0.62)
        for j, line in enumerate(notes[i]):
            p = para(t.text_frame, j == 0)
            p.alignment = PP_ALIGN.CENTER
            p.space_after = Pt(1)
            run(p, line, size=10.5, color=MUTED)

    # ---- 对照条目 -------------------------------------------------------
    t = textbox(slide, 0.72, 4.52, 12.0, 0.36)
    p = para(t.text_frame, True)
    run(p, "策略可插拔　", size=13, bold=True, color=RED)
    run(p, "同一套仿真、同一套判据：A*+DWA、纯跟踪、PPO 一键切换，换算法只改一个参数，结果自动出表。",
        size=13, color=MUTED)

    # ---- 模型 / 特性 / 数据 ---------------------------------------------
    rows = [
        ("用到的模型", [("U-Net 语义分割", INK), ("行为克隆（BC）", INK),
                    ("PPO 近端策略优化", INK), ("A* / DWA 经典基线", INK)]),
        ("关键特性", [("多模态融合（激光 + RGB 语义 + 本体状态）", INK),
                  ("具身智能（感知—决策—控制闭环）", INK)]),
        ("训练数据", [("语义分割 320 张自标注样本", INK), ("BC 6 万条专家转移", INK),
                  ("PPO 200 万步在线交互", INK)]),
    ]
    t = textbox(slide, 0.72, 4.96, 12.0, 1.15)
    for k, (label, items) in enumerate(rows):
        p = para(t.text_frame, k == 0)
        p.space_after = Pt(7)
        run(p, label + "　", size=15, bold=True, color=BLUE)
        for m, (text, color) in enumerate(items):
            if m:
                run(p, "　·　", size=15, color=MUTED)
            run(p, text, size=15, color=color)

    # ---- 底部强调条 -----------------------------------------------------
    rounded(slide, 0.62, 6.34, 12.1, 0.70, fill=RGBColor(0xFB, 0xF3, 0xE9), line=RGBColor(0xE8, 0xC8, 0xA8), radius=0.10)
    tf = slide.shapes[-1].text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.22)
    p = tf.paragraphs[0]
    run(p, "多模态感知 + 具身智能：", size=16, bold=True, color=RED)
    run(p, "从像素语义到动作输出，一条完整的感知—决策—控制链路，全部在本机可复现。", size=16, color=INK)

    # ---- 页脚 -----------------------------------------------------------
    t = textbox(slide, 0.62, 7.12, 12.1, 0.3)
    p = para(t.text_frame, True)
    run(p, "语言指令接口（现为规则解析，可无缝替换为 LLM / VLM）· 语义地图 · 行人避让 · 失败分析 · 一键复现", size=10.5, color=MUTED)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUT)
    print(f"写出 {OUT.relative_to(ROOT)}（{OUT.stat().st_size / 1024:.0f} KB，{len(prs.slides)} 页）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
