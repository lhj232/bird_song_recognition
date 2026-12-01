# -*- coding: utf-8 -*-
"""把核验报告 Markdown 转成正式 DOCX（封面 + 目录 + 表格 + 正文）。"""
import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

BASE = Path(r"D:\Projects\MambaBird\outputs\defense_audit")
SRC = BASE / "MambaBird_FA2实验结果真实性核验报告.md"
OUT = BASE / "MambaBird_FA2实验结果真实性核验报告.docx"
DARK = RGBColor(0x1F, 0x3A, 0x2E)
GRAY = RGBColor(0x66, 0x66, 0x66)


def cn(run, name="宋体", size=11, bold=False, color=None):
    run.font.name = name
    run.font.size = Pt(size)
    run.font.bold = bold
    if color is not None:
        run.font.color.rgb = color
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)


def field(par, instr, placeholder=""):
    r = par.add_run()
    f1 = OxmlElement("w:fldChar"); f1.set(qn("w:fldCharType"), "begin")
    it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = instr
    f2 = OxmlElement("w:fldChar"); f2.set(qn("w:fldCharType"), "separate")
    t = OxmlElement("w:t"); t.text = placeholder
    f3 = OxmlElement("w:fldChar"); f3.set(qn("w:fldCharType"), "end")
    for e in (f1, it, f2, t, f3):
        r._r.append(e)


def shade(cell, color):
    tcPr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), color)
    tcPr.append(sh)


def strip_md(s: str) -> str:
    s = re.sub(r"\*\*(.+?)\*\*", r"\1", s)
    s = re.sub(r"`(.+?)`", r"\1", s)
    s = re.sub(r"\[(.+?)\]\(.+?\)", r"\1", s)
    return s.strip()


def main():
    md = SRC.read_text(encoding="utf-8").splitlines()
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.top_margin = sec.bottom_margin = Cm(2.54)
    sec.left_margin, sec.right_margin = Cm(3.0), Cm(2.5)

    st = doc.styles["Normal"]
    st.font.name = "宋体"; st.font.size = Pt(11)
    st._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    st.paragraph_format.line_spacing = 1.4
    st.paragraph_format.space_after = Pt(5)

    for name, size, before in (("Heading 1", 17, 16), ("Heading 2", 14, 12), ("Heading 3", 12, 8)):
        h = doc.styles[name]
        h.font.name = "黑体"; h.font.size = Pt(size); h.font.bold = True
        h.font.color.rgb = DARK
        h._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
        h.paragraph_format.space_before = Pt(before)
        h.paragraph_format.space_after = Pt(8)
        h.paragraph_format.keep_with_next = True

    hp = sec.header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    cn(hp.add_run("MambaBird  FA-2 实验结果真实性核验报告"), "宋体", 9, color=GRAY)
    pPr = hp._p.get_or_add_pPr()
    bd = OxmlElement("w:pBdr"); bt = OxmlElement("w:bottom")
    bt.set(qn("w:val"), "single"); bt.set(qn("w:sz"), "6"); bt.set(qn("w:space"), "1"); bt.set(qn("w:color"), "999999")
    bd.append(bt); pPr.append(bd)

    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cn(fp.add_run("第 "), "宋体", 9, color=GRAY)
    field(fp, "PAGE", "1")
    cn(fp.add_run(" 页"), "宋体", 9, color=GRAY)

    # ---------------- 封面 ----------------
    for _ in range(5):
        doc.add_paragraph()
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cn(p.add_run("MambaBird"), "黑体", 30, bold=True, color=DARK)
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cn(p.add_run("FA-2 实验结果真实性核验报告"), "黑体", 22, bold=True, color=DARK)
    for _ in range(2):
        doc.add_paragraph()
    for line in ("核验对象：M0 + SpecAugment 与 FA-2 + LNRF 三随机种子实验",
                 "核验性质：只读审计（未训练、未推理、未修改历史数据）",
                 "核验日期：2026 年 11 月 24 日"):
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cn(p.add_run(line), "宋体", 12, color=GRAY)
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    # ---------------- 目录 ----------------
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cn(p.add_run("目  录"), "黑体", 18, bold=True, color=DARK)
    par = doc.add_paragraph()
    field(par, r'TOC \o "1-2" \h \z \u', "（在 Word 中按 F9 更新目录）")
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    # ---------------- 正文 ----------------
    i = 0
    n = len(md)
    while i < n:
        line = md[i]
        s = line.rstrip()
        if not s or s.strip() == "---":
            i += 1
            continue
        if s.startswith("# "):
            doc.add_heading(strip_md(s[2:]), level=1)
            i += 1
            continue
        if s.startswith("## "):
            doc.add_heading(strip_md(s[3:]), level=2)
            i += 1
            continue
        if s.startswith("### "):
            doc.add_heading(strip_md(s[4:]), level=3)
            i += 1
            continue
        if s.startswith("```"):
            i += 1
            buf = []
            while i < n and not md[i].startswith("```"):
                buf.append(md[i])
                i += 1
            i += 1
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.6)
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(6)
            r = p.add_run("\n".join(buf))
            r.font.name = "Consolas"; r.font.size = Pt(9)
            continue
        if s.lstrip().startswith("|"):
            rows = []
            while i < n and md[i].lstrip().startswith("|"):
                raw = md[i].strip().strip("|")
                cells = [strip_md(c.strip()) for c in raw.split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c.replace(" ", "")) for c in cells):
                    rows.append(cells)
                i += 1
            if rows:
                cols = max(len(r) for r in rows)
                t = doc.add_table(rows=0, cols=cols)
                t.style = "Table Grid"
                t.alignment = WD_TABLE_ALIGNMENT.CENTER
                for ri, row in enumerate(rows):
                    cells = t.add_row().cells
                    for ci in range(cols):
                        txt = row[ci] if ci < len(row) else ""
                        cells[ci].text = ""
                        par = cells[ci].paragraphs[0]
                        par.paragraph_format.first_line_indent = Cm(0)
                        par.paragraph_format.line_spacing = 1.1
                        par.paragraph_format.space_after = Pt(1)
                        if ri == 0:
                            par.alignment = WD_ALIGN_PARAGRAPH.CENTER
                        cn(par.add_run(txt), "宋体", 8.5, bold=(ri == 0))
                        if ri == 0:
                            shade(cells[ci], "E8F1EC")
                doc.add_paragraph().paragraph_format.space_after = Pt(2)
            continue
        if re.match(r"^\s*[-*]\s+", s):
            p = doc.add_paragraph(style="List Bullet")
            p.paragraph_format.line_spacing = 1.35
            cn(p.add_run(strip_md(re.sub(r"^\s*[-*]\s+", "", s))), "宋体", 11)
            i += 1
            continue
        if re.match(r"^\s*\d+\.\s+", s):
            p = doc.add_paragraph(style="List Number")
            p.paragraph_format.line_spacing = 1.35
            cn(p.add_run(strip_md(re.sub(r"^\s*\d+\.\s+", "", s))), "宋体", 11)
            i += 1
            continue
        p = doc.add_paragraph()
        p.paragraph_format.first_line_indent = Cm(0.74)
        cn(p.add_run(strip_md(s)), "宋体", 11)
        i += 1

    doc.save(OUT)
    print(f"saved: {OUT.name}  {OUT.stat().st_size/1024:.0f} KB")


if __name__ == "__main__":
    main()
