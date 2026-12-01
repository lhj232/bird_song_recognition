# -*- coding: utf-8 -*-
"""复核 DOCX：名称/版本/占位符/标题/图表/目录。"""
import re
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn

BASE = Path(r"D:\Projects\MambaBird\outputs\software_copyright_manual")
DOCX = next(BASE.glob("*.docx"))

doc = Document(DOCX)
paras = doc.paragraphs
full = "\n".join(p.text for p in paras)
for t in doc.tables:
    for row in t.rows:
        for c in row.cells:
            full += "\n" + c.text

NAME = "MambaBird鸟类声音识别系统"
print("=== 1. 软件名称 ===")
print(f"  出现次数: {full.count(NAME)}")
bad_names = re.findall(r"MambaBird(?!鸟类声音识别系统)[^\s，。；、]{0,12}", full)
print(f"  疑似不一致写法: {sorted(set(bad_names))[:8] if bad_names else '无'}")

print("=== 2. 版本号 ===")
print(f"  'V1.0' 出现: {full.count('V1.0')}")
for pat in ("V5.0", "V2.0", "V3.0", "V4.0", "V1.1"):
    if pat in full:
        print(f"  ⚠ 发现其他版本写法 {pat}: {full.count(pat)}")
v5 = re.findall(r"V5[-\w]*", full)
print(f"  'V5' 相关字符串（应为模型名）: {sorted(set(v5))}")

print("=== 3. 占位符 ===")
print(f"  '【待确认】': {full.count('【待确认】')}")

print("=== 4. 标题结构 ===")
heads = [(p.style.name, p.text.strip()) for p in paras if p.style.name.startswith("Heading") and p.text.strip()]
h1 = [t for s, t in heads if s == "Heading 1"]
h2 = [t for s, t in heads if s == "Heading 2"]
print(f"  一级标题 {len(h1)} 个: {h1}")
print(f"  二级标题 {len(h2)} 个")

print("=== 5. 图片与表格 ===")
print(f"  InlineShapes: {len(doc.inline_shapes)}")
print(f"  Tables: {len(doc.tables)}")
caps = [p.text.strip() for p in paras if p.text.strip().startswith("图 ")]
print(f"  图注 {len(caps)} 条:")
for c in caps:
    print("    " + c)

print("=== 6. 目录 ===")
toc_xml = doc.element.body.xml
has_toc_field = "TOC \\o" in toc_xml or "TOC \\\\o" in toc_xml
print(f"  含 TOC 域: {has_toc_field}")
toc_pages = re.findall(r"第\s*(\d+)\s*章[^\n]{0,40}", full)
print(f"  目录条目示例: {toc_pages[:6]}")

print("=== 7. 敏感信息 ===")
for kw in ("admin123456", "JWT_SECRET", "postgresql+asyncpg", "123456"):
    print(f"  '{kw}': {full.count(kw)} 次")

print("=== 8. 页眉页脚 ===")
sec = doc.sections[0]
print(f"  页眉: {sec.header.paragraphs[0].text!r}")
print(f"  页脚 XML 含 PAGE 域: {'PAGE' in sec.footer.paragraphs[0]._p.xml}")
print(f"  页面: {sec.page_width.cm:.1f} x {sec.page_height.cm:.1f} cm")

print("=== 9. 章节与截图对应 ===")
for cap in caps:
    m = re.search(r"图\s*(\d+)-(\d+)", cap)
    print(f"  {m.group(0) if m else '?'}: {cap[len(m.group(0)):].strip() if m else cap}")
