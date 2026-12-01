# -*- coding: utf-8 -*-
"""最终版用户手册：文字化设计说明、详细操作步骤、复核与鸟类科普、缩小截图。"""
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

R = Path(r"D:\Projects\MambaBird")
BASE = R / "outputs/final_research/user_manual_v2.0"
SHOT = BASE / "screenshots"
FIG = BASE / "figures"
OUT = BASE / "MambaBird_V1.0_用户手册_V2.docx"

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
sec.top_margin = Cm(2.3); sec.bottom_margin = Cm(2.1)
sec.left_margin = Cm(2.2); sec.right_margin = Cm(2.2)

st = doc.styles["Normal"]
st.font.name = "宋体"; st.font.size = Pt(12)
st._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
st.paragraph_format.line_spacing = 1.5
st.paragraph_format.space_after = Pt(6)


def sf(run, name="宋体", size=12, bold=False, color=None):
    run.font.name = name; run.font.size = Pt(size); run.bold = bold
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    if color: run.font.color.rgb = RGBColor(*color)


_h1 = {"first": True}


def h1(t):
    p = doc.add_heading(level=1); r = p.add_run(t); sf(r, "黑体", 18, True)
    if not _h1["first"]:
        p.paragraph_format.page_break_before = True
    _h1["first"] = False
    p.paragraph_format.space_before = Pt(16); p.paragraph_format.space_after = Pt(10)


def h2(t):
    p = doc.add_heading(level=2); r = p.add_run(t); sf(r, "黑体", 15, True)
    p.paragraph_format.space_before = Pt(12); p.paragraph_format.space_after = Pt(6)


def h3(t):
    p = doc.add_heading(level=3); r = p.add_run(t); sf(r, "黑体", 13, True)
    p.paragraph_format.space_before = Pt(8); p.paragraph_format.space_after = Pt(4)


def p(t, prefix=None):
    par = doc.add_paragraph(); par.paragraph_format.first_line_indent = Pt(24)
    if prefix:
        r = par.add_run(prefix); sf(r, "宋体", 12, True)
    r = par.add_run(t); sf(r, "宋体", 12)


def bullet(t):
    par = doc.add_paragraph(style="List Bullet")
    r = par.add_run(t); sf(r, "宋体", 12)


def steps(items):
    p("操作步骤如下：")
    for i, t in enumerate(items, 1):
        par = doc.add_paragraph()
        par.paragraph_format.left_indent = Cm(0.8)
        par.paragraph_format.first_line_indent = Cm(-0.8)
        r = par.add_run(f"（{i}）"); sf(r, "宋体", 12, True)
        r = par.add_run(t); sf(r, "宋体", 12)


def expect(items):
    p("预期结果：")
    for t in items:
        bullet(t)


def hint(t):
    par = doc.add_paragraph()
    par.paragraph_format.left_indent = Cm(0.4)
    par.paragraph_format.space_before = Pt(2)
    r = par.add_run("图示提示：" + t); sf(r, "宋体", 10, color=(0x55, 0x66, 0x5d))


def table(headers, rows, fs=10.5, fill="E8F3EC"):
    t = doc.add_table(rows=1, cols=len(headers)); t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    trPr0 = t.rows[0]._tr.get_or_add_trPr(); trPr0.append(OxmlElement("w:tblHeader"))
    for i, hh in enumerate(headers):
        c = t.rows[0].cells[i]; c.text = ""
        par = c.paragraphs[0]; par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        par.paragraph_format.space_before = Pt(0); par.paragraph_format.space_after = Pt(0)
        par.paragraph_format.line_spacing = 1.0
        r = par.add_run(hh); sf(r, "黑体", fs, True)
        shd = OxmlElement("w:shd"); shd.set(qn("w:fill"), fill); c._tc.get_or_add_tcPr().append(shd)
    for row in rows:
        tr = t.add_row(); cells = tr.cells
        tr._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        for i, v in enumerate(row):
            cells[i].text = ""
            par = cells[i].paragraphs[0]
            par.paragraph_format.space_before = Pt(0); par.paragraph_format.space_after = Pt(0)
            par.paragraph_format.line_spacing = 1.0
            r = par.add_run(str(v)); sf(r, "宋体", fs)
    for row in t.rows[:-1]:
        for c in row.cells:
            for par in c.paragraphs:
                par.paragraph_format.keep_with_next = True
    tail = doc.add_paragraph(); tail.paragraph_format.space_before = Pt(2)
    tail.paragraph_format.space_after = Pt(2); tail.paragraph_format.line_spacing = 1.0


def shot(name, caption, tip, width=5.2):
    path = SHOT / "crop" / f"{name}.png"
    doc.add_picture(str(path), width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.paragraphs[-1].paragraph_format.keep_with_next = True
    par = doc.add_paragraph(); par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    par.paragraph_format.keep_with_next = True
    r = par.add_run(caption); sf(r, "宋体", 10)
    par.paragraph_format.space_after = Pt(2)
    if tip:
        hint(tip)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def fig_caption(text):
    par = doc.add_paragraph(); par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = par.add_run(text); sf(r, "宋体", 10)
    par.paragraph_format.space_after = Pt(2)


def footer_page():
    par = doc.sections[0].footer.paragraphs[0]; par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = par.add_run()
    a = OxmlElement("w:fldChar"); a.set(qn("w:fldCharType"), "begin")
    ins = OxmlElement("w:instrText"); ins.set(qn("xml:space"), "preserve"); ins.text = "PAGE"
    b = OxmlElement("w:fldChar"); b.set(qn("w:fldCharType"), "end")
    run._r.append(a); run._r.append(ins); run._r.append(b); sf(run, "宋体", 9)


hp = doc.sections[0].header.paragraphs[0]; hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
r = hp.add_run("MambaBird 鸟类声音智能识别系统 V1.0  用户手册"); sf(r, "宋体", 9, color=(0x66, 0x66, 0x66))
footer_page()

# 封面
for _ in range(5): doc.add_paragraph()
par = doc.add_paragraph(); par.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = par.add_run("MambaBird 鸟类声音智能识别系统"); sf(r, "黑体", 28, True, (0x1f, 0x4d, 0x3a))
par = doc.add_paragraph(); par.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = par.add_run("用 户 手 册"); sf(r, "黑体", 24, True, (0x2f, 0x80, 0x62))
for _ in range(2): doc.add_paragraph()
par = doc.add_paragraph(); par.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = par.add_run("（V1.0 · 操作与演示说明）"); sf(r, "宋体", 13, color=(0x55, 0x66, 0x5d))
for _ in range(6): doc.add_paragraph()
for line in ["软件版本：V1.0", "文档版本：V1.0", "编制日期：2026 年 11 月"]:
    par = doc.add_paragraph(); par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = par.add_run(line); sf(r, "宋体", 12)

# 目录
h1("目  录")
par = doc.add_paragraph(); run = par.add_run()
a = OxmlElement("w:fldChar"); a.set(qn("w:fldCharType"), "begin")
ins = OxmlElement("w:instrText"); ins.set(qn("xml:space"), "preserve"); ins.text = 'TOC \\o "1-3" \\h \\z \\u'
b = OxmlElement("w:fldChar"); b.set(qn("w:fldCharType"), "separate")
c = OxmlElement("w:fldChar"); c.set(qn("w:fldCharType"), "end")
run._r.append(a); run._r.append(ins); run._r.append(b); run._r.append(c)
par = doc.add_paragraph(); r = par.add_run("（在 Word 中右键“更新域”生成带页码的目录）")
sf(r, "宋体", 9, color=(0x99, 0x99, 0x99))

# 1
h1("第一章 文档说明")
h2("1.1 编写目的")
p("本手册说明 MambaBird 鸟类声音智能识别系统 V1.0 的功能结构、操作步骤与演示流程，供普通用户、管理员和验收人员使用。"
  "手册中的界面与操作均以 V1.0 最终版本为准。")
h2("1.2 适用对象")
table(["对象", "阅读重点"],
      [["普通用户", "第 6 章：登录、上传、单模型/多模型识别、长音频、特征分析、历史、鸟类科普"],
       ["管理员", "第 6.12～6.13 节：复核、用户管理、设备管理"],
       ["验收人员", "第 3 章功能结构、第 6 章演示流程、附录 A 截图清单"],
       ["部署人员", "第 5 章运行环境与启动"]])
h2("1.3 约定")
for t in ["界面按钮、菜单用「」标注，如「开始识别」「音频特征」「复核」。",
          "「操作步骤」按顺序执行；「预期结果」用于核对是否成功；「图示提示」只简要说明截图位置与要点。",
          "【图 X-X】为图号，截图文件对应关系见附录 A。"]:
    bullet(t)
h2("1.4 演示音频")
p("演示使用 BirdCLEF2024 训练集中的音频（非测试集），系统识别结果如下，仅用于说明功能：")
table(["音频文件", "实际鸟种", "时长", "B42 识别", "置信度"],
      [["demo1_rorpar.ogg", "红耳鹎", "8.7 s", "红耳鹎", "99.5%"],
       ["demo2_comsan.ogg", "普通翠鸟", "6.5 s", "普通翠鸟", "99.3%"],
       ["demo3_woosan.ogg", "林八哥", "6.6 s", "林八哥", "96.9%"],
       ["demo_long_houspa.ogg", "家麻雀", "46.4 s", "家麻雀", "94.0%"]])

# 2
h1("第二章 系统概述")
h2("2.1 系统定位")
p("MambaBird 是一套基于深度学习模型的鸟类声音识别与分析平台。用户上传鸟鸣音频后，系统完成解码、单声道化、"
  "重采样与滑窗切分，调用模型输出整段与各时间窗的候选鸟种（Top-5）及置信度，并提供多模型比较、连续音频分析、"
  "音频特征、识别历史、鸟类科普与权限管理。识别结果为辅助参考，不作为物种鉴定的唯一依据。")
h2("2.2 主要功能")
table(["功能", "说明"],
      [["音频上传与预处理", "WAV / MP3 / FLAC / OGG；单声道化、32 kHz 重采样、5 s 窗 / 2.5 s 步长"],
       ["单模型识别", "任选一个模型，输出 182 类 Top-5、整段与分窗结果"],
       ["多模型比较", "任选 2–5 个模型并列识别，对比 Top-1、置信度、设备与耗时"],
       ["连续音频分析", "长音频自动切分为多个窗口，逐窗给出结果"],
       ["音频特征", "波形、STFT、Log-Mel、声学指标"],
       ["识别记录", "自动保存单模型结果；查询、详情、复核、删除"],
       ["鸟类科普", "182 个鸟种卡片、分类筛选与搜索、物种详情与音频库"],
       ["系统管理", "用户列表、设备管理"]])
h2("2.3 用户角色")
table(["角色", "能力"],
      [["普通用户", "注册/登录；单模型识别；多模型比较（不保存）；本人历史；鸟类科普"],
       ["管理员", "全部普通用户能力；比较结果可保存；查看全部记录；复核；用户与设备管理"]])
h2("2.4 技术路线")
p("五个模型分属三条路线：自研 Mamba 系（M0、A42、B42）、迁移学习（Perch-MLP）、融合（Mamba+Perch Fusion）。"
  "它们在 5 秒窗口上输出 182 类分数，由同一套滑窗与聚合逻辑组织结果。模型细节见第四章。")

# 3
h1("第三章 系统设计与功能结构")
p("本章给出系统架构、功能模块、业务流程、音频处理与模型结构的图示，并说明每张图应表达的内容与要点，"
  "供后续重新绘制时参考。")

h2("3.1 总体架构")
pic(FIG / "fig1_architecture.png", 6.0)
fig_caption("图3-1  系统总体架构")
p("图的内容：系统分为六层——用户层（浏览器）、表现层（Vue 3 页面）、接口层（FastAPI 接口与 JWT 鉴权）、"
  "服务层（ModelService 与三个适配器、音频服务、历史与权限服务）、模型层（五个冻结模型与 Perch ONNX）、"
  "数据层（PostgreSQL 与文件存储）。图中应标出浏览器→表现层→接口层→服务层→模型/数据层的调用方向。")
p("要点：前后端分离；三类模型由适配器隔离，单个模型失败不影响其他模型；Perch/Fusion 的 ONNX 编码器在 CPU 运行，"
  "Mamba 系在 GPU；权限校验在接口层完成，而不是只靠界面隐藏。")

h2("3.2 功能模块")
pic(FIG / "fig2_modules.png", 6.0)
fig_caption("图3-2  系统功能模块")
p("图的内容：五个功能模块及子功能——账号与权限（登录、注册、JWT、普通用户/管理员）、声音识别（上传、单模型、"
  "多模型、Top-5）、音频分析（波形、STFT、Log-Mel、滑窗分段）、记录管理（列表、查询、详情、复核/删除）、"
  "系统管理（用户列表、设备管理、模型状态、系统信息）。")
p("要点：五个模块相互独立，由左侧导航组织；“声音识别”负责识别与比较，“音频分析”负责特征展示；"
  "账号与权限模块决定其余模块的可见范围，普通用户看不到用户管理与设备管理。")

h2("3.3 业务流程")
pic(FIG / "fig3_business_flow.png", 6.0)
fig_caption("图3-3  系统业务流程")
p("图的内容：主流程为登录→上传音频→选择模式→提交识别→查看结果；分支包括单模型结果自动保存、"
  "多模型比较不保存（管理员可保存）、查看音频特征、进入历史记录，以及识别失败时的异常提示。")
p("要点：普通用户与管理员在“保存比较结果、查看全部记录、复核”上的差异；失败路径不写入记录；"
  "结果同时包含整段 Top-5 与逐窗分段两个层次。")

h2("3.4 音频识别处理流程")
pic(FIG / "fig4_audio_pipeline.png", 6.0)
fig_caption("图3-4  音频识别处理流程")
p("图的内容：上传校验→解码为单声道→重采样 32 kHz→按 5 秒窗/2.5 秒步长切分→模型预处理（Mamba 的 Log-Mel、"
  "Perch 的原始波形）→逐窗输出 182 类 softmax→整段概率平均与分段 Top-5→展示与保存。")
p("要点：五个模型共享同一套窗口边界，因此分段结果可直接对比；窗口数由时长决定（20 s→7 窗、60 s→23 窗、"
  "180 s→71 窗）；softmax 是排序分数、不是校准概率；Perch 不经过 Log-Mel。")

h2("3.5 模型结构")
pic(FIG / "fig5_models.png", 6.0)
fig_caption("图3-5  五模型结构")
p("图的内容：三条技术路线——Mamba 系（波形→Log-Mel→AudioMamba→分类头→182 类，A42/B42 含 LNRF）、"
  "Perch-MLP（波形→Perch 2.0 ONNX 1536 维→MLP 头→182 类）、Fusion（波形分送 A42 与 Perch，两路各投影到 "
  "256 维，Softmax 门控加权→182 类）。")
p("要点：三条路线的差别在输入与特征，不在输出类别数；Perch 编码器冻结，只训练 MLP 头；Fusion 的 Mamba 分支"
  "固定为 A42，不使用 B42；系统默认模型为 B42。")

h2("3.6 数据与存储")
table(["数据", "内容", "存储"],
      [["用户", "用户名、密码哈希、角色、状态", "users 表"],
       ["识别记录", "音频信息、模型、Top-1/Top-5、耗时、设备、复核状态", "recognition_records 表"],
       ["分窗结果", "每窗起止时间与 Top-5", "记录 JSON / segments"],
       ["设备与物种", "设备编码、物种分类与名称", "devices / bird_species"],
       ["文件", "上传音频、模型权重与 ONNX", "服务器目录"]])

h2("3.7 权限矩阵")
table(["功能", "普通用户", "管理员"],
      [["登录、数据概览", "√", "√"],
       ["单模型识别（自动保存）", "√", "√"],
       ["多模型比较", "√（不保存）", "√（可保存）"],
       ["历史记录范围", "仅本人", "全部"],
       ["删除记录", "仅本人", "全部"],
       ["复核状态调整", "×", "√"],
       ["用户/设备管理", "×", "√"]])

h2("3.8 五张图的内容要点")
table(["图", "核心内容", "要说明的问题"],
      [["图3-1 总体架构", "六层组成与调用关系", "系统由哪些部分组成、请求如何流动、模型与数据在哪里"],
       ["图3-2 功能模块", "五模块及子功能", "软件提供哪些功能、模块如何划分、权限影响哪些模块"],
       ["图3-3 业务流程", "五步主流程与分支", "用户如何完成一次识别、单模型与多模型的差别、失败如何处理"],
       ["图3-4 音频处理流程", "解码→重采样→切窗→推理→聚合", "音频如何变成结果、窗口如何划分、整段与分段如何得到"],
       ["图3-5 模型结构", "三条路线的输入、特征与输出", "五个模型有什么区别、为何结果会不同、默认用哪个"]], fs=9.5)

# 4
h1("第四章 模型与技术术语")
h2("4.1 五个模型")
table(["模型", "标识", "结构", "输入", "参数量", "设备"],
      [["M0-SpecAug", "v5_m0_specaug", "AudioMamba + 分类头", "Log-Mel", "507,190", "GPU"],
       ["A42 HeadCrop", "v5_fa2_lnrf", "AudioMamba + LNRF", "Log-Mel", "507,248", "GPU"],
       ["B42 RandomCrop", "v6_fa2_randomcrop", "同 A42，训练随机裁剪", "Log-Mel", "507,248", "GPU"],
       ["Perch-MLP", "perch_mlp_s42", "Perch ONNX + MLP 头", "原始波形", "883,382（头）", "ONNX CPU + GPU"],
       ["Fusion", "perch_fusion_s42", "A42 + Perch 门控融合", "两路特征", "984,872", "ONNX CPU + GPU"]], fs=9.5)
p("B42 为系统默认模型；Fusion 的 Mamba 分支固定为 A42，不使用 B42。")
h2("4.2 关键术语")
table(["术语", "说明"],
      [["Mamba / AudioMamba", "状态空间模型及其音频版本，用于时序建模"],
       ["LNRF", "局部非线性频率残差，增强 Log-Mel 频率细节"],
       ["随机裁剪", "训练时随机截取 5 秒片段；推理不使用"],
       ["Perch 2.0", "Google 鸟类声学预训练模型，输出 1536 维嵌入"],
       ["ONNX", "开放神经网络交换格式，Perch 以 ONNX 在 CPU 推理"],
       ["MLP 头", "多层感知机分类头（1536→512→182）"],
       ["门控 Fusion", "两路特征投影后用 Softmax 加权融合"],
       ["softmax", "182 类归一化分数，未校准，仅用于排序"],
       ["Top-5", "最高分的 5 个候选鸟种"],
       ["滑窗", "5 s 窗、2.5 s 步长切分长音频"],
       ["懒加载", "Perch/Fusion 首次使用时加载"],
       ["JWT", "基于令牌的登录鉴权"]], fs=10)

# 5
h1("第五章 运行环境与启动")
h2("5.1 环境要求")
table(["类别", "要求"],
      [["操作系统", "Windows 10/11 或 Linux"],
       ["Python", "3.10"],
       ["框架", "PyTorch 2.1.1 + CUDA 11.8；mamba_ssm 1.1.3"],
       ["ONNX Runtime", "1.23.2（CPU）"],
       ["数据库", "PostgreSQL 18.x"],
       ["前端", "Node.js 18+；Vue 3 / Vite 5"],
       ["硬件", "建议 NVIDIA GPU（显存 ≥4 GB）"]])
h2("5.2 启动步骤")
steps(["创建数据库 mambabird，确认可连接；",
       "设置环境变量 DATABASE_URL 与 CORS_ORIGINS；",
       "在 web_app 目录执行 python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000；",
       "在 web_app/frontend 目录执行 npm run build，再执行 npm run preview -- --port 4173；",
       "浏览器访问 http://localhost:4173。"])
h2("5.3 初始账号")
table(["账号", "密码", "角色"],
      [["admin", "初始化时设置（默认 admin123456）", "管理员"],
       ["自行注册", "至少 6 位", "普通用户"]])

# 6
h1("第六章 完整演示流程")
p("本章按“操作步骤—预期结果—图示提示”给出完整演示流程。")
h2("6.1 演示准备")
for t in ["后端启动，日志显示 v5_fa2_lnrf、v5_m0_specaug、v6_fa2_randomcrop 已加载；",
          "前端已构建并启动；",
          "准备普通用户与管理员账号；",
          "准备 4 段演示音频（见 1.4 节）。"]:
    bullet(t)

h2("6.2 登录与注册")
steps(["打开系统地址，进入登录页；",
       "首次使用点击「注册」，输入用户名与密码（至少 6 位），提交；",
       "已有账号直接输入用户名、密码，点击「登 录」。"])
expect(["注册成功自动登录；登录成功进入「数据概览」，右上角显示用户名与角色。"])
shot("S01_login", "图6-1  登录页面", "左侧为系统介绍，右侧为登录/注册卡片。")

h2("6.3 数据概览")
steps(["登录后默认进入「数据概览」；",
       "查看识别总数、鸟种数、待复核数、平均置信度；",
       "查看近 7 日趋势、复核状态分布、常见鸟种 Top 10。"] )
expect(["普通用户只统计本人数据；管理员统计全部数据。"])
shot("S02_dashboard", "图6-2  数据概览", "顶部统计卡片，下方为趋势与分布图。")

h2("6.4 上传音频")
steps(["点击左侧「声音识别」；",
       "将音频拖入上传区，或点击选择文件；",
       "确认文件名、大小，点击播放器试听；",
       "如需更换，点击「移除」后重新上传。"])
expect(["上传成功后显示文件信息与播放器；格式不支持时提示「不支持的音频格式」。"])
shot("S04_upload", "图6-3  上传音频后的识别设置", "文件信息、播放器与识别设置区。")

h2("6.5 单模型识别（B42）")
steps(["确认「识别模式」为「单模型」；",
       "在「识别模型」中选择 FA2-RandomCrop B42（默认）；",
       "点击「开始识别」；",
       "等待完成，查看结果卡片与 Top-5；",
       "向下滚动查看「滑窗分段结果」。"])
expect(["8.7 秒音频切为 3 个窗口；Top-1 为红耳鹎，置信度 99.5%；记录自动保存。"])
shot("S05_single_b42", "图6-4  单模型识别结果（B42）", "主结果卡片与音频/推理信息。")
shot("S06_single_segments", "图6-5  Top-5 与分段结果", "整段 Top-5 与逐窗结果。")

h2("6.6 单模型识别（Perch-MLP）")
steps(["在「识别模型」下拉框选择 Perch-MLP（Perch 迁移学习）；",
       "点击「开始识别」；",
       "查看结果与设备信息。"])
expect(["Top-1 仍为红耳鹎，置信度 97.1%；设备显示 mix(onnx:cpu, head:cuda)。"])
shot("S07_single_perch", "图6-6  单模型识别结果（Perch-MLP）", "切换模型后重新识别。")

h2("6.7 单模型识别（A42）")
steps(["卸载/保留当前音频，选择 FA2-HeadCrop A42；",
       "上传 demo3_woosan.ogg；",
       "点击「开始识别」，查看结果。"])
expect(["Top-1 为林八哥，置信度 98.6%。"])
shot("S07b_single_a42", "图6-7  单模型识别结果（A42）", "A42 与 B42 结构相同、训练方式不同。")

h2("6.8 多模型比较")
steps(["将「识别模式」切换为「多模型（可多选）」；",
       "在「选择模型（2–5 个）」中勾选模型（可全部勾选）；",
       "点击「开始识别」；",
       "在「多模型对比」表中查看各模型的 Top-1、置信度、设备与耗时；",
       "点击下方单选按钮切换查看某个模型的详细结果。"])
expect(["五个模型对同一段普通翠鸟音频均给出正确鸟种，置信度 94%–99%；普通用户比较结果不保存。"])
shot("S12_multi_select", "图6-8  多模型选择", "多选下拉框与已选模型标签。")
shot("S13_multi_result", "图6-9  多模型对比结果（五模型）", "对比表 + 主结果卡片。")

h2("6.9 连续音频与滑窗分段")
steps(["上传 demo_long_houspa.ogg（46.4 秒）；",
       "选择 B42，点击「开始识别」；",
       "查看结果卡片中的滑窗数；",
       "向下滚动查看分段表；",
       "切换到「音频特征」查看窗口划分。"])
expect(["46.4 秒切为 17 个窗口；分段表逐行显示时间段与结果。"])
shot("S14_long_result", "图6-10  长音频识别结果", "46.4 秒、17 个窗口。")
shot("S14b_long_segments", "图6-11  长音频分段结果", "时间轴与分段表。")

h2("6.10 音频特征分析")
steps(["识别完成后点击「音频特征」页签；",
       "查看波形与窗口划分；",
       "在频谱区点击「STFT 频谱」，再点击「Log-Mel 频谱」切换；",
       "在右上角选择显示频段；",
       "展开「声学指标」查看时长、RMS、峰值。"])
expect(["波形、频谱与声学指标随音频显示；特征分析不改变识别结果。"])
shot("S08_waveform", "图6-12  音频波形", "窗口划分与段号。")
shot("S09_stft", "图6-13  STFT 频谱", "时间 × 频率能量。")
shot("S10_logmel", "图6-14  Log-Mel 频谱", "Mel 频带对数能量。")
shot("S11_acoustics", "图6-15  声学指标", "时长、RMS、峰值等。")

h2("6.11 识别记录")
steps(["点击左侧「识别记录」；",
       "输入关键词，或选择鸟种、模型、设备、复核状态、日期范围；",
       "点击「查询」；",
       "点击记录或「详情」查看详情页。"])
expect(["普通用户仅看到本人记录；管理员看到全部记录。"])
shot("S15_history", "图6-16  识别记录列表", "筛选条件与记录列表。")
shot("S16_detail", "图6-17  识别记录详情", "音频、结果、分窗与声学分析。")

h2("6.12 管理员复核")
steps(["使用管理员账号登录；",
       "进入「识别记录」，在列表中找到待复核记录；",
       "点击该行「复核」按钮；",
       "在「记录复核」弹窗中选择复核结果（待复核/可信/不可信/已确认）；",
       "填写复核备注（可选）；",
       "点击「确认提交」。"])
expect(["弹窗显示记录 ID 与当前状态；提交后列表中的复核状态更新，历史记录与统计随之变化。"])
shot("S22_admin_history", "图6-18  管理员视角的识别记录", "列表操作列出现「复核」按钮。")
shot("S23_review_dialog", "图6-19  记录复核弹窗", "状态选项与备注输入框。")

h2("6.13 用户管理与设备管理")
steps(["管理员登录后，点击左侧「后台管理」；",
       "进入「用户管理」，查看用户名、角色、状态、创建时间与最近登录；",
       "进入「设备管理」，查看设备编码、名称、状态；",
       "如需新增/编辑设备，使用页面按钮操作。"])
expect(["用户列表只读展示；设备可维护，普通用户上传默认归属 USER-UPLOAD。"])
shot("S17_users", "图6-20  用户管理", "用户、角色、状态与时间。")
shot("S18_devices", "图6-21  设备管理", "设备编码、名称与状态。")

h2("6.14 鸟类科普与物种详情")
steps(["点击左侧「鸟类科普」；",
       "在左侧「分类（目·科）」中选择目或科，或在右上角搜索框输入鸟名/学名/代码；",
       "浏览鸟种卡片（图片、中文名、学名、代码、科）；",
       "点击卡片进入「鸟种详情」；",
       "查看形态特征、鸣声特点、习性与栖息、保护级别与分类；",
       "在「鸟类音频库」中试听该物种的音频记录；",
       "点击「返回鸟类科普」回到列表。"])
expect(["列表显示共 182 个鸟种，可按分类筛选；详情页显示图片、分类、英文名/学名/拉丁名、音频数量与音频列表。"])
shot("S20_species", "图6-22  鸟类科普（鸟类图谱）", "分类树、搜索框与鸟种卡片。")
shot("S21_species_detail_comsan", "图6-23  鸟种详情", "形态、鸣声、习性与音频库。")

h2("6.15 异常提示")
steps(["进入「声音识别」，上传一个非音频文件（如 .txt）；",
       "点击「开始识别」；",
       "观察页面提示。"])
expect(["提示「不支持的音频格式」，不进入识别与入库流程。"])
shot("S19_error", "图6-24  异常提示", "格式校验失败的提示信息。")

# 7
h1("第七章 功能详解")
h2("7.1 识别模式与结果")
p("单模型模式选择一个模型，结果自动保存；多模型模式选择 2–5 个模型，结果区出现对比表，普通用户不保存。"
  "整段结果为各窗 softmax 平均，分段结果保留每窗 Top-5；置信度为排序分数，未经校准。")
h2("7.2 音频特征")
p("包含识别时间轴（波形 + 分段表 + 单段 Top-5）、频谱（STFT / Log-Mel 切换）、声学指标。"
  "Perch-MLP 的模型输入是原始波形，界面中的 Log-Mel 只是可视化。")
h2("7.3 记录与复核")
p("记录支持关键词、鸟种、模型、设备、复核状态、日期筛选；所有者或管理员可删除；"
  "管理员可复核并填写备注，状态包括待复核、可信、不可信、已确认。")
h2("7.4 鸟类科普")
p("按目、科浏览 182 个鸟种，支持搜索；详情页展示形态、鸣声、习性、保护级别与音频库，"
  "并可从识别结果中的「查看鸟类科普」跳转。")
h2("7.5 系统管理")
p("管理员可查看用户列表、维护设备、查看模型与运行状态；模型通过 model_config.py 静态配置，修改后重启生效。")

# 8
h1("第八章 常见问题与错误提示")
table(["现象", "原因", "处理"],
      [["提示「不支持的音频格式」", "扩展名不在 wav/mp3/flac/ogg 内", "转换格式后重试"],
       ["提示「上传文件为空」", "文件为 0 字节", "检查文件完整性"],
       ["「开始识别」不可点击", "未上传文件，或多模型少于 2 个", "上传音频并至少选两个模型"],
       ["提示「模型未加载」", "权重缺失或加载失败", "检查权重路径与日志"],
       ["Perch/Fusion 首次较慢", "ONNX 懒加载", "首次等待数秒"],
       ["登录后跳回登录页", "令牌过期或后端不可达", "重新登录，检查 CORS"],
       ["页面空白/样式错乱", "静态资源未正确部署", "重新构建并刷新"],
       ["数据库连接失败", "DATABASE_URL 错误", "检查连接串与数据库"]])
p("错误信息：不支持的音频格式 / 未知模型 / 模型未加载 / 所有模型推理失败 / 记录不存在或无权限。")

# 9
h1("第九章 使用注意事项")
h2("9.1 音频质量")
for t in ["使用背景噪声小、目标鸟鸣清晰的录音；",
          "采样率建议 16 kHz 以上；",
          "单声道/立体声均可，系统自动合并；",
          "单次上传建议不超过 1 分钟；",
          "避免削波与长时间静音。"]:
    bullet(t)
h2("9.2 结果解释")
for t in ["置信度是 softmax 排序分数，不是校准概率；",
          "分窗结果受 5 秒窗口限制，不能当作精确事件定位；",
          "训练分布外的物种/地区可能表现下降；",
          "重要结论应结合专家复核与地理、季节信息；",
          "不要直接用于执法或保护决策。"]:
    bullet(t)
h2("9.3 数据与合规")
for t in ["仅上传拥有合法使用权限的音频；",
          "不得上传涉及他人隐私或未经授权的录音；",
          "遵守当地野生动物录音与数据共享法规；",
          "合理使用系统，不进行高频请求或干扰服务。"]:
    bullet(t)

# 附录
h1("附录 A  图件与截图清单")
p("本手册的 5 张设计图（系统架构、功能模块、业务流程、音频处理、模型结构）以文字说明形式给出，"
  "其内容与要点见 3.1～3.5 与 3.8 节。界面截图共 24 张，均来自 V1.0 最终构建。")
table(["图号", "内容", "文件"],
      [["图6-1", "登录页", "S01_login.png"],
       ["图6-2", "数据概览", "S02_dashboard.png"],
       ["图6-3", "上传音频", "S04_upload.png"],
       ["图6-4", "B42 结果", "S05_single_b42.png"],
       ["图6-5", "Top-5 与分段", "S06_single_segments.png"],
       ["图6-6", "Perch 结果", "S07_single_perch.png"],
       ["图6-7", "A42 结果", "S07b_single_a42.png"],
       ["图6-8", "多模型选择", "S12_multi_select.png"],
       ["图6-9", "五模型对比", "S13_multi_result.png"],
       ["图6-10", "长音频结果", "S14_long_result.png"],
       ["图6-11", "长音频分段", "S14b_long_segments.png"],
       ["图6-12", "波形", "S08_waveform.png"],
       ["图6-13", "STFT", "S09_stft.png"],
       ["图6-14", "Log-Mel", "S10_logmel.png"],
       ["图6-15", "声学指标", "S11_acoustics.png"],
       ["图6-16", "历史列表", "S15_history.png"],
       ["图6-17", "记录详情", "S16_detail.png"],
       ["图6-18", "管理员记录", "S22_admin_history.png"],
       ["图6-19", "复核弹窗", "S23_review_dialog.png"],
       ["图6-20", "用户管理", "S17_users.png"],
       ["图6-21", "设备管理", "S18_devices.png"],
       ["图6-22", "鸟类科普", "S20_species.png"],
       ["图6-23", "鸟种详情", "S21_species_detail_comsan.png"],
       ["图6-24", "异常提示", "S19_error.png"]], fs=9)

h1("附录 B  术语表")
table(["术语", "说明"],
      [["M0 / A42 / B42", "Mamba 系三个模型；B42 为默认"],
       ["LNRF", "局部非线性频率残差"],
       ["Perch-MLP", "Perch 冻结编码器 + MLP 分类头"],
       ["Fusion", "A42 与 Perch 门控融合"],
       ["ONNX", "开放神经网络交换格式"],
       ["Top-5", "最高分 5 个候选"],
       ["滑窗", "5 s 窗 / 2.5 s 步长"],
       ["复核", "管理员对记录标记可信/不可信/已确认"]], fs=10)

doc.save(OUT)
print("saved", OUT, f"{OUT.stat().st_size/1024:.0f} KB")
print("paragraphs:", len(doc.paragraphs), "| tables:", len(doc.tables), "| images:", len(doc.inline_shapes))
