# -*- coding: utf-8 -*-
"""生成 MambaBird V1.0 用户手册 V2（改进版）。"""
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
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
sec.top_margin = Cm(2.4); sec.bottom_margin = Cm(2.2)
sec.left_margin = Cm(2.0); sec.right_margin = Cm(2.0)

style = doc.styles["Normal"]
style.font.name = "宋体"
style.font.size = Pt(12)
style._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
style.paragraph_format.line_spacing = 1.5
style.paragraph_format.space_after = Pt(6)


def set_font(run, name="宋体", size=12, bold=False, color=None):
    run.font.name = name; run.font.size = Pt(size); run.bold = bold
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    if color: run.font.color.rgb = RGBColor(*color)


_h1_state = {"first": True}


def h1(text):
    p = doc.add_heading(level=1); r = p.add_run(text); set_font(r, "黑体", 18, True)
    if not _h1_state["first"]:
        p.paragraph_format.page_break_before = True
    _h1_state["first"] = False
    p.paragraph_format.space_before = Pt(18); p.paragraph_format.space_after = Pt(10)


def h2(text):
    p = doc.add_heading(level=2); r = p.add_run(text); set_font(r, "黑体", 15, True)
    p.paragraph_format.space_before = Pt(14); p.paragraph_format.space_after = Pt(8)


def h3(text):
    p = doc.add_heading(level=3); r = p.add_run(text); set_font(r, "黑体", 13, True)
    p.paragraph_format.space_before = Pt(10); p.paragraph_format.space_after = Pt(6)


def p(text, prefix=None, indent=True):
    par = doc.add_paragraph()
    if indent: par.paragraph_format.first_line_indent = Pt(24)
    if prefix:
        r = par.add_run(prefix); set_font(r, "宋体", 12, True)
    r = par.add_run(text); set_font(r, "宋体", 12)


def bullet(text):
    par = doc.add_paragraph(style="List Bullet")
    r = par.add_run(text); set_font(r, "宋体", 12)


def numbered(text):
    par = doc.add_paragraph(style="List Number")
    r = par.add_run(text); set_font(r, "宋体", 12)


def table(headers, rows, widths=None, fs=10.5, fill="E8F3EC"):
    t = doc.add_table(rows=1, cols=len(headers)); t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    trPr0 = t.rows[0]._tr.get_or_add_trPr()
    trPr0.append(OxmlElement("w:tblHeader"))
    for i, h in enumerate(headers):
        c = t.rows[0].cells[i]; c.text = ""
        par = c.paragraphs[0]; par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        par.paragraph_format.space_before = Pt(0)
        par.paragraph_format.space_after = Pt(0)
        par.paragraph_format.line_spacing = 1.0
        r = par.add_run(h); set_font(r, "黑体", fs, True)
        shd = OxmlElement("w:shd"); shd.set(qn("w:fill"), fill)
        c._tc.get_or_add_tcPr().append(shd)
    for row in rows:
        tr = t.add_row()
        cells = tr.cells
        trPr = tr._tr.get_or_add_trPr()
        cant = OxmlElement("w:cantSplit")
        trPr.append(cant)
        for i, v in enumerate(row):
            cells[i].text = ""
            par = cells[i].paragraphs[0]
            par.paragraph_format.space_before = Pt(0)
            par.paragraph_format.space_after = Pt(0)
            par.paragraph_format.line_spacing = 1.0
            r = par.add_run(str(v)); set_font(r, "宋体", fs)
            cells[i].vertical_alignment = 1
    # 除最后一行外，保持与下一行同页，避免表格只剩一行被挤到下一页
    for row in t.rows[:-1]:
        for c in row.cells:
            for par in c.paragraphs:
                par.paragraph_format.keep_with_next = True
    # 不设置固定列宽：由 Word 自动布局，避免宽表被压缩导致行高裁切
    if widths:
        pass
    tail = doc.add_paragraph()
    tail.paragraph_format.space_before = Pt(2)
    tail.paragraph_format.space_after = Pt(2)
    tail.paragraph_format.line_spacing = 1.0


def pic(path, width=6.6):
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    doc.add_picture(str(path), width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER


def fig_caption(text):
    par = doc.add_paragraph(); par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = par.add_run(text); set_font(r, "宋体", 10)
    par.paragraph_format.space_after = Pt(4)


def fig_note(text):
    """截图下方的说明（小字，左对齐）。"""
    par = doc.add_paragraph()
    par.paragraph_format.left_indent = Cm(0.4)
    r = par.add_run("图示说明：" + text)
    set_font(r, "宋体", 10, color=(0x55, 0x66, 0x5d))
    par.paragraph_format.space_after = Pt(12)


def page_break():
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def footer_page():
    par = doc.sections[0].footer.paragraphs[0]
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = par.add_run()
    a = OxmlElement("w:fldChar"); a.set(qn("w:fldCharType"), "begin")
    ins = OxmlElement("w:instrText"); ins.set(qn("xml:space"), "preserve"); ins.text = "PAGE"
    b = OxmlElement("w:fldChar"); b.set(qn("w:fldCharType"), "end")
    run._r.append(a); run._r.append(ins); run._r.append(b)
    set_font(run, "宋体", 9)


def header_text(t):
    hp = doc.sections[0].header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r = hp.add_run(t); set_font(r, "宋体", 9, color=(0x66, 0x66, 0x66))


header_text("MambaBird 鸟类声音智能识别系统 V1.0  用户手册")
footer_page()

# ---------------- 封面 ----------------
for _ in range(5): doc.add_paragraph()
par = doc.add_paragraph(); par.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = par.add_run("MambaBird 鸟类声音智能识别系统"); set_font(r, "黑体", 28, True, (0x1f, 0x4d, 0x3a))
par = doc.add_paragraph(); par.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = par.add_run("用 户 手 册"); set_font(r, "黑体", 24, True, (0x2f, 0x80, 0x62))
for _ in range(2): doc.add_paragraph()
par = doc.add_paragraph(); par.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = par.add_run("（V1.0 · 操作与演示说明）"); set_font(r, "宋体", 13, color=(0x55, 0x66, 0x5d))
for _ in range(6): doc.add_paragraph()
for line in ["软件版本：V1.0", "文档版本：V1.0", "编制日期：2026 年 11 月"]:
    par = doc.add_paragraph(); par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = par.add_run(line); set_font(r, "宋体", 12)

# ---------------- 目录 ----------------
h1("目  录")
par = doc.add_paragraph(); run = par.add_run()
a = OxmlElement("w:fldChar"); a.set(qn("w:fldCharType"), "begin")
ins = OxmlElement("w:instrText"); ins.set(qn("xml:space"), "preserve"); ins.text = 'TOC \\o "1-3" \\h \\z \\u'
b = OxmlElement("w:fldChar"); b.set(qn("w:fldCharType"), "separate")
c = OxmlElement("w:fldChar"); c.set(qn("w:fldCharType"), "end")
run._r.append(a); run._r.append(ins); run._r.append(b); run._r.append(c)
par = doc.add_paragraph(); r = par.add_run("（在 Word 中右键“更新域”生成带页码的目录）")
set_font(r, "宋体", 9, color=(0x99, 0x99, 0x99))

# ---------------- 1 文档说明 ----------------
h1("第一章 文档说明")
h2("1.1 编写目的")
p("本手册面向 MambaBird 鸟类声音智能识别系统 V1.0 的使用者与验收人员，说明系统定位、功能组成、"
  "模型与技术术语、运行环境、完整演示流程、各功能页面的操作方法，以及常见问题与使用注意事项。"
  "手册中的操作步骤均按 V1.0 最终界面编写，可直接用于演示、培训与验收。")
h2("1.2 适用对象")
table(["对象", "阅读重点"],
      [["普通用户", "第 5～7 章：登录、上传、单模型/多模型识别、特征分析、历史记录"],
       ["管理员", "第 7 章：记录复核、用户列表、设备管理；第 5 章：部署与启动"],
       ["演示/验收人员", "第 6 章完整演示脚本；附录 A 截图清单"],
       ["开发维护人员", "第 3～5 章：架构、模块、模型、环境与启动"]],
      widths=[3.6, 11.4])
h2("1.3 约定")
for t in ["界面按钮、菜单、标签统一用「」标注，例如「开始识别」「音频特征」。",
          "截图下方均附“图示说明”，解释该图展示的内容与观察要点。",
          "【图 X-X】为图号；附录 A 给出全部截图与设计图的文件对应关系。",
          "【用户】表示所有登录用户可用；【管理员】表示仅管理员可用。"]:
    bullet(t)
h2("1.4 演示素材")
p("手册演示使用 BirdCLEF2024 训练集中的鸟类音频（非测试集），系统对演示音频的识别结果如下表，"
  "用于说明功能而非评价模型：")
table(["演示音频", "实际鸟种", "时长", "B42 识别结果", "置信度"],
      [["demo1_rorpar.ogg", "红耳鹎（rorpar）", "8.7 s", "红耳鹎", "99.5%"],
       ["demo2_comsan.ogg", "普通翠鸟（comsan）", "6.5 s", "普通翠鸟", "99.3%"],
       ["demo3_woosan.ogg", "林八哥（woosan）", "6.6 s", "林八哥", "96.9%"],
       ["demo_long_houspa.ogg", "家麻雀（houspa）", "46.4 s", "家麻雀", "94.0%"]],
      widths=[4.2, 4.0, 1.8, 3.2, 1.8])

# ---------------- 2 系统概述 ----------------
h1("第二章 系统概述")
h2("2.1 系统定位")
p("MambaBird 鸟类声音智能识别系统是一套基于深度学习模型的鸟类声音识别与分析平台。用户通过浏览器上传鸟鸣音频，"
  "系统完成音频解码、单声道化、重采样与滑动窗口切分，调用内置模型给出整段音频与各时间窗口的候选鸟种（Top-5）、"
  "置信度分数和波形、频谱等特征，并提供多模型比较、识别历史、鸟类科普与权限管理等功能。")
p("系统定位为“识别与分析辅助工具”：所有输出均为模型预测结果，用于学习、研究与初步筛查，"
  "不作为物种鉴定的唯一依据。")
h2("2.2 主要功能")
table(["功能模块", "功能说明"],
      [["音频上传与预处理", "支持 WAV / MP3 / FLAC / OGG；自动单声道化并重采样到 32 kHz"],
       ["单模型识别", "任选一个模型识别，输出 182 类 Top-5、整段结果与分窗结果"],
       ["多模型比较", "任选 2–5 个模型并列识别，对比 Top-1、置信度、设备与耗时"],
       ["连续音频分析", "按 5 秒窗口、2.5 秒步长切分，给出每个时间段的结果"],
       ["音频特征分析", "波形、STFT 频谱、Log-Mel 频谱、声学指标（RMS/峰值等）"],
       ["历史记录", "自动保存单模型识别；条件查询、详情查看、复核与删除"],
       ["鸟类科普", "按分类浏览物种信息"],
       ["系统管理", "用户列表、设备管理、模型与运行状态查看（管理员）"]],
      widths=[4.2, 10.8])
h2("2.3 用户角色")
table(["角色", "能力"],
      [["普通用户", "注册/登录；单模型识别；多模型比较（结果不保存）；查看本人历史；浏览鸟类科普"],
       ["管理员", "普通用户全部能力；多模型比较可保存；查看全部记录；复核状态调整；用户列表；设备管理"]],
      widths=[3.2, 11.8])

h2("2.4 技术路线概览")
p("系统内置三条技术路线的五个模型：自研 Mamba 系（M0、A42、B42）、迁移学习路线（Perch-MLP）、"
  "融合路线（Mamba+Perch Fusion）。三条路线的输入与特征处理不同，但都在 5 秒窗口上输出 182 类分数，"
  "并由同一套滑窗与聚合逻辑组织结果。具体结构见第三章，模型名称与术语见第四章。")

# ---------------- 3 系统设计 ----------------
h1("第三章 系统设计与模块组成")
h2("3.1 总体架构")
p("系统采用前后端分离架构，分为用户、前端表现层、后端接口层、服务层、模型层与数据层，如图 3-1 所示。")
pic(FIG / "fig1_architecture.png", 6.3)
fig_caption("图3-1  系统总体架构")
fig_note("浏览器通过 HTTP 访问 Vue 前端；前端以 REST/JSON 调用 FastAPI 接口；接口层把请求分发给模型服务与业务服务；"
         "模型服务按模型类型调用对应适配器；数据持久化到 PostgreSQL，音频与权重存放在服务器文件系统。")
table(["层次", "主要组成", "职责"],
      [["用户层", "Chrome / Edge 等浏览器", "页面访问、上传音频、查看结果"],
       ["表现层", "Vue 3 + TypeScript + Vite + Element Plus", "页面渲染、交互控制、调用接口"],
       ["接口层", "FastAPI + Uvicorn", "鉴权、校验、路由、统一错误返回"],
       ["服务层", "ModelService、适配器、音频服务、历史/权限服务", "模型加载与推理、音频处理、数据访问"],
       ["模型层", "五个冻结模型 + Perch ONNX", "逐窗分类，输出 182 类分数"],
       ["数据层", "PostgreSQL、文件存储", "用户、记录、分窗、设备、物种、音频"]],
      widths=[2.6, 6.4, 6.0])

h2("3.2 功能模块")
p("系统功能划分为账号与权限、声音识别、音频分析、记录管理、系统管理五个模块，如图 3-2 所示。")
pic(FIG / "fig2_modules.png", 6.3)
fig_caption("图3-2  系统功能模块")
fig_note("五个模块通过左侧导航组织；账号与权限模块决定其余模块的可见范围，普通用户看不到“用户管理/设备管理”。")

h2("3.3 业务流程")
p("系统主业务流程为：登录 → 上传音频 → 选择识别模式 → 提交识别 → 查看结果，如图 3-3 所示。")
pic(FIG / "fig3_business_flow.png", 6.3)
fig_caption("图3-3  系统业务流程")
fig_note("单模型结果自动保存；多模型比较默认不保存，管理员发起的比较可保存；异常情况返回提示且不写入记录。")

h2("3.4 音频识别处理流程")
p("音频从上传到结果输出的处理步骤如图 3-4 所示。五个模型共享同一套窗口边界（5 秒窗、2.5 秒步长）。")
pic(FIG / "fig4_audio_pipeline.png", 6.3)
fig_caption("图3-4  音频识别处理流程")
fig_note("注意：Mamba 系的 Log-Mel 由模型内部完成；Perch 直接把原始波形送入 ONNX 编码器；"
         "整段结果是各窗口 softmax 的算术平均，分段结果保留每个窗口的 Top-5。")

h2("3.5 模型结构")
p("三条技术路线的输入、特征与输出如图 3-5 所示。")
pic(FIG / "fig5_models.png", 6.3)
fig_caption("图3-5  五模型结构示意")
fig_note("Mamba 系（M0/A42/B42）共享 AudioMamba 主干，A42 与 B42 额外含局部非线性频率残差（LNRF）；"
         "B42 与 A42 结构相同，仅训练时的裁剪方式不同。Perch-MLP 使用 Perch 2.0 冻结编码器输出 1536 维嵌入，"
         "再经 MLP 分类。Fusion 将 A42 的 128 维特征与 Perch 的 1536 维嵌入分别投影到 256 维，"
         "通过样本级 Softmax 门控加权后分类；其 Mamba 分支固定为 A42。")

h2("3.6 数据与存储")
table(["数据", "内容", "存储"],
      [["用户", "用户名、密码哈希、角色、状态", "PostgreSQL users 表"],
       ["识别记录", "音频信息、模型、Top-1/Top-5、耗时、设备", "recognition_records 表"],
       ["分窗结果", "每窗起止时间与 Top-5", "segments 表 / 记录 JSON"],
       ["设备与物种", "设备编码、物种分类与名称", "devices / bird_species 表"],
       ["音频文件", "上传的原始音频", "服务器上传目录"],
       ["模型权重", "五个模型与 Perch ONNX", "项目 outputs 目录"]],
      widths=[3.0, 7.4, 5.0])

h2("3.7 权限矩阵")
table(["功能", "普通用户", "管理员"],
      [["登录、数据概览", "√", "√"],
       ["单模型识别（自动保存）", "√", "√"],
       ["多模型比较", "√（不保存）", "√（可保存）"],
       ["历史记录范围", "仅本人", "全部"],
       ["删除记录", "仅本人", "全部"],
       ["复核状态调整", "×", "√"],
       ["用户列表", "×", "√"],
       ["设备管理", "×", "√"]],
      widths=[7.0, 4.5, 3.5])

# ---------------- 4 模型与术语 ----------------
h1("第四章 模型与技术术语")
h2("4.1 五个模型的详细说明")
table(["模型名称", "标识", "结构", "输入与特征", "参数量", "运行设备"],
      [["M0-SpecAug", "v5_m0_specaug", "AudioMamba 主干 + 分类头", "波形 → 模型内 Log-Mel", "507,190", "GPU"],
       ["FA2-HeadCrop A42", "v5_fa2_lnrf", "AudioMamba + LNRF 频率残差", "波形 → Log-Mel → LNRF", "507,248", "GPU"],
       ["FA2-RandomCrop B42", "v6_fa2_randomcrop", "同 A42，训练用随机时间裁剪", "波形 → Log-Mel → LNRF", "507,248", "GPU"],
       ["Perch-MLP", "perch_mlp_s42", "Perch 2.0 编码器 + MLP 头", "原始波形 → ONNX 1536 维 → MLP", "883,382（头）", "ONNX CPU + 头 GPU"],
       ["Mamba+Perch Fusion", "perch_fusion_s42", "A42 特征与 Perch 特征门控融合", "两路特征 → 投影 → 门控 → 分类", "984,872（含冻结主干）", "ONNX CPU + GPU"]],
      widths=[3.2, 3.0, 4.2, 4.4, 2.2, 2.4], fs=9.5)
p("逐条说明：")
for t in ["M0-SpecAug：基础对照模型，使用 AudioMamba 主干与统一分类头，训练时使用 SpecAugment；"
          "用于说明“不加频率残差”时的表现。",
          "FA2-HeadCrop A42：在 M0 基础上加入局部非线性频率残差（LNRF），训练时固定使用音频头部 5 秒；"
          "是随机裁剪实验的对照组。",
          "FA2-RandomCrop B42：结构同 A42，训练时在音频内随机截取时间片段，使模型见到更多时间位置；"
          "推理时仍使用确定性的滑窗输入，不使用随机裁剪。B42 为系统默认模型。",
          "Perch-MLP：使用 Google Perch 2.0 声学模型作为冻结特征提取器（ONNX 格式，输出 1536 维嵌入），"
          "再训练一个轻量 MLP 分类头；输入是原始波形，不经过 Mamba 的 Log-Mel。",
          "Mamba+Perch Fusion：同时使用 A42 的 128 维池化特征与 Perch 的 1536 维嵌入，两路分别投影到 256 维，"
          "再由 Softmax 门控按样本加权融合；Mamba 分支固定为 A42，不使用 B42。"]:
    bullet(t)

h2("4.2 关键术语")
table(["术语", "说明"],
      [["Mamba / AudioMamba", "一种状态空间模型（State Space Model），用于对音频时序建模；AudioMamba 是其音频版本"],
       ["LNRF", "局部非线性频率残差（Local Nonlinear Frequency Residual），在 Log-Mel 频带上做局部非线性变换，增强频率细节"],
       ["随机裁剪（Random Crop）", "训练时在音频内随机截取 5 秒片段，使模型适应不同时间位置；仅用于训练，推理不使用"],
       ["Perch 2.0", "Google 开源的鸟类声学预训练模型，输入原始音频，输出 1536 维嵌入"],
       ["ONNX", "开放神经网络交换格式；Perch 编码器以 ONNX 形式部署，使用 ONNX Runtime 在 CPU 推理"],
       ["MLP 头", "多层感知机分类头；Perch-MLP 中为 LayerNorm → Linear(1536,512) → GELU → Linear(512,182)"],
       ["Fusion / 门控", "两路特征分别投影后，用 Softmax 计算每个样本的两路权重并加权求和"],
       ["softmax", "把 182 个类别的分数归一化为和为 1 的分布；本系统分数未做概率校准，仅用于排序"],
       ["Top-5", "分数最高的 5 个候选鸟种"],
       ["滑窗", "把长音频按 5 秒窗口、2.5 秒步长切分，逐窗识别后再聚合"],
       ["懒加载", "Perch/Fusion 在首次使用时才加载，减少启动时间与显存占用"],
       ["JWT", "基于令牌的登录鉴权；后端据此判断普通用户或管理员"]],
      widths=[4.2, 10.8])

# ---------------- 5 运行环境 ----------------
h1("第五章 运行环境与启动")
h2("5.1 硬件与软件要求")
table(["类别", "要求"],
      [["操作系统", "Windows 10/11 或 Linux"],
       ["Python", "3.10（部署环境 3.10.20）"],
       ["深度学习框架", "PyTorch 2.1.1 + CUDA 11.8；mamba_ssm 1.1.3"],
       ["ONNX Runtime", "1.23.2（CPU）"],
       ["数据库", "PostgreSQL 18.x"],
       ["前端", "Node.js 18+；Vue 3 / Vite 5"],
       ["浏览器", "Chrome / Edge 等现代浏览器"],
       ["硬件", "建议 NVIDIA GPU（显存 ≥4 GB）；CPU 可运行但较慢"]],
      widths=[3.4, 11.6])

h2("5.2 数据库与模型文件准备")
for t in ["创建 PostgreSQL 数据库（默认 mambabird），并确保后端可连接；",
          "确认五个模型权重与 Perch ONNX 文件位于项目 outputs 目录的对应位置；",
          "首次部署可运行初始化脚本创建表结构、导入鸟种与管理员账号。"]:
    bullet(t)

h2("5.3 启动步骤")
p("（1）设置环境变量并启动后端：")
par = doc.add_paragraph(); r = par.add_run(
    "set DATABASE_URL=postgresql+asyncpg://postgres:密码@localhost:5432/mambabird\n"
    "set CORS_ORIGINS=http://localhost:5173,http://localhost:4173\n"
    "python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000")
set_font(r, "Consolas", 10)
p("（2）构建并启动前端：")
par = doc.add_paragraph(); r = par.add_run("npm run build\nnpm run preview -- --port 4173")
set_font(r, "Consolas", 10)
p("（3）浏览器访问 http://localhost:4173（或部署后的域名）。")

h2("5.4 初始账号")
table(["账号", "密码", "角色"],
      [["admin", "初始化时设置（默认 admin123456）", "管理员"],
       ["自行注册", "注册时设置（至少 6 位）", "普通用户"]],
      widths=[4.0, 8.0, 3.0])

# ---------------- 6 演示流程 ----------------
h1("第六章 完整演示流程")
p("本章给出一套可直接用于演示与验收的流程，约 15 分钟。每一步包含操作、预期结果与截图说明。"
  "演示音频见 1.4 节。")
h2("6.1 演示准备")
for t in ["后端已启动，日志显示 v5_fa2_lnrf、v5_m0_specaug、v6_fa2_randomcrop 已加载；",
          "前端已构建并启动，浏览器可打开登录页；",
          "准备普通用户账号（可现场注册）与管理员账号；",
          "准备 4 段演示音频（3 段短音频、1 段 46 秒长音频）。"]:
    bullet(t)

h2("6.2 登录与注册")
p("操作：浏览器打开系统地址，进入登录页。普通用户可切换到「注册」页签创建账号，管理员使用已有账号登录。")
pic(SHOT / "crop" / "S01_login.png", 6.2)
fig_caption("图6-1  登录页面")
fig_note("左侧为系统介绍与鸟类主题图，右侧为登录/注册卡片。输入用户名、密码后点击「登 录」进入系统；"
         "首次使用可点「注册」创建普通用户。")
p("预期结果：登录成功后自动进入「数据概览」页面，右上角显示用户名与角色标签。")

h2("6.3 认识主界面")
p("操作：观察左侧菜单、顶部栏与内容区。")
pic(SHOT / "crop" / "S02_dashboard.png", 6.2)
fig_caption("图6-2  数据概览（主界面）")
fig_note("左侧菜单为数据概览、声音识别、识别记录、鸟类科普；管理员额外显示设备管理与用户管理。"
         "概览页展示识别总数、鸟种数、待复核数、平均置信度、最近记录与模型使用分布。")

h2("6.4 上传音频")
p("操作：点击左侧「声音识别」，将音频拖入上传区或点击选择文件。")
pic(SHOT / "crop" / "S04_upload.png", 6.2)
fig_caption("图6-3  上传音频后的识别设置")
fig_note("上传后显示文件名、大小与播放器，可先试听。识别模式默认「单模型」，识别模型默认 B42。"
         "页面提示说明系统按 5 秒窗口 / 2.5 秒步长推理。")

h2("6.5 示例一：单模型识别（B42）")
p("操作：保持「单模型」与默认 B42，点击「开始识别」。")
pic(SHOT / "crop" / "S05_single_b42.png", 6.2)
fig_caption("图6-4  单模型识别结果（B42，红耳鹎 99.5%）")
fig_note("结果卡片显示 Top-1 鸟种（中文名、学名、代码）、置信度，以及时长、采样率、推理耗时、滑窗数等信息；"
         "下方为整段 Top-5 候选与滑窗分段结果。")
pic(SHOT / "crop" / "S06_single_segments.png", 6.2)
fig_caption("图6-5  Top-5 与分段结果（B42）")
fig_note("整段 Top-5 为各窗口概率平均后的排序；分段结果逐窗展示时间范围与 Top-5，可展开查看。"
         "8.7 秒音频被切分为 3 个窗口。")

h2("6.6 示例二：切换 Perch-MLP")
p("操作：在「识别模型」下拉框选择 Perch-MLP（Perch 迁移学习），再次点击「开始识别」。")
pic(SHOT / "crop" / "S07_single_perch.png", 6.2)
fig_caption("图6-6  单模型识别结果（Perch-MLP，红耳鹎 97.1%）")
fig_note("切换模型后使用同一音频重新识别。Perch-MLP 使用原始波形经 ONNX 编码器提取特征，"
         "界面显示的设备为 mix(onnx:cpu, head:cuda)。两个模型对同一音频均给出正确鸟种，置信度不同属正常现象。")

h2("6.7 示例三：切换 A42")
p("操作：选择 FA2-HeadCrop A42，识别另一段音频（林八哥）。")
pic(SHOT / "crop" / "S07b_single_a42.png", 6.2)
fig_caption("图6-7  单模型识别结果（A42，林八哥 98.6%）")
fig_note("A42 与 B42 结构相同、训练裁剪不同。演示时可通过下拉框在多个模型间切换，观察同一功能的模型差异。")

h2("6.8 多模型比较")
p("操作：将「识别模式」切换为「多模型（可多选）」，在「选择模型（2–5 个）」中勾选模型，点击「开始识别」。")
pic(SHOT / "crop" / "S12_multi_select.png", 6.2)
fig_caption("图6-8  多模型选择（示例：B42 + Perch-MLP）")
fig_note("多选下拉框可勾选 2–5 个模型，已选模型以标签形式显示。普通用户的比较结果不写入数据库；"
         "管理员发起的比较会保存。")
pic(SHOT / "crop" / "S13_multi_result.png", 6.2)
fig_caption("图6-9  多模型对比结果（五模型：B42、A42、M0、Perch-MLP、Fusion）")
fig_note("对比表列出五个模型的 Top-1、置信度、系列、参数量、设备与耗时；同一段普通翠鸟音频，"
         "五个模型均给出正确鸟种，置信度在 94%–99% 之间。下方单选按钮可切换查看某个模型的详细结果。")
p("说明：图6-9 为五个模型同时比较的结果（B42、A42、M0、Perch-MLP、Fusion）。实际使用时可按需勾选 2–5 个模型，"
  "重新运行即可得到不同组合的对比结果。")

h2("6.9 连续音频与滑窗分段（长音频）")
p("操作：上传 46 秒长音频（家麻雀），运行 B42 识别，查看分段结果。")
pic(SHOT / "crop" / "S14_long_result.png", 6.2)
fig_caption("图6-10  长音频识别结果（46.4 秒，17 个窗口）")
fig_note("长音频按 5 秒窗、2.5 秒步长切分为 17 个窗口，结果卡片显示滑窗数；下方分段表列出每个时间段的结果。")
pic(SHOT / "crop" / "S14b_long_segments.png", 6.2)
fig_caption("图6-11  长音频的分段识别结果")
fig_note("分段结果中每一行对应一个时间窗口（起止时间、Top-1、置信度）；点击行可展开 Top-5，"
         "也可在音频特征页查看窗口划分。")

h2("6.10 音频特征分析")
p("操作：识别完成后切换到「音频特征」页签，查看波形、频谱与声学指标。")
pic(SHOT / "crop" / "S08_waveform.png", 6.2)
fig_caption("图6-12  音频波形")
fig_note("波形上方标注窗口划分，点击段号可定位；波形仅用于观察音频结构，不作为模型输入。")
pic(SHOT / "crop" / "S09_stft.png", 6.2)
fig_caption("图6-13  STFT 频谱")
fig_note("STFT 频谱展示时间 × 频率的能量分布，颜色越亮表示该频率在该时刻越强；可切换显示频段。")
pic(SHOT / "crop" / "S10_logmel.png", 6.2)
fig_caption("图6-14  Log-Mel 频谱")
fig_note("Log-Mel 频谱是 Mel 频带上的对数能量，用于观察鸣声结构。对 Perch-MLP，该图只是可视化特征，"
         "模型实际输入是原始波形。")
pic(SHOT / "crop" / "S11_acoustics.png", 6.2)
fig_caption("图6-15  声学指标")
fig_note("声学指标面板展示时长、采样率、RMS 能量、峰值等描述性统计，用于判断录音质量，不代表识别依据。")

h2("6.11 历史记录与详情")
p("操作：点击左侧「识别记录」，使用关键词、鸟种、模型、复核状态与日期筛选；点击记录查看详情。")
pic(SHOT / "crop" / "S15_history.png", 6.2)
fig_caption("图6-16  识别记录列表")
fig_note("列表显示文件名、Top-1 鸟种、置信度、模型、推理耗时、时间与复核状态；普通用户仅看到自己的记录。")
pic(SHOT / "crop" / "S16_detail.png", 6.2)
fig_caption("图6-17  识别记录详情")
fig_note("详情包含音频播放、识别结果、Top-5、分窗结果、声学分析与复核状态。管理员可在此调整复核状态。")

h2("6.12 管理员功能")
p("评估结论：建议保留管理员功能。原因：（1）识别记录需要复核状态与备注，普通用户不应自行确认；"
  "（2）设备管理用于区分录音来源，属于部署配置；（3）管理员可查看全部记录，便于集中管理与演示。"
  "但管理员功能应保持“少而清晰”，当前仅保留复核、用户列表、设备管理三项，不增加额外复杂配置。")
pic(SHOT / "crop" / "S17_users.png", 6.2)
fig_caption("图6-18  用户管理")
fig_note("展示用户名、角色、状态、创建时间与最近登录时间；当前版本不提供在线角色修改，角色由初始化/数据库维护。")
pic(SHOT / "crop" / "S18_devices.png", 6.2)
fig_caption("图6-19  设备管理")
fig_note("管理员可新增、编辑、停用设备；设备用于标识录音来源，普通用户上传时默认归属 USER-UPLOAD。")

h2("6.13 异常提示")
p("操作：上传一个非音频文件（如 .txt）并点击识别，观察提示。")
pic(SHOT / "crop" / "S19_error.png", 6.2)
fig_caption("图6-20  异常提示")
fig_note("系统在格式校验阶段即返回「不支持的音频格式」提示，不会进入识别与入库流程；错误信息明确说明支持的格式。")

# ---------------- 7 功能详解 ----------------
h1("第七章 功能详解")
h2("7.1 登录与注册")
p("登录页提供「登录 / 注册」切换。注册需输入用户名与密码（至少 6 位），注册后角色固定为普通用户。"
  "登录成功后令牌保存在浏览器本地，后续请求自动携带；令牌过期需重新登录。")
h2("7.2 数据概览")
p("展示识别总数、鸟种数、待复核数、平均置信度等统计卡片，以及近 7 日识别趋势、复核状态分布、"
  "常见鸟种 Top 10 等图表。普通用户统计范围仅本人数据，管理员为全部数据。")
h2("7.3 声音识别")
p("识别页分为「音频文件」与「识别设置」两部分。识别设置包含识别模式（单模型 / 多模型）、模型选择、"
  "管理员可见的归属设备。识别完成后结果区出现「识别结果」与「音频特征」两个页签。")
h3("7.3.1 单模型模式")
p("选择一个模型后点击「开始识别」，输出整段 Top-5 与逐窗结果。结果自动保存到历史记录，并标记为待复核。")
h3("7.3.2 多模型模式")
p("勾选 2–5 个模型后运行，结果区顶部出现多模型对比表，可切换查看每个模型的详细结果。"
  "普通用户比较结果不保存；管理员比较可保存。单个模型失败时该行显示错误，不影响其他模型。")
h2("7.4 音频特征")
p("包含识别时间轴（波形 + 分段表 + 单段 Top-5）、频谱（STFT / Log-Mel 可切换）、声学指标（时长、RMS、峰值）。"
  "特征分析用于辅助理解音频，不改变识别结果。")
h2("7.5 识别记录")
p("支持按关键词、鸟种、模型、设备、复核状态、日期范围筛选，分页浏览。详情页可试听、查看分窗与声学分析；"
  "记录所有者或管理员可删除记录；管理员可调整复核状态并填写备注。")
h2("7.6 鸟类科普")
p("按目、科分类浏览 182 个鸟种，支持搜索；详情页展示形态、习性、保护等级等信息，"
  "并可从识别结果直接跳转。")
h2("7.7 系统管理")
p("管理员可查看用户列表、管理设备、查看模型运行状态与系统信息。模型配置通过 model_config.py 静态维护，"
  "修改后需重启后端，界面不提供在线修改权重或结构的入口。")

# ---------------- 8 常见问题 ----------------
h1("第八章 常见问题与错误提示")
h2("8.1 音频与上传")
table(["现象", "原因", "处理"],
      [["提示「不支持的音频格式」", "扩展名不在 wav/mp3/flac/ogg 内", "转换为支持格式后重试"],
       ["提示「上传文件为空」", "文件为 0 字节或读取失败", "检查文件完整性"],
       ["上传成功但无法播放", "浏览器不支持该编码", "不影响识别，可继续"],
       ["长音频识别较慢", "窗口多、模型在 CPU 上运行", "等待完成或使用 GPU 部署"]],
      widths=[4.6, 5.0, 5.4])
h2("8.2 模型与识别")
table(["现象", "原因", "处理"],
      [["「开始识别」按钮不可点击", "未上传文件；多模型模式下少于 2 个模型", "上传音频并至少选两个模型"],
       ["提示「模型未加载」", "权重缺失或加载失败", "检查权重路径与后端日志"],
       ["Perch/Fusion 首次识别较慢", "懒加载需初始化 ONNX Session", "首次等待数秒，之后复用"],
       ["置信度偏低", "音频质量差或鸟种不在 182 类中", "更换清晰音频，结合人工判断"],
       ["多个模型结论不同", "模型训练数据与能力不同", "作为参考，查看分窗与频谱"]],
      widths=[4.6, 5.0, 5.4])
h2("8.3 页面与服务")
table(["现象", "原因", "处理"],
      [["登录后跳回登录页", "令牌过期或后端不可达", "重新登录；检查后端与 CORS"],
       ["页面空白/样式错乱", "前端静态资源未正确部署", "重新构建并刷新缓存"],
       ["浏览器报跨域错误", "CORS_ORIGINS 未包含前端地址", "在后端环境变量中加入并重启"],
       ["启动报数据库连接失败", "DATABASE_URL 错误或数据库未启动", "检查连接串与 PostgreSQL"]],
      widths=[4.6, 5.0, 5.4])
h2("8.4 错误信息说明")
table(["提示信息", "含义", "处理"],
      [["不支持的音频格式: .txt", "扩展名不在允许列表", "更换格式"],
       ["未知模型: xxx", "模型标识不存在", "使用界面列出的模型"],
       ["模型未加载: xxx", "模型加载失败", "检查权重与日志"],
       ["所有模型推理失败", "全部模型异常", "查看后端日志逐模型排查"],
       ["记录不存在或无权限", "记录 ID 错误或不属于当前用户", "确认记录归属"]],
      widths=[5.0, 5.4, 4.6])

# ---------------- 9 注意事项 ----------------
h1("第九章 使用注意事项")
h2("9.1 音频质量")
for t in ["使用无明显背景噪声、目标鸟鸣清晰的录音；",
          "采样率过低会损失高频信息；建议 16 kHz 以上；",
          "单声道/立体声均可，系统自动合并为单声道；",
          "单次上传建议不超过 1 分钟；长音频会增加处理时间；",
          "避免削波与长时间静音。"]:
    bullet(t)
h2("9.2 识别结果解释")
for t in ["置信度是 182 类 softmax 分数，用于相对比较，未经概率校准，不是“存在概率”；",
          "分窗结果受 5 秒窗口长度限制，不能视为精确的鸟鸣事件起止时间；",
          "模型对训练分布外的物种、地区、设备可能表现下降；",
          "重要结论应结合专家复核、地理与季节信息综合判断；",
          "不要将识别结果直接用于执法或保护决策等高风险场景。"]:
    bullet(t)
h2("9.3 数据与合规")
for t in ["仅上传拥有合法使用权限的音频；",
          "不得上传涉及他人隐私或未经授权的录音；",
          "遵守当地关于野生动物录音与数据共享的法律法规；",
          "合理使用系统，不进行高频请求或干扰服务的行为。"]:
    bullet(t)

# ---------------- 附录 A ----------------
h1("附录 A  图件与截图清单")
p("本手册共使用 5 张设计图与 20 张界面截图。全部截图来自 V1.0 最终构建（Chrome，1440×1000 视口）。")
table(["图号", "内容", "文件", "状态"],
      [["图3-1", "系统总体架构", "figures/fig1_architecture.png", "已生成"],
       ["图3-2", "系统功能模块", "figures/fig2_modules.png", "已生成"],
       ["图3-3", "系统业务流程", "figures/fig3_business_flow.png", "已生成"],
       ["图3-4", "音频识别处理流程", "figures/fig4_audio_pipeline.png", "已生成"],
       ["图3-5", "五模型结构示意", "figures/fig5_models.png", "已生成"],
       ["图6-1", "登录页", "screenshots/S01_login.png", "已有"],
       ["图6-2", "数据概览", "screenshots/S02_dashboard.png", "已有"],
       ["图6-3", "上传音频", "screenshots/S04_upload.png", "已有"],
       ["图6-4", "单模型 B42 结果", "screenshots/S05_single_b42.png", "已有"],
       ["图6-5", "Top-5 与分段", "screenshots/S06_single_segments.png", "已有"],
       ["图6-6", "单模型 Perch 结果", "screenshots/S07_single_perch.png", "已有"],
       ["图6-7", "单模型 A42 结果", "screenshots/S07b_single_a42.png", "已有"],
       ["图6-8", "多模型选择", "screenshots/S12_multi_select.png", "已有（2 模型）"],
       ["图6-9", "多模型对比", "screenshots/S13_multi_result.png", "已有（5 模型）"],
       ["图6-10", "长音频结果", "screenshots/S14_long_result.png", "已有"],
       ["图6-11", "长音频分段", "screenshots/S14b_long_segments.png", "已有"],
       ["图6-12", "波形", "screenshots/S08_waveform.png", "已有"],
       ["图6-13", "STFT 频谱", "screenshots/S09_stft.png", "已有"],
       ["图6-14", "Log-Mel 频谱", "screenshots/S10_logmel.png", "已有"],
       ["图6-15", "声学指标", "screenshots/S11_acoustics.png", "已有"],
       ["图6-16", "历史记录", "screenshots/S15_history.png", "已有"],
       ["图6-17", "记录详情", "screenshots/S16_detail.png", "已有"],
       ["图6-18", "用户管理", "screenshots/S17_users.png", "已有"],
       ["图6-19", "设备管理", "screenshots/S18_devices.png", "已有"],
       ["图6-20", "异常提示", "screenshots/S19_error.png", "已有"]],
      widths=[1.8, 5.4, 7.0, 2.6], fs=9)
p("图6-9 已包含五模型同屏对比。如需补充其他组合（例如仅 A42 + B42，或加入 Fusion），"
  "按 6.8 节步骤勾选后重新运行并截图即可，截图文件仍放在 screenshots/ 目录。")

# ---------------- 附录 B ----------------
h1("附录 B  术语表（速查）")
table(["缩写/术语", "全称或含义"],
      [["M0", "基础 AudioMamba 模型（SpecAug 训练）"],
       ["A42", "FA2-HeadCrop，固定头部裁剪 + LNRF"],
       ["B42", "FA2-RandomCrop，随机时间裁剪 + LNRF（默认）"],
       ["LNRF", "局部非线性频率残差"],
       ["Perch", "Google Perch 2.0 鸟类声学预训练模型"],
       ["Fusion", "Mamba + Perch 门控融合模型"],
       ["ONNX", "开放神经网络交换格式"],
       ["Top-5", "最高分的 5 个候选鸟种"],
       ["滑窗", "固定长度与步长切分长音频"],
       ["JWT", "基于令牌的登录鉴权"]],
      widths=[4.0, 11.0])

doc.save(OUT)
print("saved", OUT, f"{OUT.stat().st_size/1024:.0f} KB")
print("paragraphs:", len(doc.paragraphs), "| tables:", len(doc.tables), "| images:", len(doc.inline_shapes))
