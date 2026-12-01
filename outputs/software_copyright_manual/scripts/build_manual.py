# -*- coding: utf-8 -*-
"""生成《MambaBird鸟类声音识别系统用户操作手册》DOCX。"""
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from PIL import Image

BASE = Path(r"D:\Projects\MambaBird\outputs\software_copyright_manual")
SHOTS = BASE / "screenshots"
OUT = BASE / "MambaBird鸟类声音识别系统用户操作手册.docx"

SOFTWARE = "MambaBird鸟类声音识别系统"
VERSION = "V1.0"
DATE_CN = "二〇二六年十一月二十四日"
DARK = RGBColor(0x1F, 0x3A, 0x2E)
GRAY = RGBColor(0x66, 0x66, 0x66)


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #
def set_cn_font(run, name="宋体", size=12, bold=False, color=None):
    run.font.name = name
    run.font.size = Pt(size)
    run.font.bold = bold
    if color is not None:
        run.font.color.rgb = color
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)


def add_field(paragraph, instr: str, placeholder: str = ""):
    run = paragraph.add_run()
    f1 = OxmlElement("w:fldChar"); f1.set(qn("w:fldCharType"), "begin")
    it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = instr
    f2 = OxmlElement("w:fldChar"); f2.set(qn("w:fldCharType"), "separate")
    t = OxmlElement("w:t"); t.text = placeholder
    f3 = OxmlElement("w:fldChar"); f3.set(qn("w:fldCharType"), "end")
    for e in (f1, it, f2, t, f3):
        run._r.append(e)
    return run


def shade(cell, hex_color: str):
    tcPr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear")
    sh.set(qn("w:color"), "auto")
    sh.set(qn("w:fill"), hex_color)
    tcPr.append(sh)


def set_col_widths(table, widths_cm):
    for row in table.rows:
        for i, w in enumerate(widths_cm):
            if i < len(row.cells):
                row.cells[i].width = Cm(w)


class Manual:
    def __init__(self):
        self.doc = Document()
        self._setup_page()
        self._setup_styles()
        self._setup_header_footer()
        self.fig_no = 0
        self.chapter = 0

    # ---------------- 页面与样式 ----------------
    def _setup_page(self):
        s = self.doc.sections[0]
        s.page_width = Cm(21.0)
        s.page_height = Cm(29.7)
        s.top_margin = Cm(2.54)
        s.bottom_margin = Cm(2.54)
        s.left_margin = Cm(3.0)
        s.right_margin = Cm(2.5)

    def _setup_styles(self):
        st = self.doc.styles
        normal = st["Normal"]
        normal.font.name = "宋体"
        normal.font.size = Pt(12)
        normal._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
        pf = normal.paragraph_format
        pf.line_spacing = 1.5
        pf.space_before = Pt(0)
        pf.space_after = Pt(6)
        pf.first_line_indent = Cm(0.74)

        for name, size, before, after in (("Heading 1", 18, 18, 12),
                                          ("Heading 2", 15, 14, 8),
                                          ("Heading 3", 13, 10, 6)):
            h = st[name]
            h.font.name = "黑体"
            h.font.size = Pt(size)
            h.font.bold = True
            h.font.color.rgb = DARK
            h._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
            h.paragraph_format.space_before = Pt(before)
            h.paragraph_format.space_after = Pt(after)
            h.paragraph_format.first_line_indent = Cm(0)
            h.paragraph_format.keep_with_next = True

    def _setup_header_footer(self):
        s = self.doc.sections[0]
        hp = s.header.paragraphs[0]
        hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        r = hp.add_run(f"{SOFTWARE}    版本 {VERSION}")
        set_cn_font(r, "宋体", 9, color=GRAY)
        # 页眉分隔线
        pPr = hp._p.get_or_add_pPr()
        borders = OxmlElement("w:pBdr")
        bottom = OxmlElement("w:bottom")
        bottom.set(qn("w:val"), "single"); bottom.set(qn("w:sz"), "6")
        bottom.set(qn("w:space"), "1"); bottom.set(qn("w:color"), "999999")
        borders.append(bottom); pPr.append(borders)

        fp = s.footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r1 = fp.add_run("第 "); set_cn_font(r1, "宋体", 9, color=GRAY)
        add_field(fp, "PAGE", "1")
        r2 = fp.add_run(" 页"); set_cn_font(r2, "宋体", 9, color=GRAY)

    # ---------------- 内容块 ----------------
    def h1(self, text):
        self.chapter += 1
        self.doc.add_heading(text, level=1)

    def h2(self, text):
        self.doc.add_heading(text, level=2)

    def h3(self, text):
        self.doc.add_heading(text, level=3)

    def p(self, text, indent=True, bold=False, size=12, align=None):
        par = self.doc.add_paragraph()
        if not indent:
            par.paragraph_format.first_line_indent = Cm(0)
        if align is not None:
            par.alignment = align
        r = par.add_run(text)
        set_cn_font(r, "宋体", size, bold=bold)
        return par

    def bullet(self, text, level=0):
        par = self.doc.add_paragraph(style="List Bullet" if level == 0 else "List Bullet 2")
        par.paragraph_format.first_line_indent = Cm(0)
        par.paragraph_format.line_spacing = 1.5
        r = par.add_run(text)
        set_cn_font(r, "宋体", 12)

    def steps(self, items):
        for i, t in enumerate(items, 1):
            par = self.doc.add_paragraph()
            par.paragraph_format.first_line_indent = Cm(0)
            par.paragraph_format.left_indent = Cm(0.74)
            par.paragraph_format.line_spacing = 1.5
            r = par.add_run(f"（{i}）{t}")
            set_cn_font(r, "宋体", 12)

    def note(self, text):
        par = self.doc.add_paragraph()
        par.paragraph_format.first_line_indent = Cm(0)
        par.paragraph_format.left_indent = Cm(0.5)
        par.paragraph_format.space_before = Pt(4)
        par.paragraph_format.space_after = Pt(8)
        r = par.add_run(text)
        set_cn_font(r, "楷体", 10.5, color=GRAY)

    def table(self, headers, rows, widths=None, font=10.5):
        t = self.doc.add_table(rows=1, cols=len(headers))
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        hdr = t.rows[0].cells
        for i, h in enumerate(headers):
            hdr[i].text = ""
            par = hdr[i].paragraphs[0]
            par.alignment = WD_ALIGN_PARAGRAPH.CENTER
            par.paragraph_format.first_line_indent = Cm(0)
            r = par.add_run(h)
            set_cn_font(r, "黑体", font, bold=True)
            shade(hdr[i], "E8F1EC")
        for row in rows:
            cells = t.add_row().cells
            for i, v in enumerate(row):
                cells[i].text = ""
                par = cells[i].paragraphs[0]
                par.paragraph_format.first_line_indent = Cm(0)
                par.paragraph_format.line_spacing = 1.2
                r = par.add_run(str(v))
                set_cn_font(r, "宋体", font)
        if widths:
            set_col_widths(t, widths)
        self.doc.add_paragraph().paragraph_format.space_after = Pt(2)
        return t

    def figure(self, filename, caption, max_w=14.6, max_h=19.0):
        path = SHOTS / filename
        if not path.is_file():
            self.note(f"（截图缺失：{filename}）")
            return
        with Image.open(path) as im:
            w, h = im.size
        width_cm = max_w
        height_cm = width_cm * h / w
        if height_cm > max_h:
            height_cm = max_h
            width_cm = height_cm * w / h
        par = self.doc.add_paragraph()
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        par.paragraph_format.first_line_indent = Cm(0)
        par.paragraph_format.space_before = Pt(6)
        par.paragraph_format.space_after = Pt(2)
        par.add_run().add_picture(str(path), width=Cm(width_cm))
        cap = self.doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.paragraph_format.first_line_indent = Cm(0)
        cap.paragraph_format.space_after = Pt(10)
        r = cap.add_run(caption)
        set_cn_font(r, "宋体", 9, color=GRAY)

    def page_break(self):
        self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


# --------------------------------------------------------------------------- #
# 封面与目录
# --------------------------------------------------------------------------- #
def build_cover(m: Manual):
    for _ in range(4):
        m.doc.add_paragraph()
    p = m.doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    r = p.add_run(SOFTWARE)
    set_cn_font(r, "黑体", 30, bold=True, color=DARK)

    p = m.doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(6)
    r = p.add_run("用户操作手册")
    set_cn_font(r, "黑体", 24, bold=True, color=DARK)

    for _ in range(3):
        m.doc.add_paragraph()

    for label, value in (("软件名称", SOFTWARE), ("软件版本", VERSION),
                         ("文档名称", "用户操作手册"),
                         ("著作权人", "【待确认】"),
                         ("编制日期", DATE_CN)):
        p = m.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.space_after = Pt(8)
        r1 = p.add_run(f"{label}：")
        set_cn_font(r1, "宋体", 14, bold=True)
        r2 = p.add_run(value)
        set_cn_font(r2, "宋体", 14)

    m.page_break()


def build_toc(m: Manual):
    p = m.doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_after = Pt(14)
    r = p.add_run("目  录")
    set_cn_font(r, "黑体", 18, bold=True, color=DARK)

    par = m.doc.add_paragraph()
    par.paragraph_format.first_line_indent = Cm(0)
    add_field(par, r'TOC \o "1-3" \h \z \u',
              "（在 Word 中按 Ctrl+A 后 F9，或右键“更新域”生成目录）")
    m.page_break()


# --------------------------------------------------------------------------- #
# 正文
# --------------------------------------------------------------------------- #
def build_ch1(m: Manual):
    m.h1("第一章  软件概述")

    m.h2("1.1  软件用途")
    m.p("本手册适用于 MambaBird鸟类声音识别系统 V1.0，介绍该软件的实际功能与操作方法。")
    m.p("MambaBird鸟类声音识别系统是一款面向鸟类声学监测场景的桌面级 Web 应用软件。"
        "用户通过浏览器上传一段鸟类鸣声录音，软件即可自动识别录音中出现的鸟种，"
        "给出候选鸟种及其预测置信度，并提供音频波形、频谱与声学指标等辅助分析视图，"
        "以及历史识别记录的管理与复核功能。")

    m.h2("1.2  面向用户")
    m.p("本软件主要面向以下用户：")
    m.bullet("鸟类监测与生态调查人员：对野外录音进行快速鸟种初筛；")
    m.bullet("鸟类观察爱好者：对录制的鸟鸣片段进行辅助识别；")
    m.bullet("教学与科研人员：用于鸟类声学数据的整理、复核与演示；")
    m.bullet("系统管理员：负责设备、用户与识别记录的管理。")

    m.h2("1.3  主要解决的问题")
    m.p("人工辨听鸟鸣依赖经验、效率低且难以批量处理。本软件将鸟鸣识别过程工具化："
        "上传录音即可获得候选鸟种与置信度，长录音自动按固定时长滑窗分段逐段识别，"
        "并可同时运行多个识别模型进行结果对照，便于使用者判断识别结果的可靠性。")

    m.h2("1.4  主要功能")
    m.table(
        ["序号", "功能模块", "功能说明", "对应章节"],
        [
            ["1", "用户登录", "账号密码登录，按角色区分普通用户与管理员", "第三章"],
            ["2", "数据概览", "统计识别记录数、今日识别数、已识别鸟种、平均置信度、待复核数，并展示趋势与排行", "第三章"],
            ["3", "声音识别", "上传音频、选择模型、执行识别，查看 Top-5 候选鸟种与置信度", "第四章"],
            ["4", "滑窗分段", "长音频按 5 秒窗口、2.5 秒步长分段，逐段给出识别结果", "第四章"],
            ["5", "多模型对比", "同时运行全部已加载模型，并排比较识别结果", "第五章"],
            ["6", "音频分析", "波形与识别时间轴、STFT/Log-Mel 频谱、声学指标", "第六章"],
            ["7", "识别记录", "历史记录查询、详情查看、复核状态流转", "第七章"],
            ["8", "模型信息", "展示可用模型、类别数与运行设备", "第八章"],
            ["9", "后台管理", "设备管理、用户管理（仅管理员）", "第八章"],
        ],
        widths=[1.6, 3.2, 8.4, 2.6],
    )

    m.h2("1.5  基本使用流程")
    m.p("软件的基本使用流程如下：")
    m.steps([
        "打开浏览器，访问系统地址，使用账号密码登录；",
        "进入左侧导航“声音识别”页面；",
        "上传待识别的鸟鸣音频文件；",
        "在“识别设置”中选择识别模型（可选开启“多模型对比”）；",
        "点击“开始识别”或“开始对比识别”；",
        "查看识别结果、Top-5 候选鸟种与置信度；",
        "如需进一步观察，可点击“特征分析”查看波形、频谱与声学指标；",
        "识别记录自动保存，可在“识别记录”页面查询历史结果。",
    ])


def build_ch2(m: Manual):
    m.h1("第二章  软件运行环境与启动")
    m.note("说明：本章面向软件部署与维护人员。普通使用者无需执行本章操作，"
           "只需使用浏览器访问系统地址并登录即可（见第三章）。")

    m.h2("2.1  操作系统与硬件要求")
    m.table(
        ["项目", "要求", "本次实测环境"],
        [
            ["操作系统", "Windows 10 及以上（64 位）", "Windows 10"],
            ["内存", "建议 8 GB 及以上", "16 GB"],
            ["显卡", "建议具备 CUDA 能力的 NVIDIA 显卡（未配置时模型无法加载）", "NVIDIA GeForce RTX 4060 Laptop GPU"],
            ["磁盘", "预留 2 GB 以上空间用于程序、模型权重与上传音频", "满足"],
        ],
        widths=[3.0, 7.0, 5.8],
    )

    m.h2("2.2  软件运行环境")
    m.table(
        ["组件", "版本/说明"],
        [
            ["Python", "3.10（conda 环境 mamba）"],
            ["PyTorch", "2.1.1 + CUDA 11.8"],
            ["mamba_ssm", "1.1.3（模型依赖，需 CUDA）"],
            ["Web 后端", "FastAPI + Uvicorn"],
            ["数据库", "PostgreSQL（库名 mambabird）"],
            ["Web 前端", "Vue 3 + Vite + Element Plus + ECharts"],
            ["音频处理", "torchaudio、librosa、soundfile"],
        ],
        widths=[3.6, 11.4],
    )

    m.h2("2.3  后端服务启动")
    m.p("后端服务负责模型推理、音频分析与数据存储，启动步骤如下：")
    m.steps([
        "打开 PowerShell 终端，进入后端目录：cd D:\\Projects\\MambaBird\\web_app；",
        "激活 Python 环境：conda activate mamba；",
        "设置数据库连接串环境变量 DATABASE_URL（格式为 postgresql+asyncpg://用户名:密码@主机:端口/库名）；",
        "设置 JWT 密钥环境变量 JWT_SECRET_KEY（用于登录令牌签名）；",
        "执行启动命令：uvicorn backend.main:app --host 0.0.0.0 --port 8000。",
    ])
    m.note("提示：启动日志中出现“连接数据库并建表”与各模型“loaded=true”，表示服务与模型均已就绪。"
           "环境变量的具体取值由部署人员保管，不应写入交付文档或截图。")

    m.h2("2.4  前端页面启动")
    m.p("前端为浏览器访问的页面，开发/部署环境下启动方式为：")
    m.steps([
        "打开 PowerShell 终端，进入前端目录：cd D:\\Projects\\MambaBird\\web_app\\frontend；",
        "执行命令：npm run dev；",
        "终端显示本地访问地址（默认为 http://localhost:5173）。",
    ])

    m.h2("2.5  系统访问方式")
    m.p("在浏览器地址栏输入前端地址（例如 http://localhost:5173），回车后进入登录页面。"
        "系统默认提供管理员账号用于首次登录，登录后可在“后台管理—用户管理”中维护其他账号。")

    m.h2("2.6  正常启动后的界面")
    m.p("后端与前端均启动成功后，浏览器打开系统地址即可看到登录页面（见图 3-1）。"
        "若页面提示无法连接后端服务，说明后端服务未启动或端口不一致，请参照第九章处理。")


def build_ch3(m: Manual):
    m.h1("第三章  用户登录与系统首页")

    m.h2("3.1  登录页面")
    m.p("在浏览器中访问系统地址后，首先显示登录页面。页面包含用户名输入框、密码输入框与“登录”按钮，"
        "下方为系统名称与版本标识。")
    m.figure("01_login.png", "图 3-1  登录页面")

    m.h2("3.2  用户登录操作")
    m.steps([
        "在“用户名”输入框中输入账号；",
        "在“密码”输入框中输入密码；",
        "点击“登录”按钮；",
        "登录成功后自动进入系统首页（数据概览）；若账号或密码错误，页面会给出提示，请重新输入。",
    ])
    m.note("安全提示：请勿将账号密码告知他人；管理员首次登录后应及时修改初始密码。")

    m.h2("3.3  首页主要区域")
    m.p("登录成功后进入“数据概览”页面，该页面用于展示系统整体的识别情况，主要包括以下区域：")
    m.bullet("统计卡片区：总识别记录、今日识别、已识别鸟种（共 182 种）、平均置信度、待复核数量；")
    m.bullet("近 7 日识别趋势：以折线图展示最近 7 天的识别次数变化；")
    m.bullet("复核状态分布：以环形图展示“待复核 / 可信 / 已确认”三种状态的比例；")
    m.bullet("鸟种识别排行 Top 10：以条形图展示被识别次数最多的鸟种。")
    m.p("页面右上角提供“刷新”按钮用于重新统计，并提供“开始识别”快捷入口。")
    m.figure("02_home.png", "图 3-2  系统首页（数据概览）")

    m.h2("3.4  导航菜单与功能入口")
    m.p("系统左侧为常驻导航菜单，包含以下入口：")
    m.table(
        ["菜单名称", "对应功能", "说明"],
        [
            ["数据概览", "首页统计", "登录后默认页面"],
            ["声音识别", "音频上传与识别", "核心功能页面"],
            ["识别记录", "历史记录查询", "查看、复核、删除历史记录"],
            ["鸟类科普", "鸟种资料", "鸟种形态与分布等科普信息"],
            ["后台管理", "设备管理 / 用户管理", "仅管理员账号可见"],
        ],
        widths=[3.2, 4.6, 8.0],
    )
    m.p("点击任一菜单项即可切换到对应页面，当前页面所属菜单会高亮显示。")
    m.figure("03_navigation.png", "图 3-3  左侧导航菜单与鸟类科普页面")


def build_ch4(m: Manual):
    m.h1("第四章  鸟类声音识别")
    m.p("本章介绍使用系统识别鸟鸣音频的完整操作过程，包括上传音频、选择模型、执行识别与查看结果。")

    m.h2("4.1  进入识别功能")
    m.p("点击左侧导航“声音识别”，进入识别页面。页面左侧为“音频文件”与“识别设置”两个区域，"
        "右侧为识别结果展示区域。")
    m.figure("04_audio_upload.png", "图 4-1  声音识别页面（上传前）")

    m.h2("4.2  上传音频文件")
    m.steps([
        "在“音频文件”区域点击虚线框，或将音频文件直接拖拽到虚线框内；",
        "在弹出的文件选择窗口中选择待识别的音频文件并确认；",
        "上传成功后，虚线框下方显示文件名、文件大小，并出现音频播放条与“移除”按钮（见图 4-2）。",
    ])
    m.figure("04b_file_selected.png", "图 4-2  选择音频文件后的界面")

    m.h3("4.2.1  音频格式与大小限制")
    m.table(
        ["限制项", "说明"],
        [
            ["支持格式", "wav、mp3、flac、ogg、oga"],
            ["单文件大小", "不超过 20 MB"],
            ["声道", "单声道或多声道均可（系统自动转为单声道处理）"],
            ["时长", "无硬性限制；超过 5 秒的音频自动按窗口分段识别"],
        ],
        widths=[3.2, 11.8],
    )
    m.note("如需移除已选文件，点击文件名右侧的“移除”按钮即可清空当前选择。")

    m.h2("4.3  选择识别模型")
    m.p("在“识别设置”区域的“识别模型”下拉框中选择用于识别的模型。下拉项会显示模型名称、"
        "类别数量（182 类）与运行设备（cuda），当前可选模型见表 4-2。")
    m.table(
        ["模型名称（界面显示）", "说明"],
        [
            ["V5-FA2-LNRF（局部非线性频率残差）", "系统默认选中的识别模型"],
            ["V5-M0-SpecAug（AudioMamba 基础对照）", "基础对照模型，可用于结果比对"],
        ],
        widths=[7.6, 7.4],
    )
    m.p("“多模型对比”开关用于切换识别模式：关闭时仅运行所选模型（按钮显示“开始识别”）；"
        "开启时同时运行全部已加载模型（按钮显示“开始对比识别”），详见第五章。")
    m.figure("06_model_selection.png", "图 4-3  识别模型选择与多模型对比开关")

    m.h2("4.4  执行识别并查看结果")
    m.steps([
        "确认已选择音频文件与识别模型；",
        "点击“开始识别”按钮；",
        "识别过程中按钮显示“识别中…”，右侧区域提示“模型推理中”，请耐心等待；",
        "识别完成后，右侧显示识别结果卡片。",
    ])
    m.p("结果区域自上而下依次为：")
    m.bullet("主结果卡片：显示置信度最高的鸟种中文名、学名、英文名与置信度百分比；")
    m.bullet("音频与推理信息：时长、采样率、声道、格式、推理耗时、滑窗数、硬件、归属设备与复核状态；")
    m.bullet("Top-5 候选鸟种：按置信度排序的前 5 个候选类别；")
    m.bullet("滑窗分段结果：每个识别窗口的时间段、识别结果与置信度；")
    m.bullet("音频特征分析：点击“特征分析”按钮后展开（见第六章）。")
    m.figure("05_recognition.png", "图 4-4  单模型识别结果")

    m.h2("4.5  查看 Top-K 候选类别与置信度")
    m.p("“Top-5 候选鸟种”区域以列表形式展示置信度最高的 5 个鸟种，每项包含排名、中文名与学名、"
        "置信度百分比及对应长度条。置信度数值由模型输出直接换算，可用于比较各候选类别的相对可能性。")
    m.figure("08_topk_result.png", "图 4-5  Top-5 候选鸟种与置信度")

    m.h2("4.6  查看滑窗分段结果")
    m.p("对于时长超过 5 秒的音频，系统按 5 秒窗口、2.5 秒步长进行分段识别，"
        "“滑窗分段结果”表格逐段列出序号、时间段、识别结果与置信度。"
        "点击每行左侧的展开箭头可查看该段更详细的信息。")
    m.note("说明：整段音频的最终结果由各窗口的预测概率综合得到，因此可能与个别窗口的结果不同。")

    m.h2("4.7  异常情况处理")
    m.table(
        ["现象", "可能原因", "处理方法"],
        [
            ["点击“开始识别”无反应", "未选择音频文件", "先上传音频文件，再点击识别"],
            ["提示“不支持的音频格式”", "文件扩展名不在支持列表中", "转换为 wav / mp3 / flac / ogg 后重新上传"],
            ["提示“文件超过 20MB 限制”", "文件过大", "裁剪音频或压缩码率后重新上传"],
            ["提示“音频无有效采样点”或读取失败", "文件损坏或为空", "更换音频文件"],
            ["提示“所有模型推理失败”或“模型未加载”", "模型文件缺失或显卡环境异常", "联系管理员检查模型加载状态"],
            ["识别时间较长", "音频较长或开启了多模型对比", "等待完成，或改用单模型识别"],
        ],
        widths=[4.6, 4.4, 6.0],
    )


def build_ch5(m: Manual):
    m.h1("第五章  多模型对比识别")
    m.p("系统支持同时使用多个模型对同一段音频进行识别，便于对照不同模型的识别结果。")

    m.h2("5.1  功能说明与前提")
    m.p("多模型对比依赖系统中已加载的模型。当前版本可用的对比模型为 V5-FA2-LNRF 与 V5-M0-SpecAug，"
        "两者均在服务启动时加载。若某个模型未成功加载，该模型不会出现在对比结果中。")

    m.h2("5.2  操作步骤")
    m.steps([
        "在“声音识别”页面选择并上传音频文件；",
        "在“识别设置”中打开“多模型对比（同时运行全部已加载模型）”开关；",
        "此时按钮文字变为“开始对比识别”，点击该按钮；",
        "等待识别完成（多模型识别耗时约为单模型的两倍）；",
        "在右侧“多模型对比”区域查看对比结果。",
    ])

    m.h2("5.3  对比结果解读")
    m.p("“多模型对比”区域以表格形式列出每个模型的识别结果，包括：")
    m.bullet("模型：模型显示名称与类别数；")
    m.bullet("Top-1 鸟种：该模型给出的置信度最高的鸟种；")
    m.bullet("置信度：该鸟种的预测置信度；")
    m.bullet("窗口数：该模型实际处理的识别窗口数量。")
    m.p("表格下方提供结果页签，可在不同模型之间切换查看详细的 Top-5 候选鸟种与滑窗分段结果。")
    m.figure("07_multi_model_compare.png", "图 5-1  多模型对比识别结果")

    m.h2("5.4  对比结果示例")
    m.table(
        ["模型", "Top-1 鸟种", "置信度", "窗口数"],
        [
            ["V5-FA2-LNRF（局部非线性频率残差）", "机鹩 comsan", "69.9%", "7"],
            ["V5-M0-SpecAug（AudioMamba 基础对照）", "机鹩 comsan", "59.6%", "7"],
        ],
        widths=[7.2, 3.6, 2.4, 1.8],
    )
    m.note("说明：以上为本次实测截图（图 5-1）中的真实数据，仅用于示例说明界面呈现方式，"
           "不代表其他音频的识别结果。")


def build_ch6(m: Manual):
    m.h1("第六章  音频分析")
    m.p("音频分析功能用于辅助判断识别结果的合理性。在识别完成后，点击“特征分析”按钮，"
        "识别结果下方会展开“音频特征分析”区域。")

    m.h2("6.1  进入音频分析")
    m.steps([
        "完成一次识别（单模型或多模型均可）；",
        "点击识别设置区域右侧的“特征分析”按钮；",
        "等待分析完成，页面显示波形、时间轴与频谱等内容。",
    ])
    m.p("音频特征分析区域自上而下包括：音频基本信息、识别时间轴、双模型逐窗结果、频谱、声学指标与高级诊断。")
    m.figure("09_audio_analysis.png", "图 6-1  音频特征分析区域")

    m.h2("6.2  音频基本信息")
    m.p("区域顶部显示文件名、时长、采样率与声道数，用于确认当前分析的音频对象。")

    m.h2("6.3  识别时间轴")
    m.p("“识别时间轴”以波形图叠加识别窗口的方式展示模型实际处理的音频范围：")
    m.bullet("波形图：横轴为时间（秒），纵轴为振幅；")
    m.bullet("窗口分隔线：虚线标出每个识别窗口的起点；绿色高亮区域为当前选中的窗口；")
    m.bullet("窗口按钮：波形下方依次排列第 1、2、3… 个窗口，点击可切换查看；")
    m.bullet("逐窗结果表：列出每段的起止时间、两个模型的 Top-1 与置信度、以及两模型是否一致；")
    m.bullet("片段试听：选中窗口后可点击“试听本段”播放该段音频（含前后各 1 秒）。")
    m.note("提示：状态列中“低分需复核”表示两个模型的置信度均较低，仅提示需要人工确认，"
           "不代表识别结果一定错误。")

    m.h2("6.4  频谱图")
    m.p("频谱区域支持两种显示方式，通过右上角的“STFT 频谱 / Log-Mel 频谱”按钮切换：")
    m.bullet("STFT 频谱：线性频率轴，横轴时间、纵轴频率（0–16 kHz），颜色表示该频率在该时刻的强度；")
    m.bullet("Log-Mel 频谱：以模型实际使用的 Log-Mel 特征显示，纵轴为 Mel 频带对应的频率。")
    m.p("频谱区域还提供以下操作：")
    m.table(
        ["操作", "说明"],
        [
            ["视图切换", "在 STFT 与 Log-Mel 两种显示方式之间切换"],
            ["频率范围", "可选择 0–16 kHz、0–8 kHz、0–4 kHz，便于观察低频细节"],
            ["局部缩放", "鼠标滚轮在图上滚动可放大时间范围，也可拖动底部滑块"],
            ["恢复默认", "点击“恢复默认”按钮恢复完整时间范围"],
        ],
        widths=[3.2, 11.8],
    )

    m.h2("6.5  STFT 频谱与 Log-Mel 频谱的区别")
    m.table(
        ["对比项", "STFT 频谱", "Log-Mel 频谱"],
        [
            ["纵轴", "线性频率（Hz）", "Mel 频带（按人耳感知非线性划分）"],
            ["计算方式", "短时傅里叶变换的幅度谱", "在 STFT 基础上经 Mel 滤波器组加权并取对数"],
            ["用途", "观察频率随时间的连续变化", "查看模型实际输入的特征分布"],
        ],
        widths=[3.0, 6.0, 6.0],
    )

    m.h2("6.6  声学指标")
    m.p("点击“声学指标”标题可展开该区域，展示由音频信号直接计算的描述性统计：")
    m.bullet("基本信息：时长、采样率、声道数；")
    m.bullet("电平指标：峰值（dBFS）、RMS（dBFS）、静音比例；")
    m.bullet("频谱指标：过零率、频谱质心、频谱带宽、85% 滚降频率；")
    m.bullet("FFT 平均幅度谱：整段音频的平均频率分布曲线；")
    m.bullet("RMS 曲线：能量随时间的变化。")
    m.note("说明：上述指标是音频层面的客观描述，用于辅助判断录音质量，"
           "不代表模型准确率，也不构成鸟种识别依据。")

    m.h2("6.7  高级模型诊断")
    m.p("“高级模型诊断”为可选功能，默认折叠，展开后才会进行计算。该区域显示模型内部中间特征的可视化结果，"
        "主要用于排查模型行为，普通用户无需使用。")
    m.note("提示：该区域涉及模型内部特征，不属于常规识别流程；如无特殊需要，可保持折叠状态。")


def build_ch7(m: Manual):
    m.h1("第七章  识别历史记录")

    m.h2("7.1  查看历史记录列表")
    m.p("点击左侧导航“识别记录”，进入历史记录页面。页面以表格形式列出全部识别记录，"
        "每条记录包含文件名、识别时间、识别结果、置信度、使用的模型与复核状态等信息。")
    m.figure("10_history.png", "图 7-1  识别记录列表")

    m.h2("7.2  筛选与分页")
    m.p("页面顶部提供筛选条件，可按鸟种、复核状态、时间范围等条件过滤记录；"
        "列表底部分页控件用于翻页浏览。设置筛选条件后点击“查询”即可刷新列表。")

    m.h2("7.3  查看记录详情")
    m.p("点击列表中的任意一条记录，右侧弹出详情抽屉，展示该次识别的完整信息：")
    m.bullet("识别结果：Top-1 鸟种与置信度；")
    m.bullet("音频与推理信息：时长、采样率、声道、格式、推理耗时、滑窗数、硬件等；")
    m.bullet("Top-5 候选鸟种与滑窗分段结果；")
    m.bullet("音频特征分析：点击“加载特征分析”可重新计算并查看波形、频谱等内容。")

    m.h2("7.4  复核状态（管理员）")
    m.p("管理员可在记录详情中对识别结果进行复核，状态依次为“待复核 → 可信 → 已确认”，"
        "并可填写复核备注。普通用户只能查看状态，不能修改。")

    m.h2("7.5  删除记录")
    m.p("在记录详情底部点击“删除该记录”可删除当前记录及其保存的音频文件。"
        "删除操作不可恢复，请谨慎使用。")
    m.note("说明：当前版本不支持批量删除或记录导出功能。")


def build_ch8(m: Manual):
    m.h1("第八章  模型信息与后台管理")

    m.h2("8.1  可用模型信息")
    m.p("系统当前提供两个识别模型，其名称与用途在识别页面的“识别模型”下拉框中可见（见表 8-1）。"
        "下拉框中同时显示模型的类别数量（182 类）与运行设备（cuda）。")
    m.table(
        ["界面显示名称", "用途"],
        [
            ["V5-FA2-LNRF（局部非线性频率残差）", "默认识别模型"],
            ["V5-M0-SpecAug（AudioMamba 基础对照）", "对照模型，用于多模型比较"],
        ],
        widths=[7.6, 7.4],
    )
    m.note("说明：当前版本未提供独立的“系统信息”页面；模型名称、类别数与运行设备信息在上述识别页面中展示。")

    m.h2("8.2  后台管理（仅管理员）")
    m.p("管理员账号登录后，左侧导航显示“后台管理”菜单，包含以下功能：")
    m.table(
        ["功能", "说明"],
        [
            ["设备管理", "维护识别记录归属的设备信息，可新增、启用或停用设备"],
            ["用户管理", "查看系统用户列表，维护用户账号与角色"],
        ],
        widths=[3.6, 11.4],
    )
    m.p("普通用户登录时不显示“后台管理”菜单。")

    m.h2("8.3  系统运行状态")
    m.p("识别页面的“音频与推理信息”区域会显示本次识别使用的硬件（如 GPU 型号）与推理耗时，"
        "可用于判断当前系统是否处于正常运行状态。若该区域显示“模型未加载”等提示，请参照第九章处理。")


def build_ch9(m: Manual):
    m.h1("第九章  常见问题与处理方法")
    m.p("本章列出使用过程中可能遇到的常见问题及处理方法。若按以下方法仍无法解决，请联系系统管理员。")

    m.h2("9.1  音频上传失败")
    m.p("现象：选择文件后页面无反应，或提示上传失败。")
    m.p("处理：确认文件未被其他程序占用；确认文件大小未超过 20 MB；尝试更换文件后重新上传。")

    m.h2("9.2  音频格式不支持")
    m.p("现象：提示“不支持的音频格式”。")
    m.p("处理：系统支持 wav、mp3、flac、ogg、oga 五种格式。请使用音频转换工具将文件转换为上述格式之一后重新上传。")

    m.h2("9.3  音频文件读取失败")
    m.p("现象：提示“音频读取失败”或“音频无有效采样点”。")
    m.p("处理：文件可能已损坏或为空文件。请用播放器确认文件可正常播放，必要时重新导出音频。")

    m.h2("9.4  模型未加载或识别失败")
    m.p("现象：提示“模型未加载”或“所有模型推理失败”。")
    m.p("处理：该问题通常由后端服务启动异常或显卡环境异常引起，普通用户无法自行修复，请联系管理员重启后端服务并检查模型加载日志。")

    m.h2("9.5  识别过程中出现错误")
    m.p("现象：识别长时间无响应，或提示推理失败。")
    m.p("处理：先等待一段时间（长音频与多模型对比耗时较长）；若仍失败，刷新页面后重试；多次失败请联系管理员。")

    m.h2("9.6  后端服务未启动")
    m.p("现象：页面提示“无法连接后端服务”。")
    m.p("处理：确认后端服务已启动并监听 8000 端口；若由管理员部署，请联系管理员启动服务。")

    m.h2("9.7  页面无法访问")
    m.p("现象：浏览器显示“无法访问此网站”。")
    m.p("处理：确认前端服务已启动；确认访问地址与端口正确；清除浏览器缓存后重试。")

    m.h2("9.8  历史记录无法显示")
    m.p("现象：“识别记录”页面为空或不显示新记录。")
    m.p("处理：确认已登录且账号有查看权限；尝试点击“查询”刷新；若仍为空，可能是数据库连接异常，请联系管理员。")

    m.h2("9.9  特征分析区域空白")
    m.p("现象：点击“特征分析”后区域无内容。")
    m.p("处理：确认识别已完成；再次点击“特征分析”重新计算；若原始音频文件已被删除，则无法进行特征分析。")


def build_ch10(m: Manual):
    m.h1("第十章  软件使用流程总结")
    m.p("MambaBird鸟类声音识别系统的完整使用流程如下：")
    m.steps([
        "登录系统：打开浏览器访问系统地址，输入账号密码登录；",
        "进入识别页面：点击左侧导航“声音识别”；",
        "上传音频：点击或拖拽上传鸟鸣音频文件（支持 wav/mp3/flac/ogg/oga，≤20 MB）；",
        "选择模型：在“识别设置”中选择识别模型，如需对照可开启“多模型对比”；",
        "执行识别：点击“开始识别”或“开始对比识别”，等待识别完成；",
        "查看结果：查看 Top-1 结果、置信度、Top-5 候选鸟种与滑窗分段结果；",
        "查看音频分析（可选）：点击“特征分析”，查看波形、识别时间轴、频谱与声学指标；",
        "查看历史记录：点击左侧导航“识别记录”，查询、查看详情或复核历史结果。",
    ])
    m.p("以上流程与软件实际界面一致。识别记录在识别完成后自动保存，无需手动保存操作。")


# --------------------------------------------------------------------------- #
def main():
    m = Manual()
    build_cover(m)
    build_toc(m)
    build_ch1(m)
    build_ch2(m)
    build_ch3(m)
    build_ch4(m)
    build_ch5(m)
    build_ch6(m)
    build_ch7(m)
    build_ch8(m)
    build_ch9(m)
    build_ch10(m)
    m.doc.save(OUT)
    print(f"saved: {OUT}  ({OUT.stat().st_size/1024:.0f} KB)")


if __name__ == "__main__":
    main()
