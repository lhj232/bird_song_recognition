# -*- coding: utf-8 -*-
"""生成 MambaBird V1.0 用户手册（Word）。"""
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

R = Path(r"D:\Projects\MambaBird")
BASE = R / "outputs" / "final_research" / "user_manual_v1.0"
SHOT = BASE / "screenshots"
FIG = BASE / "figures"
OUT = BASE / "MambaBird_V1.0_用户手册.docx"

doc = Document()

# ---- 页面 ----
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
sec.top_margin = Cm(2.5); sec.bottom_margin = Cm(2.2)
sec.left_margin = Cm(2.8); sec.right_margin = Cm(2.6)

# ---- 默认字体 ----
style = doc.styles["Normal"]
style.font.name = "宋体"
style.font.size = Pt(12)
style._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
style.paragraph_format.line_spacing = 1.5
style.paragraph_format.space_after = Pt(6)


def set_font(run, name="宋体", size=12, bold=False, color=None):
    run.font.name = name
    run.font.size = Pt(size)
    run.bold = bold
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    if color:
        run.font.color.rgb = RGBColor(*color)


def h1(text):
    p = doc.add_heading(level=1)
    r = p.add_run(text)
    set_font(r, "黑体", 18, True)
    p.paragraph_format.space_before = Pt(18)
    p.paragraph_format.space_after = Pt(10)
    return p


def h2(text):
    p = doc.add_heading(level=2)
    r = p.add_run(text)
    set_font(r, "黑体", 15, True)
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(8)
    return p


def h3(text):
    p = doc.add_heading(level=3)
    r = p.add_run(text)
    set_font(r, "黑体", 13, True)
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(6)
    return p


def p(text, bold_prefix=None, align=None, indent=True):
    par = doc.add_paragraph()
    if indent:
        par.paragraph_format.first_line_indent = Pt(24)
    if align:
        par.alignment = align
    if bold_prefix:
        r = par.add_run(bold_prefix)
        set_font(r, "宋体", 12, True)
    r = par.add_run(text)
    set_font(r, "宋体", 12)
    return par


def bullet(text, level=0):
    par = doc.add_paragraph(style="List Bullet")
    if level:
        par.paragraph_format.left_indent = Cm(1.2 + 0.6 * level)
    r = par.add_run(text)
    set_font(r, "宋体", 12)
    return par


def numbered(text):
    par = doc.add_paragraph(style="List Number")
    r = par.add_run(text)
    set_font(r, "宋体", 12)


def table(headers, rows, widths=None, font_size=10.5, header_fill="E8F3EC"):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = t.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = ""
        par = hdr[i].paragraphs[0]
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = par.add_run(h)
        set_font(r, "黑体", font_size, True)
        shd = OxmlElement("w:shd"); shd.set(qn("w:fill"), header_fill)
        hdr[i]._tc.get_or_add_tcPr().append(shd)
    for row in rows:
        cells = t.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = ""
            par = cells[i].paragraphs[0]
            r = par.add_run(str(val))
            set_font(r, "宋体", font_size)
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    doc.add_paragraph()
    return t


def pic(path, width_in=6.1):
    doc.add_picture(str(path), width=Inches(width_in))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER


def caption(text):
    par = doc.add_paragraph()
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = par.add_run(text)
    set_font(r, "宋体", 10)
    par.paragraph_format.space_after = Pt(10)


def page_break():
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def add_page_number_footer():
    footer = doc.sections[0].footer
    par = footer.paragraphs[0]
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = par.add_run()
    fld1 = OxmlElement("w:fldChar"); fld1.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText"); instr.set(qn("xml:space"), "preserve"); instr.text = "PAGE"
    fld2 = OxmlElement("w:fldChar"); fld2.set(qn("w:fldCharType"), "end")
    run._r.append(fld1); run._r.append(instr); run._r.append(fld2)
    set_font(run, "宋体", 9)


def add_header(text):
    hp = doc.sections[0].header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r = hp.add_run(text)
    set_font(r, "宋体", 9, color=(0x66, 0x66, 0x66))


add_header("MambaBird 鸟类声音智能识别系统 V1.0  用户手册")
add_page_number_footer()

# ================= 封面 =================
for _ in range(4):
    doc.add_paragraph()
t = doc.add_paragraph(); t.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = t.add_run("MambaBird 鸟类声音智能识别系统")
set_font(r, "黑体", 28, True, (0x22, 0x54, 0x3f))
t2 = doc.add_paragraph(); t2.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = t2.add_run("用 户 手 册")
set_font(r, "黑体", 22, True, (0x2f, 0x80, 0x62))
for _ in range(3):
    doc.add_paragraph()
info = [("软件名称", "MambaBird 鸟类声音智能识别系统"), ("软件版本", "V1.0"),
        ("文档版本", "V1.0"), ("编制日期", "2026 年 11 月")]
for k, v in info:
    par = doc.add_paragraph(); par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = par.add_run(f"{k}：{v}")
    set_font(r, "宋体", 12)
for _ in range(6):
    doc.add_paragraph()
par = doc.add_paragraph(); par.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = par.add_run("MambaBird 项目组")
set_font(r, "宋体", 12)
page_break()

# ================= 修订记录 =================
h1("修订记录")
table(["版本", "日期", "修订内容", "编制"],
      [["V1.0", "2026-11", "首次发布，覆盖登录、识别、比较、音频分析、历史记录与系统管理", "项目组"]],
      widths=[2.0, 3.0, 9.0, 2.5])
page_break()

# ================= 目录 =================
h1("目  录")
toc_par = doc.add_paragraph()
run = toc_par.add_run()
fld1 = OxmlElement("w:fldChar"); fld1.set(qn("w:fldCharType"), "begin")
instr = OxmlElement("w:instrText"); instr.set(qn("xml:space"), "preserve")
instr.text = 'TOC \\o "1-3" \\h \\z \\u'
fld2 = OxmlElement("w:fldChar"); fld2.set(qn("w:fldCharType"), "separate")
fld3 = OxmlElement("w:fldChar"); fld3.set(qn("w:fldCharType"), "end")
run._r.append(fld1); run._r.append(instr); run._r.append(fld2); run._r.append(fld3)
par = doc.add_paragraph()
r = par.add_run("（在 Word 中右键“更新域”可生成带页码的目录）")
set_font(r, "宋体", 10, color=(0x99, 0x99, 0x99))
page_break()

# ================= 第一章 =================
h1("第一章 软件概述")
h2("1.1 软件简介")
p("MambaBird 鸟类声音智能识别系统是一套面向鸟类声音识别与分析场景的桌面级 Web 应用。"
  "用户通过浏览器上传一段鸟鸣录音，系统自动完成音频解码、单声道化、重采样与滑动窗口切分，"
  "调用内置的深度学习模型对每个时间窗口进行分类，并给出整段音频与各时间窗的候选鸟种（Top-5）、"
  "置信度分数、波形与频谱特征。系统同时提供多模型并列比较、识别历史记录、鸟类科普与用户权限管理等功能。")
p("本版本为 V1.0，内置五条已冻结的模型路线：M0-SpecAug、FA2-HeadCrop A42、FA2-RandomCrop B42、"
  "Perch-MLP 以及 Mamba+Perch 融合模型（Fusion）。系统默认使用 FA2-RandomCrop B42。"
  "所有模型仅用于推理，不包含训练或微调功能。")
p("需要特别说明的是：本手册是软件操作说明，不包含模型研究过程中的实验指标（如 Macro-F1、"
  "cmAP、AUROC、外部验证结果等）。这些内容属于项目研究报告，不作为软件功能向使用者介绍。")

h2("1.2 软件建设目标")
for t in ["降低鸟类声音识别技术的使用门槛，使非专业用户也能完成一次规范的音频识别；",
          "将多种模型整合到统一界面，支持单模型识别与多模型比较，便于对照不同模型的结果；",
          "提供连续时间窗口分析与波形、频谱可视化，帮助用户理解音频结构与模型判断依据；",
          "记录识别历史，支持查询、回看与复核，便于长期观察与资料整理；",
          "通过账号与权限机制隔离数据，保证普通用户与管理员的操作边界清晰。"]:
    bullet(t)

h2("1.3 软件适用对象")
table(["对象", "典型需求"],
      [["观鸟爱好者", "录制鸟鸣后快速获得候选鸟种，辅助识别与记录"],
       ["学生与教师", "用于生物声学、机器学习相关课程的教学演示与课外实践"],
       ["科研辅助人员", "批量整理音频、查看分窗结果与频谱特征"],
       ["保护与监测人员", "对野外录音进行初步筛查，形成待复核清单"]],
      widths=[4.0, 11.0])

h2("1.4 软件主要功能")
table(["功能", "说明"],
      [["音频上传与预处理", "支持 WAV、MP3、FLAC、OGG 等格式，自动完成单声道化、32 kHz 重采样与滑窗切分"],
       ["五种模型管理", "五个模型统一注册、按需加载，显示设备与参数量信息"],
       ["单模型识别", "选择任一模型对音频识别，输出 182 类 Top-5 与分窗结果"],
       ["多模型比较", "同时选择 2–5 个模型并列识别，展示各模型的 Top-1、置信度、设备与耗时"],
       ["连续音频分析", "按 5 秒窗口、2.5 秒步长输出每个时间段的识别结果"],
       ["音频特征展示", "波形、Log-Mel 频谱与声学统计"],
       ["历史记录", "识别记录自动保存，支持条件查询、详情查看、声学分析与删除"],
       ["系统管理", "用户列表、设备管理、模型与运行状态查看"]],
      widths=[4.2, 10.8])

h2("1.5 软件特点")
for t in ["多模型并列：同一段音频可同时用多个模型识别，结果并排展示，便于比较；",
          "分窗可见：不仅给出整段结论，还给出每个 5 秒窗口的时间范围与 Top-5；",
          "特征可视化：提供波形与 STFT/Log-Mel 频谱，辅助判断音频质量与鸣声结构；",
          "部署轻量：模型权重本地存放，推理在本机 GPU/CPU 完成，音频不出内网；",
          "权限清晰：普通用户与管理员的操作范围由后端鉴权控制，而非仅靠界面隐藏；",
          "可追溯：识别记录保存模型、设备、耗时与分窗结果，便于回看。"]:
    bullet(t)
page_break()

# ================= 第二章 =================
h1("第二章 软件设计与系统组成")
h2("2.1 系统总体架构")
p("系统采用前后端分离架构，自上而下分为用户层、前端表现层、后端接口层、服务层、模型层与数据层，如图 1 所示。")
pic(FIG / "fig1_architecture.png", 6.3)
caption("图1  系统总体架构")
p("各层职责如下：")
table(["层次", "组成", "职责"],
      [["用户层", "浏览器（Chrome / Edge 等）", "发起页面访问、上传音频、查看结果"],
       ["表现层", "Vue 3 + TypeScript + Vite + Element Plus", "页面渲染、交互控制、调用后端接口"],
       ["接口层", "FastAPI + Uvicorn", "认证鉴权、参数校验、路由分发、统一错误返回"],
       ["服务层", "ModelService、适配器、音频服务、历史与权限服务", "模型加载与推理调度、音频处理、数据持久化"],
       ["模型层", "五个冻结模型 + Perch ONNX 编码器", "逐窗分类，输出 182 类分数"],
       ["数据层", "PostgreSQL、文件存储", "用户、记录、分窗结果、设备、物种与上传音频"]],
      widths=[2.6, 6.0, 6.4])

h2("2.2 系统功能模块设计")
p("系统功能模块划分为账号与权限、声音识别、音频分析、记录管理、系统管理五个部分，如图 2 所示。")
pic(FIG / "fig2_modules.png", 6.3)
caption("图2  系统功能模块")
table(["模块", "包含功能"],
      [["账号与权限", "登录、注册、JWT 鉴权、普通用户/管理员角色"],
       ["声音识别", "音频上传、单模型识别、多模型比较、Top-5 展示"],
       ["音频分析", "波形展示、STFT/Log-Mel 频谱、滑窗分段、分段 Top-5"],
       ["记录管理", "历史列表、条件查询、详情、声学分析、删除与复核"],
       ["系统管理", "用户列表、设备管理、模型与系统状态"]],
      widths=[3.6, 11.4])

h2("2.3 模型组成与功能说明")
p("系统内置五个模型，均以推理模式运行，不使用训练期数据增强。模型信息如下表。")
table(["模型名称", "模型标识", "结构简述", "参数量", "运行设备", "说明"],
      [["M0-SpecAug", "v5_m0_specaug", "AudioMamba 基础模型", "507,190", "GPU", "基础对照模型"],
       ["FA2-HeadCrop A42", "v5_fa2_lnrf", "AudioMamba + 局部非线性频率残差", "507,248", "GPU", "随机裁剪实验的固定头部对照"],
       ["FA2-RandomCrop B42", "v6_fa2_randomcrop", "结构同 A42，训练使用随机时间裁剪", "507,248", "GPU", "系统默认模型"],
       ["Perch-MLP", "perch_mlp_s42", "Perch 2.0 编码器 + MLP 分类头", "883,382（头）", "ONNX CPU + 头 GPU", "迁移学习对照"],
       ["Mamba+Perch Fusion", "perch_fusion_s42", "A42 特征 + Perch 特征门控融合", "984,872（头+冻结主干）", "ONNX CPU + GPU", "融合对照，Mamba 分支固定为 A42"]],
      widths=[3.0, 3.2, 4.6, 2.4, 2.2, 4.0], font_size=9.5)
p("说明：模型推理时使用确定性窗口输入。随机裁剪仅存在于 B42 的训练阶段，推理阶段不使用随机裁剪；"
  "Perch-MLP 以原始波形送入 ONNX 编码器，不经过 Mamba 的 Log-Mel 前端；"
  "Fusion 的 Mamba 分支固定使用 A42 权重。")

h2("2.4 系统业务流程设计")
p("系统主要业务流程如图 3 所示：用户登录后上传音频，选择单模型或多模型模式提交识别，"
  "后端完成推理后返回整段与分窗结果；单模型结果自动保存，多模型比较结果默认不保存（管理员可保存）。")
pic(FIG / "fig3_business_flow.png", 6.3)
caption("图3  系统业务流程")
p("音频识别处理的具体步骤如图 4 所示。")
pic(FIG / "fig4_audio_pipeline.png", 6.3)
caption("图4  音频识别处理流程")

h2("2.5 软件运行环境")
table(["类别", "要求"],
      [["操作系统", "Windows 10/11 或 Linux（本手册以 Windows 为例）"],
       ["Python", "3.10（当前部署环境 3.10.20）"],
       ["深度学习框架", "PyTorch 2.1.1 + CUDA 11.8；mamba_ssm 1.1.3"],
       ["ONNX Runtime", "1.23.2（CPU 推理，用于 Perch 编码器）"],
       ["数据库", "PostgreSQL（当前 18.x）"],
       ["前端构建", "Node.js 18+ 与 npm；Vue 3 / Vite 5"],
       ["浏览器", "Chrome、Edge 等现代浏览器"],
       ["硬件", "建议 NVIDIA GPU（显存 ≥4 GB）；CPU 也可运行但速度较慢"],
       ["端口", "后端默认 8000；前端开发/预览 5173 或 4173"]],
      widths=[3.2, 11.8])

h2("2.6 用户权限设计")
table(["功能", "普通用户", "管理员"],
      [["登录、查看数据概览", "√", "√"],
       ["单模型识别（结果自动保存）", "√", "√"],
       ["多模型比较", "√（结果不保存）", "√（可保存）"],
       ["查看历史记录", "仅本人", "全部"],
       ["删除记录", "仅本人", "全部"],
       ["复核状态调整", "×", "√"],
       ["用户列表查看", "×", "√"],
       ["设备管理", "×", "√"]],
      widths=[7.0, 4.5, 3.5])
p("权限由后端基于 JWT 中的用户角色判断，界面隐藏仅作辅助，不作为安全边界。")
page_break()

# ================= 第三章 =================
h1("第三章 软件安装、启动与登录")
h2("3.1 系统部署前准备")
p("部署前请确认以下条件：")
for t in ["已安装 Python 3.10，并安装项目依赖（PyTorch、mamba_ssm、onnxruntime、FastAPI 等）；",
          "已安装 PostgreSQL，并创建数据库（默认库名 mambabird）；",
          "模型权重与 Perch ONNX 文件已放置在项目 outputs 目录的对应位置；",
          "前端已执行构建，或具备 Node.js 环境用于构建；",
          "服务器防火墙允许访问后端端口（默认 8000）与前端端口。"]:
    bullet(t)
p("后端通过环境变量读取数据库连接。首次启动前需设置：")
table(["环境变量", "示例", "说明"],
      [["DATABASE_URL", "postgresql+asyncpg://postgres:密码@localhost:5432/mambabird", "数据库连接串"],
       ["CORS_ORIGINS", "http://localhost:5173,http://localhost:4173", "允许访问的前端地址（逗号分隔）"]],
      widths=[3.4, 7.6, 4.0], font_size=10)

h2("3.2 软件启动")
p("（1）启动后端服务。进入 web_app 目录，执行：")
par = doc.add_paragraph()
r = par.add_run("python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000")
set_font(r, "Consolas", 10.5)
p("启动日志会输出模型加载状态，正常情况下依次显示：v5_fa2_lnrf、v5_m0_specaug、v6_fa2_randomcrop 已加载；"
  "perch_mlp_s42、perch_fusion_s42 为懒加载（首次使用时加载）。")
p("（2）启动前端。进入 web_app/frontend 目录，执行构建并启动静态服务：")
for cmd in ["npm run build", "npm run preview -- --port 4173"]:
    par = doc.add_paragraph()
    r = par.add_run(cmd)
    set_font(r, "Consolas", 10.5)
p("如使用开发模式，可执行 npm run dev（默认端口 5173）。注意：前端默认通过 VITE_API_BASE "
  "访问后端，未配置时为 http://localhost:8000，需与后端端口一致。")

h2("3.3 系统访问")
p("在浏览器地址栏输入前端地址，例如 http://localhost:4173（预览）或部署后的域名，即可打开登录页。"
  "若页面能打开但登录后提示网络错误，请检查后端端口、CORS_ORIGINS 配置与数据库连接。")

h2("3.4 用户登录")
p("登录页左侧为系统介绍与配图，右侧为登录面板，如图 5 所示。")
pic(SHOT / "F01_login.png", 6.3)
caption("图5  系统登录页面（F01）")
p("操作步骤：")
for i, t in enumerate(["在“用户名”输入框输入账号；", "在“密码”输入框输入密码；",
                       "点击“登 录”按钮；", "登录成功后进入数据概览页面。"]):
    numbered(t)
p("首次使用可切换到“注册”标签自行注册普通用户；注册后角色固定为普通用户，管理员账号由部署人员初始化。")

h2("3.5 系统主界面")
p("登录后进入系统主界面，左侧为导航菜单，顶部为面包屑与账号信息，中间为内容区，如图 6 所示。")
pic(SHOT / "F02_dashboard.png", 6.3)
caption("图6  系统主界面（数据概览，F02）")
table(["区域", "说明"],
      [["左侧菜单", "数据概览、声音识别、识别记录、鸟类科普；管理员额外显示设备管理、用户管理"],
       ["顶部栏", "页面标题与路径；“上传识别”快捷入口；当前用户与角色"],
       ["内容区", "统计卡片、趋势图、鸟种分布、最近记录等（数据概览页）"]],
      widths=[3.0, 12.0])
page_break()

# ================= 第四章 =================
h1("第四章 核心功能操作说明")
h2("4.1 音频文件上传")
p("进入“声音识别”页面，页面上方为“音频文件”卡片，如图 7 所示。")
pic(SHOT / "F03_recognize_empty.png", 6.3)
caption("图7  声音识别页面（上传前，F03）")
p("操作步骤：")
for t in ["将音频文件拖拽到虚线区域内，或点击区域选择文件；",
          "系统显示文件名、大小与播放器，可直接试听；",
          "如需更换文件，点击“移除”后重新上传；",
          "支持格式：wav、mp3、flac、ogg（以及 oga）；单个文件大小受系统配置限制。"]:
    numbered(t)
p("上传成功后，文件信息显示在虚线框下方；若格式不支持或文件为空，系统会给出明确提示，不进入识别流程。")
pic(SHOT / "F05_single_model.png", 6.3)
caption("图8  上传完成后的单模型设置（F05）")

h2("4.2 音频预处理与波形展示")
p("系统在识别前会对音频进行统一预处理：解码为单声道、重采样到 32 kHz、按 5 秒窗口与 2.5 秒步长切分。"
  "这些参数在界面中以提示文字说明，用户无需手动设置。")
p("在“音频特征”标签页中可查看波形，如图 9 所示。波形上方标注窗口划分，点击段号可查看对应时间段。")
pic(SHOT / "F04_waveform.png", 6.3)
caption("图9  音频波形展示（F04）")
p("注意：波形与频谱用于辅助理解音频结构；模型实际输入由各模型自身的前端决定"
  "（Mamba 系使用 Log-Mel，Perch 使用原始波形），界面中的 Log-Mel 图是统一的可视化分析，"
  "并非 Perch 的实际输入。")

h2("4.3 单模型智能识别")
p("识别设置区提供“识别模式”选择：单模型、多模型（可多选）。默认选中“单模型”。")
p("操作步骤：")
for t in ["确认“识别模式”为“单模型”；",
          "在“识别模型”下拉框中选择模型（默认 FA2-RandomCrop B42，可按系列展开选择）；",
          "点击“开始识别”按钮；",
          "等待识别完成后，页面下方出现“识别结果”与“音频特征”两个标签页。"]:
    numbered(t)
pic(SHOT / "F06_single_result.png", 6.3)
caption("图10  单模型识别结果（F06）")
p("识别结果包含：")
table(["内容", "说明"],
      [["主结果卡片", "Top-1 鸟种（中文名、学名、标签）、置信度、查看鸟类科普入口"],
       ["音频与推理信息", "时长、采样率、格式、推理耗时、滑窗数、归属设备"],
       ["Top-5 候选鸟种", "整段音频的 5 个候选及置信度条"],
       ["滑窗分段结果", "每个时间段的 Top-5，可展开查看"]],
      widths=[4.0, 11.0])
p("说明：界面中的“置信度”是模型对 182 个类别输出的 softmax 分数，用于相对比较，"
  "不代表该鸟种真实存在的概率，也不应作为物种鉴定的唯一依据。")

h2("4.4 多模型识别与结果比较")
p("将“识别模式”切换为“多模型（可多选）”，会出现多选下拉框，如图 11 所示。")
pic(SHOT / "F07_multi_select.png", 6.3)
caption("图11  多模型选择（F07）")
p("操作步骤：")
for t in ["切换识别模式为“多模型（可多选）”；",
          "在“选择模型（2–5 个）”中勾选至少两个模型（默认已选 B42）；",
          "点击“开始识别”；",
          "识别完成后，结果区顶部出现“多模型对比”表格，如图 12 所示。"]:
    numbered(t)
pic(SHOT / "F08_multi_result.png", 6.3)
caption("图12  多模型比较结果（F08）")
table(["列", "说明"],
      [["模型", "模型显示名称，主结果带“主结果”标记"],
       ["Top-1 鸟种", "该模型给出的最高分鸟种"],
       ["置信度", "该模型 Top-1 的 softmax 分数"],
       ["系列", "mamba / perch / fusion"],
       ["参数量", "模型可训练参数量"],
       ["设备", "cuda 或 mix(onnx:cpu, head:cuda) 等"],
       ["耗时", "该模型本次推理耗时"]],
      widths=[3.0, 12.0])
p("表格下方可通过单选按钮切换查看某个模型的详细 Top-5 与分窗结果。"
  "普通用户的多模型比较结果不会写入数据库；管理员登录后比较结果会保存，便于后续复核。")

h2("4.5 连续音频分析与滑动窗口识别")
p("系统对长音频按固定规则切分：窗口长度 5 秒，步长 2.5 秒；不足一个窗口的尾段按末尾对齐处理。"
  "例如 20 秒音频得到 7 个窗口，60 秒得到 23 个窗口，180 秒得到 71 个窗口。")
p("在“音频特征”标签页中，波形下方为“识别时间轴”与分段表，如图 13、图 14 所示。")
pic(SHOT / "F09_continuous.png", 6.3)
caption("图13  连续音频分析（F09）")
pic(SHOT / "F10_segments.png", 6.3)
caption("图14  滑窗分段识别结果（F10）")
table(["列", "说明"],
      [["段", "窗口序号，从 1 开始"],
       ["时间范围", "该窗口的起止时间（秒）"],
       ["模型列", "单模型时为该模型名称；多模型时为多个模型并列"],
       ["状态", "低分需复核 / 一致等提示"]],
      widths=[3.0, 12.0])
p("点击任一段可查看该段的 Top-5，并可“试听本段”。"
  "需要说明的是，分段结果是窗口级判断，时间边界受 5 秒窗口长度限制，"
  "不能等同于精确的鸟鸣事件起止定位。")

h2("4.6 频谱分析（STFT / Log-Mel）")
p("在“音频特征”标签页中，频谱区域支持在“STFT 频谱”与“Log-Mel 频谱”之间切换，并可选择显示频段"
  "（0–16 kHz / 0–8 kHz / 0–4 kHz），如图 15 所示。")
pic(SHOT / "F11_logmel.png", 6.3)
caption("图15  频谱分析（STFT / Log-Mel 可切换，F11）")
p("操作步骤：")
for t in ["进入“音频特征”标签页；", "点击“Log-Mel 频谱”按钮；",
          "在右上角选择显示频段；", "将鼠标移到图上查看时间与频率信息；",
          "点击“恢复默认”可重置缩放。"]:
    numbered(t)
p("频谱用于观察鸣声的频率分布与时间结构，是辅助分析工具；"
  "对于 Perch-MLP，模型实际输入是原始波形，界面中的 Log-Mel 图不代表其输入特征。")

h2("4.7 识别结果保存")
p("单模型识别完成后，结果自动保存到“识别记录”，页面显示“记录 #编号 已保存”，"
  "可点击“在识别记录中查看”跳转。")
p("多模型比较结果默认不保存，页面提示“比较结果未保存（仅管理员可保存）”。"
  "管理员登录后发起的比较会保存，普通用户仅用于即时对比。")
page_break()

# ================= 第五章 =================
h1("第五章 历史记录与数据管理")
h2("5.1 历史记录页面")
p("点击左侧“识别记录”进入历史页面，如图 16 所示。列表展示记录的文件名、Top-1 鸟种、置信度、"
  "模型、时间、时长、复核状态等信息。")
pic(SHOT / "F12_history.png", 6.3)
caption("图16  历史记录列表（F12）")

h2("5.2 历史记录查询")
p("页面顶部提供筛选条件：")
table(["条件", "说明"],
      [["关键词", "匹配文件名、标签、英文名、学名"],
       ["鸟种", "按 Top-1 鸟种筛选"],
       ["模型", "按识别使用的模型筛选"],
       ["设备", "按归属设备筛选"],
       ["复核状态", "待复核 / 可信 / 不可信 / 已确认"],
       ["日期范围", "按识别日期起止筛选"]],
      widths=[3.2, 11.8])
p("设置条件后列表自动刷新；分页控件可切换页码与每页条数。普通用户只能查询到自己的记录，"
  "管理员可查询全部记录。")

h2("5.3 历史记录详情")
p("点击列表中的记录或“详情”进入详情页，如图 17 所示。详情包括：音频信息与播放器、识别结果与 Top-5、"
  "分窗结果、声学分析（波形、频谱、RMS）、复核状态与备注。")
pic(SHOT / "F13_history_detail.png", 6.3)
caption("图17  历史记录详情（F13）")
p("在详情页可进行：试听原始音频、查看某段的分窗 Top-5、进入声学分析、修改复核状态（管理员）。")

h2("5.4 记录管理")
for t in ["删除：记录所有者或管理员可删除记录，删除前系统会二次确认；",
          "复核：管理员可将记录标记为可信 / 不可信 / 已确认，并填写备注；",
          "导出：当前版本以页面查看为主，暂未提供批量导出按钮；",
          "说明：删除操作不可恢复，请谨慎执行。"]:
    bullet(t)

h2("5.5 数据安全与隐私")
for t in ["用户只能访问自己的识别记录；管理员可访问全部记录，权限由后端校验；",
          "上传的音频保存在服务器存储目录，记录中保存路径与文件信息；",
          "请勿上传涉及他人隐私或未经授权的录音；",
          "对外演示或共享记录时，应注意隐去敏感的地点与时间信息。"]:
    bullet(t)
page_break()

# ================= 第六章 =================
h1("第六章 系统管理功能")
h2("6.1 用户管理")
p("管理员登录后，左侧菜单出现“用户管理”。页面展示用户列表，如图 18 所示，"
  "包括用户名、角色、状态、创建时间与最近登录时间。")
pic(SHOT / "F14_user_admin.png", 6.3)
caption("图18  用户管理页面（F14）")
p("说明：当前版本提供用户列表查看与账号注册（登录页“注册”标签）；"
  "角色的变更由部署人员在数据库中维护，界面暂不提供角色编辑按钮。")

h2("6.2 模型配置管理")
p("模型通过 web_app/model_config.py 静态注册，包含：模型标识、显示名称、权重路径、实验配置、"
  "元数据、参数量、SHA256、是否懒加载等字段。")
table(["配置项", "说明"],
      [["模型标识", "如 v5_fa2_lnrf、v6_fa2_randomcrop"],
       ["显示名称", "界面下拉与结果中显示的名称"],
       ["权重路径", "checkpoint 文件路径"],
       ["参数量 / 大小", "界面展示用"],
       ["SHA256", "启动校验与清单核对"],
       ["懒加载", "Perch/Fusion 首次使用时加载"],
       ["默认模型", "DEFAULT_MODEL，当前为 v6_fa2_randomcrop"]],
      widths=[3.4, 11.6])
p("修改模型配置后需重启后端服务生效；系统不提供在线修改模型结构或权重的功能。")

h2("6.3 系统运行状态")
p("系统提供状态接口用于查看模型加载情况、默认模型、设备与识别总数：")
par = doc.add_paragraph()
r = par.add_run("GET /api/system/status")
set_font(r, "Consolas", 10.5)
p("返回示例字段包括：model_loaded、model_name、device、total_recognitions。"
  "前端“数据概览”页面展示识别总数、鸟种数、最近记录与模型使用分布。")

h2("6.4 系统维护")
for t in ["日志：后端运行日志输出到控制台或启动时指定的日志文件，出现异常时优先查看；",
          "磁盘：上传音频与识别记录会持续增长，建议定期清理无用音频与记录；",
          "数据库：建议定期备份 PostgreSQL 数据库；",
          "模型文件：不要随意替换权重；如需升级模型，应同步更新 model_config.py 中的路径与 SHA256。"]:
    bullet(t)
page_break()

# ================= 第七章 =================
h1("第七章 异常处理与常见问题")
h2("7.1 音频文件常见问题")
table(["现象", "可能原因", "处理建议"],
      [["上传后提示“不支持的音频格式”", "文件扩展名不在支持列表内", "转换为 wav/mp3/flac/ogg 后重试"],
       ["提示“上传文件为空”", "文件大小为 0 或读取失败", "检查文件是否完整"],
       ["播放器无法播放但可识别", "浏览器不支持该编码", "不影响后端识别，可忽略"],
       ["长音频识别时间较长", "窗口数量多、模型在 CPU 上运行", "等待完成，或使用 GPU 部署"]],
      widths=[5.0, 5.0, 5.0])

h2("7.2 模型识别常见问题")
table(["现象", "可能原因", "处理建议"],
      [["识别按钮不可点击", "未上传文件，或多模型模式下选中数量不足 2 个", "上传音频并至少选择两个模型"],
       ["提示“模型未加载”", "权重缺失或加载失败", "查看后端日志，检查权重路径与 SHA256"],
       ["Perch/Fusion 首次识别较慢", "懒加载需初始化 ONNX Session", "首次等待数秒，后续复用"],
       ["结果置信度普遍偏低", "音频质量差、目标鸟种不在 182 类中", "更换清晰音频，结合人工判断"],
       ["多个模型结论不一致", "模型能力与训练数据不同", "作为参考，查看分窗结果与频谱"]],
      widths=[5.0, 5.0, 5.0])

h2("7.3 页面交互常见问题")
table(["现象", "可能原因", "处理建议"],
      [["登录后立即跳回登录页", "令牌过期或后端不可达", "重新登录，检查后端与 CORS 配置"],
       ["页面空白或样式错乱", "前端静态资源未正确部署", "重新执行 npm run build 并刷新缓存"],
       ["图片/频谱不显示", "浏览器兼容或音频解析失败", "更换 Chrome/Edge，重试"]],
      widths=[5.0, 5.0, 5.0])

h2("7.4 服务运行常见问题")
table(["现象", "可能原因", "处理建议"],
      [["启动时报数据库连接失败", "DATABASE_URL 不正确或数据库未启动", "检查连接串与 PostgreSQL 服务"],
       ["端口被占用", "已有服务在运行", "更换端口或停止旧进程"],
       ["浏览器报跨域错误", "CORS_ORIGINS 未包含前端地址", "在后端环境变量中加入前端地址并重启"],
       ["显存不足", "多模型同时加载", "减少同时比较的模型数量或改用 CPU"]],
      widths=[5.0, 5.0, 5.0])

h2("7.5 错误信息说明")
table(["提示信息", "含义", "处理"],
      [["不支持的音频格式: .txt", "扩展名不在允许列表", "更换格式"],
       ["未知模型: xxx", "模型标识不存在", "使用界面提供的模型"],
       ["模型未加载: xxx", "模型加载失败", "检查权重与日志"],
       ["所有模型推理失败", "全部模型异常", "查看后端日志，逐模型排查"],
       ["记录不存在或无权限", "记录 ID 错误或不属于当前用户", "确认记录归属"]],
      widths=[5.0, 5.0, 5.0])
pic(SHOT / "F15_error.png", 6.3)
caption("图19  异常提示示例（F15）")
page_break()

# ================= 第八章 =================
h1("第八章 使用注意事项")
h2("8.1 音频质量要求")
for t in ["尽量使用无强背景噪声、目标鸟鸣清晰的录音；",
          "采样率过低（如 8 kHz）会损失高频信息，影响识别；",
          "单声道或立体声均可，系统自动合并为单声道；",
          "建议单次上传 1 分钟以内的音频；长音频会增加处理时间；",
          "避免削波（音量过大）与静音片段过长。"]:
    bullet(t)

h2("8.2 识别结果使用说明")
p("系统输出的是 182 类鸟种的 softmax 分数与 Top-5 候选，用于辅助识别与相对比较。"
  "请特别注意：")
for t in ["置信度不是“该鸟存在的概率”，未经概率校准；",
          "分窗结果受 5 秒窗口长度限制，不能当作精确的鸟鸣事件起止时间；",
          "模型可能对训练分布外的物种、地区或录音设备表现下降；",
          "重要结论应结合专家复核、地理分布与季节信息综合判断；",
          "不要把识别结果直接用于执法、保护决策等高风险场景。"]:
    bullet(t)

h2("8.3 数据使用规范")
for t in ["仅上传拥有合法使用权限的音频；",
          "不得上传涉及他人隐私、受保护地区敏感位置或未经授权的录音；",
          "遵守当地关于野生动物录音与数据共享的法律法规；",
          "合理使用系统，不进行高频请求、批量抓取或干扰服务的行为；",
          "发现数据或识别异常时，及时联系管理员处理。"]:
    bullet(t)
page_break()

# ================= 第九章 =================
h1("第九章 附录")
h2("9.1 软件基本信息")
table(["项目", "内容"],
      [["软件名称", "MambaBird 鸟类声音智能识别系统"],
       ["版本号", "V1.0"],
       ["软件分类", "应用软件 / 鸟类声音识别与分析"],
       ["开发语言", "Python、TypeScript、Vue"],
       ["运行平台", "Windows / Linux 服务器 + 浏览器"],
       ["数据库", "PostgreSQL"],
       ["模型数量", "5 个"],
       ["识别类别", "182 类鸟种"]],
      widths=[4.0, 11.0])

h2("9.2 术语说明")
table(["术语", "说明"],
      [["Top-5", "模型给出的 5 个最高分候选鸟种"],
       ["置信度", "softmax 分数，用于相对比较，不是校准概率"],
       ["滑窗", "将长音频按固定长度与步长切分为多个窗口分别识别"],
       ["分窗结果", "每个窗口的时间范围与 Top-5"],
       ["Log-Mel", "一种时频特征表示，用于可视化与部分模型输入"],
       ["ONNX", "开放神经网络交换格式，Perch 编码器以 ONNX 形式部署"],
       ["懒加载", "首次使用时才加载模型，减少启动时间与显存占用"],
       ["JWT", "基于令牌的登录鉴权机制"]],
      widths=[3.5, 11.5])

h2("9.3 版本更新记录")
table(["版本", "日期", "说明"],
      [["V1.0", "2026-11", "首个正式版本：五模型识别、多模型比较、连续窗口分析、历史记录与权限管理"]],
      widths=[2.5, 3.0, 9.5])
p("后续版本如增加实时事件检测、在线校准、批量导出等功能，将另行发布版本说明。")

h2("9.4 联系方式与技术支持")
table(["支持方式", "说明"],
      [["技术支持", "由系统部署单位的信息化/科研支持部门提供"],
       ["问题反馈", "请提供：操作步骤、音频格式与时长、页面提示信息、后端日志片段"],
       ["文档版本", "V1.0（与本手册对应的软件版本一致）"]],
      widths=[4.0, 11.0])
p("（联系方式由部署单位填写。）")

doc.save(OUT)
print("saved", OUT, OUT.stat().st_size / 1024, "KB")
print("paragraphs:", len(doc.paragraphs), "| tables:", len(doc.tables),
      "| images:", len(doc.inline_shapes))
