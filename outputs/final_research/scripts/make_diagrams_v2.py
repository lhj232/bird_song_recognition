# -*- coding: utf-8 -*-
"""用 HTML/CSS/SVG 绘制高质量设计图，并通过 Chrome 渲染为 PNG。"""
import shutil
import subprocess
from pathlib import Path

OUT = Path(r"D:\Projects\MambaBird\outputs\final_research\user_manual_v2.0\figures")
HTML = Path(r"D:\Projects\MambaBird\outputs\final_research\user_manual_v2.0\html")
OUT.mkdir(parents=True, exist_ok=True)
HTML.mkdir(parents=True, exist_ok=True)
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"

BASE_CSS = """
* { box-sizing: border-box; }
body { margin:0; width:1600px; height:980px; font-family:'Microsoft YaHei',sans-serif;
       background:#ffffff; color:#22332b; }
.title { display:none; text-align:center;
         font-size:26px; font-weight:700; color:#1f4d3a; letter-spacing:1px; }
.sub { display:none; text-align:center;
       font-size:14px; color:#7a8b83; }
.box { position:absolute; border:1.5px solid #2f8062; border-radius:12px; background:#eef6f1;
       display:flex; flex-direction:column; align-items:center; justify-content:center;
       text-align:center; padding:10px 14px; font-size:22px; line-height:1.45; }
.box.blue { border-color:#2f6f9f; background:#eef4fa; }
.box.orange { border-color:#c97a2b; background:#fdf4e8; }
.box.gray { border-color:#9aa8a0; background:#f4f7f5; }
.box.dark { border-color:#1f4d3a; background:#1f4d3a; color:#ffffff; }
.box .t { font-weight:700; font-size:24px; }
.box .d { font-size:18px; color:#5c6b63; margin-top:4px; }
.box.dark .d { color:#d8e8df; }
.chip { position:absolute; border:1.2px solid #2f8062; border-radius:10px; background:#ffffff;
        display:flex; align-items:center; justify-content:center; text-align:center;
        font-size:19px; font-weight:600; color:#1f4d3a; padding:6px 8px; line-height:1.35; }
.lbl { position:absolute; font-size:17px; color:#7a8b83; }
svg { position:absolute; left:0; top:0; width:1600px; height:980px; pointer-events:none; }
"""


def page(title, sub, body, name):
    html = f"""<!doctype html><html><head><meta charset="utf-8"><style>{BASE_CSS}</style></head>
<body><div class="title">{title}</div><div class="sub">{sub}</div>{body}</body></html>"""
    p = HTML / f"{name}.html"
    p.write_text(html, encoding="utf-8")
    png = OUT / f"{name}.png"
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                    f"--window-size=1600,980", "--force-device-scale-factor=2",
                    f"--screenshot={png}", p.as_uri()],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("  ", png.name, f"{png.stat().st_size/1024:.0f} KB")


def arrows(items):
    """items: list of (x1,y1,x2,y2,label)"""
    parts = []
    for x1, y1, x2, y2, lab in items:
        parts.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#5f7a6c" stroke-width="2" marker-end="url(#a)"/>')
        if lab:
            parts.append(f'<text x="{(x1+x2)/2+8}" y="{(y1+y2)/2-6}" font-size="16" fill="#7a8b83">{lab}</text>')
    return ('<svg><defs><marker id="a" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto">'
            '<path d="M0,0 L0,6 L9,3 z" fill="#5f7a6c"/></marker></defs>' + "".join(parts) + "</svg>")


# ---------------- 图1 架构 ----------------
def fig_arch():
    body = f"""
<div class="box blue" style="left:60px; top:130px; width:200px; height:110px;">
  <div class="t">用户</div><div class="d">普通用户 / 管理员<br>Chrome / Edge 浏览器</div></div>
<div class="box blue" style="left:330px; top:120px; width:1010px; height:130px;">
  <div class="t">前端表现层　Vue 3 + TypeScript + Vite + Element Plus</div>
  <div class="d">登录 · 数据概览 · 声音识别 · 识别记录 · 鸟类科普 · 设备/用户管理</div></div>
<div class="box orange" style="left:330px; top:300px; width:1010px; height:110px;">
  <div class="t">后端接口层　FastAPI + Uvicorn</div>
  <div class="d">JWT 认证 · 参数校验 · 识别与比较 · 音频分析 · 历史 · 物种 · 统计 · 设备 · 系统信息</div></div>
<div class="box" style="left:180px; top:470px; width:470px; height:130px;">
  <div class="t">模型服务层</div>
  <div class="d">ModelService + 三个适配器<br>懒加载 · ONNX Session 复用 · 单模型失败隔离</div></div>
<div class="box" style="left:750px; top:470px; width:470px; height:130px;">
  <div class="t">业务与数据服务</div>
  <div class="d">音频解码/重采样/切窗/分析<br>历史与权限 · SQLAlchemy 异步访问</div></div>
<div class="box gray" style="left:180px; top:650px; width:1040px; height:100px;">
  <div class="t">模型层（五个冻结模型，推理模式）</div>
  <div class="d">M0-SpecAug ｜ A42 HeadCrop ｜ B42 RandomCrop（默认） ｜ Perch-MLP ｜ Mamba+Perch Fusion</div></div>
<div class="box gray" style="left:180px; top:790px; width:1040px; height:52px; font-size:14px;">
  <div>数据层：PostgreSQL（用户/记录/分窗/设备/物种） · 文件存储（音频） · 模型权重与 ONNX</div></div>
""" + arrows([
        (260, 185, 328, 185, "HTTP"),
        (835, 250, 835, 298, "REST / JSON"),
        (700, 410, 430, 468, ""),
        (980, 410, 990, 468, ""),
        (415, 600, 415, 648, ""),
        (985, 600, 985, 648, ""),
        (700, 750, 700, 788, ""),
    ])
    page("图1　系统总体架构", "前后端分离，六层职责清晰，箭头表示调用方向", body, "fig1_architecture")


# ---------------- 图2 模块 ----------------
def fig_modules():
    cols = [
        ("账号与权限", ["登录 / 注册", "JWT 鉴权", "普通用户", "管理员"]),
        ("声音识别", ["音频上传", "单模型识别", "多模型比较", "Top-5 结果"]),
        ("音频分析", ["波形展示", "STFT 频谱", "Log-Mel 频谱", "滑窗分段"]),
        ("记录管理", ["历史列表", "条件查询", "记录详情", "复核 / 删除"]),
        ("系统管理", ["用户列表", "设备管理", "模型状态", "系统信息"]),
    ]
    body = '<div class="box dark" style="left:470px; top:100px; width:460px; height:70px;"><div class="t">MambaBird 鸟类声音智能识别系统 V1.0</div></div>'
    xs = [60, 320, 580, 840, 1100]
    ar = []
    for x, (title, items) in zip(xs, cols):
        body += f'<div class="box blue" style="left:{x}px; top:250px; width:200px; height:64px;"><div class="t">{title}</div></div>'
        for i, it in enumerate(items):
            body += f'<div class="box" style="left:{x}px; top:{350+i*92}px; width:200px; height:64px; font-size:15px;">{it}</div>'
        ar.append((x + 100, 170, x + 100, 248, ""))
        ar.append((x + 100, 314, x + 100, 348, ""))
    body += arrows(ar) + '<svg><line x1="160" y1="170" x2="1200" y2="170" stroke="#5f7a6c" stroke-width="2"/></svg>'
    body += '<div class="lbl" style="left:60px; top:800px;">说明：五个模块相互独立，通过顶部系统与左侧导航组织；权限模块控制其余模块的可见范围。</div>'
    page("图2　系统功能模块", "五大功能模块与子功能", body, "fig2_modules")


# ---------------- 图3 业务 ----------------
def fig_flow():
    steps = [(60, "① 登录", "账号密码 / 注册"), (310, "② 上传音频", "WAV / MP3 / FLAC / OGG"),
             (560, "③ 选择模式", "单模型 / 多模型"), (810, "④ 提交识别", "后端推理"),
             (1060, "⑤ 查看结果", "Top-5 / 分段")]
    body = ""
    ar = []
    for x, t, d in steps:
        body += f'<div class="box" style="left:{x}px; top:150px; width:220px; height:100px;"><div class="t">{t}</div><div class="d">{d}</div></div>'
    for i in range(4):
        ar.append((steps[i][0] + 220, 200, steps[i + 1][0], 200, ""))
    body += '<div class="box orange" style="left:810px; top:330px; width:220px; height:80px;"><div class="t">管理员保存</div><div class="d">比较结果可入库</div></div>'
    ar.append((920, 250, 920, 328, "仅管理员"))
    body += '<div class="box blue" style="left:1060px; top:330px; width:220px; height:80px;"><div class="t">音频特征</div><div class="d">波形 / STFT / Log-Mel</div></div>'
    ar.append((1170, 250, 1170, 328, ""))
    body += '<div class="box" style="left:1060px; top:480px; width:220px; height:80px;"><div class="t">历史记录</div><div class="d">查询 / 详情 / 复核</div></div>'
    ar.append((1170, 410, 1170, 478, ""))
    body += '<div class="box gray" style="left:560px; top:480px; width:470px; height:80px;"><div class="t">数据库</div><div class="d">单模型记录自动保存；比较结果默认不保存</div></div>'
    ar.append((920, 410, 860, 478, ""))
    body += '<div class="box" style="left:60px; top:640px; width:1280px; height:90px; border-color:#b9533f; background:#fdf1ee;"><div class="t" style="color:#b9533f;">异常分支</div><div class="d">格式不支持 / 文件为空 / 模型未加载 / 推理失败 → 明确提示，不写记录</div></div>'
    ar.append((920, 560, 920, 638, ""))
    body += arrows(ar)
    page("图3　系统业务流程", "从登录到结果查看的主流程与分支", body, "fig3_business_flow")


# ---------------- 图4 音频流程 ----------------
def fig_audio():
    left = [(120, "上传音频", "WAV / MP3 / FLAC / OGG"), (260, "解码为单声道", "float32"),
            (400, "重采样 32 kHz", "polyphase"), (540, "滑窗切分", "5 s 窗 / 2.5 s 步长"),
            (680, "逐窗推理", "五模型可选")]
    body = ""
    ar = []
    for y, t, d in left:
        body += f'<div class="box" style="left:70px; top:{y}px; width:300px; height:100px;"><div class="t">{t}</div><div class="d">{d}</div></div>'
    for i in range(4):
        ar.append((220, left[i][0] + 100, 220, left[i + 1][0], ""))
    body += '<div class="box blue" style="left:470px; top:400px; width:300px; height:110px;"><div class="t">模型专属预处理</div><div class="d">Mamba 系：模型内 Log-Mel<br>Perch：原始波形 → ONNX</div></div>'
    ar.append((370, 450, 468, 450, ""))
    body += '<div class="box" style="left:470px; top:560px; width:300px; height:90px;"><div class="t">182 类 softmax</div><div class="d">排序分数，非校准概率</div></div>'
    ar.append((620, 510, 620, 558, ""))
    body += '<div class="box" style="left:880px; top:320px; width:420px; height:100px;"><div class="t">分段结果</div><div class="d">每窗起止时间 + 该窗 Top-5</div></div>'
    body += '<div class="box" style="left:880px; top:460px; width:420px; height:100px;"><div class="t">整段结果</div><div class="d">各窗概率取平均 → Top-5</div></div>'
    body += '<div class="box orange" style="left:880px; top:620px; width:420px; height:100px;"><div class="t">展示与保存</div><div class="d">结果页展示；单模型记录入库</div></div>'
    ar += [(770, 585, 878, 370, ""), (770, 590, 878, 510, ""), (1090, 560, 1090, 618, "")]
    body += arrows(ar)
    page("图4　音频识别处理流程", "从上传到结果输出，五模型共享同一套窗口边界", body, "fig4_audio_pipeline")


# ---------------- 图5 模型结构 ----------------
def fig_models():
    def panel(x, title, steps, color="box"):
        b = f'<div class="box dark" style="left:{x}px; top:110px; width:400px; height:64px;"><div class="t">{title}</div></div>'
        ar = []
        for i, (t, d) in enumerate(steps):
            b += f'<div class="{color}" style="left:{x}px; top:{210+i*112}px; width:400px; height:88px;"><div class="t">{t}</div><div class="d">{d}</div></div>'
            if i:
                ar.append((x + 200, 210 + (i - 1) * 112 + 88, x + 200, 210 + i * 112, ""))
        return b + arrows(ar)

    body = panel(50, "M0 / A42 / B42（Mamba 系）", [
        ("原始波形 5 s", "32 kHz，160,000 点"),
        ("Log-Mel 前端", "128 mel × 时间帧（模型内部）"),
        ("AudioMamba 主干 + 分类头", "A42/B42 另含 LNRF 局部频率残差"),
        ("182 类 softmax", "逐窗输出"),
    ])
    body += panel(500, "Perch-MLP", [
        ("原始波形 5 s", "不经过 Log-Mel"),
        ("Perch 2.0 ONNX 编码器", "输出 1536 维嵌入（CPU）"),
        ("MLP 分类头", "1536 → 512 → 182，LayerNorm + GELU"),
        ("182 类 softmax", "逐窗输出"),
    ])
    body += panel(950, "Mamba + Perch Fusion", [
        ("两路输入", "波形同时送入 A42 与 Perch"),
        ("Mamba 分支（A42）", "128 维 pooled 特征（冻结）"),
        ("Perch 分支", "1536 维嵌入（冻结）"),
        ("投影 + Softmax 门控", "两路各投影到 256 维，样本级加权"),
    ], color="box orange")
    body += '<div class="lbl" style="left:950px; top:680px; width:400px; text-align:center;">注：Fusion 的 Mamba 分支固定为 A42，不使用 B42；融合头输出 182 类。</div>'
    page("图5　五模型结构示意", "三条技术路线的输入、特征与输出", body, "fig5_models")


if __name__ == "__main__":
    fig_arch()
    fig_modules()
    fig_flow()
    fig_audio()
    fig_models()
    for p in sorted(OUT.glob("*.png")):
        print(f"  {p.name:28s} {p.stat().st_size/1024:7.1f} KB")
