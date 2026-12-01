# -*- coding: utf-8 -*-
"""生成用户手册的 4 张设计图（中文，matplotlib）。"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

OUT = Path(r"D:\Projects\MambaBird\outputs\final_research\user_manual_v1.0\figures")
OUT.mkdir(parents=True, exist_ok=True)

C_BLUE = "#2f6f9f"
C_GREEN = "#2f8062"
C_ORANGE = "#c97a2b"
C_GRAY = "#6b7c74"
C_LIGHT = "#eef4f1"


def box(ax, x, y, w, h, text, fc=C_LIGHT, ec=C_GREEN, fs=11, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                linewidth=1.4, edgecolor=ec, facecolor=fc))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            color="#22332b", fontweight="bold" if bold else "normal", wrap=True)


def arrow(ax, p1, p2, color=C_GRAY, style="-|>", lw=1.4):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=14,
                                 linewidth=lw, color=color, shrinkA=2, shrinkB=2))


def fig_arch():
    fig, ax = plt.subplots(figsize=(11, 6.4))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.5, 0.965, "图1  MambaBird V1.0 系统总体架构", ha="center", fontsize=15, fontweight="bold")

    # 用户层
    box(ax, 0.06, 0.80, 0.30, 0.11, "浏览器用户\n（普通用户 / 管理员）", fc="#e8f3ec", bold=True)
    # 表现层
    box(ax, 0.42, 0.78, 0.52, 0.15, "前端表现层  Vue 3 + TypeScript + Vite + Element Plus\n"
                                   "登录 / 数据概览 / 声音识别 / 识别记录 / 鸟类科普 / 管理页", fc="#eaf1f7", ec=C_BLUE)
    arrow(ax, (0.36, 0.855), (0.42, 0.855))
    ax.text(0.39, 0.875, "HTTP", fontsize=9, color=C_GRAY, ha="center")

    # 接口层
    box(ax, 0.42, 0.58, 0.52, 0.13, "后端接口层  FastAPI + Uvicorn\n"
                                   "认证 / 识别 / 音频分析 / 历史 / 物种 / 统计 / 设备 / 系统信息", fc="#f7f2e8", ec=C_ORANGE)
    arrow(ax, (0.68, 0.78), (0.68, 0.71))
    ax.text(0.70, 0.745, "REST / JSON", fontsize=9, color=C_GRAY)

    # 服务层
    box(ax, 0.06, 0.36, 0.40, 0.16, "模型服务层\nModelService + 适配器（Adapter）\n"
                                    "MambaAdapter / PerchMLPAdapter / FusionAdapter\n懒加载 · ONNX Session 复用 · 失败隔离", fc="#eef4f1")
    box(ax, 0.54, 0.36, 0.40, 0.16, "业务服务层\n音频服务（解码/重采样/分析）\n历史与权限服务 · 数据库访问（SQLAlchemy async）", fc="#eef4f1")
    arrow(ax, (0.68, 0.58), (0.68, 0.52))
    arrow(ax, (0.28, 0.58), (0.28, 0.52))

    # 模型层
    box(ax, 0.06, 0.14, 0.88, 0.15,
        "模型层（五个冻结模型，推理模式、无训练增强）\n"
        "M0-SpecAug ｜ FA2-HeadCrop A42 ｜ FA2-RandomCrop B42（默认） ｜ Perch-MLP（ONNX 1536-d） ｜ Fusion（A42 + Perch 门控融合）",
        fc="#e8f3ec", bold=True)
    arrow(ax, (0.26, 0.36), (0.26, 0.29))
    arrow(ax, (0.74, 0.36), (0.74, 0.29))

    # 数据层
    box(ax, 0.06, 0.02, 0.88, 0.08, "数据层：PostgreSQL（用户 / 识别记录 / 分窗结果 / 设备 / 物种） ｜  文件存储（上传音频）  ｜  模型权重与 ONNX 文件",
        fc="#f5f7f6", ec=C_GRAY, fs=9.5)
    arrow(ax, (0.74, 0.14), (0.74, 0.10))
    fig.tight_layout()
    fig.savefig(OUT / "fig1_architecture.png", dpi=200, facecolor="white")
    plt.close(fig)


def fig_modules():
    fig, ax = plt.subplots(figsize=(11, 6.2))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.5, 0.96, "图2  系统功能模块", ha="center", fontsize=15, fontweight="bold")
    box(ax, 0.36, 0.83, 0.28, 0.08, "MambaBird 鸟类声音智能识别系统 V1.0", fc="#e8f3ec", bold=True, fs=12)

    groups = [
        (0.03, "账号与权限", ["登录 / 注册", "普通用户", "管理员", "JWT 鉴权"]),
        (0.21, "声音识别", ["音频上传", "单模型识别", "多模型比较", "Top-5 结果"]),
        (0.39, "音频分析", ["波形展示", "Log-Mel 频谱", "滑窗分段", "分段 Top-5"]),
        (0.57, "记录管理", ["历史列表", "条件查询", "记录详情", "声学分析"]),
        (0.75, "系统管理", ["用户管理", "设备管理", "模型状态", "系统信息"]),
    ]
    for x, title, items in groups:
        box(ax, x, 0.62, 0.19, 0.09, title, fc="#eaf1f7", ec=C_BLUE, bold=True)
        arrow(ax, (0.5, 0.83), (x + 0.095, 0.71), color="#9fb3a8")
        for i, it in enumerate(items):
            box(ax, x, 0.47 - i * 0.095, 0.19, 0.075, it, fs=9.5)
        arrow(ax, (x + 0.095, 0.62), (x + 0.095, 0.545), color="#9fb3a8", lw=1.0)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_modules.png", dpi=200, facecolor="white")
    plt.close(fig)


def fig_flow():
    fig, ax = plt.subplots(figsize=(11, 6.4))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.5, 0.965, "图3  系统业务流程", ha="center", fontsize=15, fontweight="bold")
    steps = [
        (0.04, 0.80, "打开系统\n登录"),
        (0.22, 0.80, "进入声音识别\n上传音频"),
        (0.40, 0.80, "选择模式\n单模型 / 多模型"),
        (0.58, 0.80, "提交识别\n后端推理"),
        (0.76, 0.80, "查看结果\nTop-5 / 分段"),
    ]
    for i, (x, y, t) in enumerate(steps):
        box(ax, x, y, 0.155, 0.11, t, bold=True)
        if i < len(steps) - 1:
            arrow(ax, (x + 0.155, y + 0.055), (steps[i + 1][0], y + 0.055))

    # 下分支
    box(ax, 0.58, 0.55, 0.155, 0.09, "管理员保存\n比较结果", fc="#f7f2e8", ec=C_ORANGE, fs=10)
    arrow(ax, (0.655, 0.80), (0.655, 0.64))
    ax.text(0.66, 0.72, "仅管理员", fontsize=9, color=C_ORANGE)

    box(ax, 0.76, 0.55, 0.155, 0.09, "查看音频特征\n波形 / 频谱", fc="#eaf1f7", ec=C_BLUE, fs=10)
    arrow(ax, (0.84, 0.80), (0.84, 0.64))

    box(ax, 0.76, 0.34, 0.155, 0.09, "历史记录\n查询 / 详情", fc="#eef4f1", fs=10)
    arrow(ax, (0.84, 0.55), (0.84, 0.43))

    box(ax, 0.40, 0.34, 0.30, 0.10, "数据库：单模型记录自动保存\n（比较结果默认不保存）", fc="#f5f7f6", ec=C_GRAY, fs=10)
    arrow(ax, (0.58, 0.595), (0.55, 0.44), color=C_GRAY)

    box(ax, 0.04, 0.10, 0.90, 0.10,
        "异常分支：格式不支持 / 文件为空 / 模型未加载 / 推理失败 → 返回明确错误提示，不写入记录",
        fc="#fdf1ee", ec="#b9533f", fs=10)
    arrow(ax, (0.655, 0.55), (0.655, 0.20), color="#b9533f", style="-|>")
    fig.tight_layout()
    fig.savefig(OUT / "fig3_business_flow.png", dpi=200, facecolor="white")
    plt.close(fig)


def fig_audio():
    fig, ax = plt.subplots(figsize=(11, 6.6))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.5, 0.965, "图4  音频识别处理流程", ha="center", fontsize=15, fontweight="bold")
    left = [
        ("上传音频\nWAV / MP3 / FLAC / OGG", 0.82),
        ("解码为单声道\n float32", 0.66),
        ("重采样至 32 kHz\n（polyphase）", 0.50),
        ("滑窗切分\n5 s 窗 / 2.5 s 步长", 0.34),
        ("逐窗推理", 0.18),
    ]
    for t, y in left:
        box(ax, 0.05, y, 0.28, 0.10, t, fs=10.5)
    for i in range(len(left) - 1):
        arrow(ax, (0.19, left[i][1]), (0.19, left[i + 1][1] + 0.10))

    box(ax, 0.40, 0.34, 0.26, 0.10, "模型专属预处理\nMamba: Log-Mel\nPerch: 原始波形→ONNX", fc="#eaf1f7", ec=C_BLUE, fs=10)
    arrow(ax, (0.33, 0.39), (0.40, 0.39))
    box(ax, 0.40, 0.18, 0.26, 0.10, "182 类 softmax\n（排序分数）", fc="#eef4f1", fs=10)
    arrow(ax, (0.53, 0.34), (0.53, 0.28))
    box(ax, 0.73, 0.18, 0.23, 0.10, "整段结果\n各窗概率平均 → Top-5", fc="#e8f3ec", bold=True, fs=10)
    arrow(ax, (0.66, 0.23), (0.73, 0.23))
    box(ax, 0.73, 0.34, 0.23, 0.10, "分段结果\n每窗起止时间 + Top-5", fc="#f7f2e8", ec=C_ORANGE, fs=10)
    arrow(ax, (0.66, 0.20), (0.73, 0.37))
    box(ax, 0.73, 0.50, 0.23, 0.10, "展示与保存\n（单模型入库）", fc="#f5f7f6", ec=C_GRAY, fs=10)
    arrow(ax, (0.845, 0.44), (0.845, 0.50))
    fig.tight_layout()
    fig.savefig(OUT / "fig4_audio_pipeline.png", dpi=200, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    fig_arch()
    fig_modules()
    fig_flow()
    fig_audio()
    for p in sorted(OUT.glob("*.png")):
        print(f"  {p.name:28s} {p.stat().st_size/1024:7.1f} KB")
