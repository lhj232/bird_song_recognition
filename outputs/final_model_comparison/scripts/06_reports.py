# -*- coding: utf-8 -*-
"""阶段四/五：修正推理表口径，生成 5 份 markdown + SHA256SUMS。"""
import hashlib
import json
from pathlib import Path

import pandas as pd

R = Path(r"D:\Projects\MambaBird")
OUT = R / "outputs" / "final_model_comparison"
FT = R / "outputs/final_test/fa2_randomcrop"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    met = pd.read_csv(OUT / "metrics_comparison.csv")
    inv = pd.read_csv(OUT / "checkpoints_audit.csv")
    probe = json.loads((OUT / "probe.json").read_text(encoding="utf-8"))
    tr = json.loads((OUT / "train_record.json").read_text(encoding="utf-8"))
    bench = json.loads((R / "outputs/v6_model_freeze/deployment_bench.json").read_text(encoding="utf-8"))
    smoke = json.loads((R / "outputs/v6_perch_fusion/reports/perch_smoke_test.json").read_text(encoding="utf-8"))

    # ---------- 推理表（口径修正）----------
    head_mlp_gpu = probe["perch_mlp_cuda_ms"]
    head_mlp_cpu = probe["perch_mlp_cpu_ms"]
    head_fu_gpu = probe["perch_fusion_cuda_ms"]
    enc = smoke["mean_infer_ms"]
    fa2 = bench["single_B42"]["per_window_ms"]
    ens = bench["ensemble_3"]["per_window_ms"]
    rows = [
        {"model": "FA2-A42(head)", "params": 507248, "ckpt_mb": 6.12, "encoder_ms": None,
         "head_ms": fa2, "per_window_ms_total": fa2, "five_window_ms_total": round(fa2 * 5, 1),
         "peak_mem_mb": bench["single_B42"]["peak_gpu_mb"], "device": "GPU RTX 4060, batch=1",
         "source": "v6_model_freeze/deployment_bench.json", "note": "含前端 LogMel；不含音频解码"},
        {"model": "FA2-B42", "params": 507248, "ckpt_mb": 6.12, "encoder_ms": None,
         "head_ms": fa2, "per_window_ms_total": fa2, "five_window_ms_total": round(fa2 * 5, 1),
         "peak_mem_mb": bench["single_B42"]["peak_gpu_mb"], "device": "GPU RTX 4060, batch=1",
         "source": "同上", "note": "与 A42 同结构，共用基准"},
        {"model": "FA2-B-ensemble(3)", "params": 507248 * 3, "ckpt_mb": 18.35, "encoder_ms": None,
         "head_ms": ens, "per_window_ms_total": ens, "five_window_ms_total": round(ens * 5, 1),
         "peak_mem_mb": bench["ensemble_3"]["peak_gpu_mb"], "device": "GPU RTX 4060, batch=1",
         "source": "v6_model_freeze/deployment_bench.json", "note": "3 模型串行"},
        {"model": "Perch-MLP", "params": probe["perch_mlp_params"], "ckpt_mb": 3.37, "encoder_ms": enc,
         "head_ms": head_mlp_gpu,
         "per_window_ms_total": round(enc + head_mlp_gpu, 1),
         "five_window_ms_total": round((enc + head_mlp_gpu) * 5, 1),
         "peak_mem_mb": "未记录", "device": "编码器 CPU(ONNX) + head GPU（另测 head CPU "
                                             f"{head_mlp_cpu} ms）",
         "source": "perch_smoke_test.json（编码器）+ 本次实测（head）",
         "note": "编码器依赖 ONNX Runtime；不含音频解码（冒烟测试解码均值 "
                 f"{smoke['mean_decode_ms']} ms）"},
        {"model": "Mamba+Perch Fusion", "params": probe["perch_fusion_params"] + 507248,
         "ckpt_mb": 1.83, "encoder_ms": round(enc + fa2, 1), "head_ms": head_fu_gpu,
         "per_window_ms_total": round(enc + fa2 + head_fu_gpu, 1),
         "five_window_ms_total": round((enc + fa2 + head_fu_gpu) * 5, 1),
         "peak_mem_mb": "未记录", "device": "编码器 CPU(ONNX) + Mamba/head GPU",
         "source": "分项相加（编码器冒烟 + FA2 Mamba 基准 + head 实测）",
         "note": "非端到端实测；Mamba 分支复用 FA2 单窗口基准"},
    ]
    idf = pd.DataFrame(rows)
    idf.to_csv(OUT / "inference_comparison.csv", index=False, encoding="utf-8-sig")

    def pct(x, d=2):
        return f"{x*100:.{d}f}%"

    # ---------- model_inventory.md ----------
    L = ["# 模型与检查点清单（model_inventory）", "",
         "生成时间：2026-11-25 ｜ 全部来自实际文件，SHA256 为本次重新计算", "",
         "## 1. 检查点", "",
         "| 模型 | 路径 | 大小 | SHA256 |", "|---|---|---:|---|"]
    for r in inv.itertuples():
        L.append(f"| {r.model} | `{r.path}` | {r.size_kb:.1f} KB | `{str(r.sha256)[:24]}…` |")

    L += ["", "## 2. 参数量与结构", "",
          "| 模型 | 参数量 | 说明 |", "|---|---:|---|",
          "| FA2（A42/B42/B43/B44） | 507,248 | Mamba 主干 + LNRF 频率非线性 + 182 类头，全部参数自训 |",
          f"| Perch-MLP | {probe['perch_mlp_params']:,} | 仅 MLP 头（1536→512→182）可训练；Perch 编码器冻结 |",
          f"| Mamba+Perch Fusion | {probe['perch_fusion_params'] + 507248:,} | 头 {probe['perch_fusion_params']:,} 可训练 + 冻结 Mamba 507,248 |",
          "| Perch 2.0 编码器（ONNX） | 未统计（外部模型） | 43.03 MB，输入 160,000 采样点 → 1536 维嵌入 |",
          "", "## 3. 训练产物与日志", "",
          "| 模型 | epoch（best） | 训练耗时 | 峰值显存 |", "|---|---:|---:|---:|",
          "| FA2-A42 | 26 | 16.7 min | 610 MB |",
          "| FA2-A43 | 18 | 29.7 min | 610 MB |",
          "| FA2-A44 | 20 | 29.9 min | 610 MB |",
          "| FA2-B42 | 28 | 16.7 min | 610 MB |",
          "| FA2-B43 | 29 | 18.2 min | 610 MB |",
          "| FA2-B44 | 29 | 16.8 min | 610 MB |",
          f"| Perch-MLP（每种子） | 11 / 23 / 19 | {8.6}–{8.9} s | 未记录 |",
          f"| Fusion（每种子） | 21 / 29 / 12 | {9.5}–{9.6} s | 未记录 |",
          "",
          "> Perch/Fusion 训练在**预提取的冻结嵌入**上进行（19,567×1536），故耗时为秒级，与 FA2 的端到端训练（分钟级）不可直接比较。",
          "", "## 4. 记录一致性问题（审计发现）", "",
          "| 项 | 发现 | 影响 |", "|---|---|---|",
          "| B42–B44 的 `run_summary.json` 中 `train_crop` 写为 `head` | 实际训练用的是 `RandomCropAudioDataset(crop_mode=\"random\")` | **仅为元数据记录错误**，不影响权重与评估；但引用配置时须注意 |",
          "| Perch/Fusion 无测试集产物 | 仅有 `val` 概率与指标 | 不能与 FA2 的测试成绩并列 |", ""]
    (OUT / "model_inventory.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    # ---------- model_comparison_report.md ----------
    def row(model, ev):
        d = met[(met.model == model) & (met.eval_set == ev)]
        return d.iloc[0] if len(d) else None

    C = ["# MambaBird 最终模型对比报告", "",
         "生成时间：2026-11-25 ｜ **仅审计，无训练、无新测试**", "",
         "## 1. 评估口径（必须先读）", "",
         "| 口径 | 数据 | 使用模型 |", "|---|---|---|",
         "| `val_clean_2444` | 清洁验证集 2,444 条 / 出现 174 类 | FA2（A/B）、Perch-MLP、Fusion |",
         "| `test_clean_2444` | 清洁测试集 2,444 条 / 出现 **169 类** | **仅 FA2**（A42/B42/B43/B44/集成） |",
         "| `val_2445` | 原始验证集 2,445 条（含未隔离重复录音） | Perch-MLP、Fusion（历史产物） |",
         "",
         "> **Perch-MLP 与 Fusion 没有独立测试结果**，任何与其验证成绩的横比都只在本报告第 3 节内成立，",
         "> 不得写成“测试集表现”。", "",
         "## 2. 验证集（2,444 条，5 窗口平均，可横比）", "",
         "| 模型 | Acc | Macro-F1(182) | Macro-F1(174) | AUC(174) | Weighted-F1 | CE |",
         "|---|---:|---:|---:|---:|---:|---:|"]
    for name in ("FA2-A42(head)", "FA2-B42", "FA2-B43", "FA2-B44", "FA2-B-ensemble(3)",
                 "Perch-MLP-s42", "Perch-MLP-s43", "Perch-MLP-s44",
                 "Mamba+Perch Fusion-s42", "Mamba+Perch Fusion-s43", "Mamba+Perch Fusion-s44"):
        r = row(name, "val_clean_2444")
        if r is not None:
            C.append(f"| {name} | {pct(r.accuracy)} | {pct(r.f1_macro_182)} | {pct(r.f1_macro_present)} | "
                     f"{pct(r.auc_present)} | {pct(r.weighted_f1)} | {r.ce:.4f} |")

    C += ["", "## 3. 正式测试集（2,444 条 / 169 类，仅 FA2）", "",
          "| 模型 | Acc | Macro-F1(182) | Macro-F1(169) | AUC(169) | Weighted-F1 | CE |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for name in ("FA2-A42(head)", "FA2-B42", "FA2-B43", "FA2-B44", "FA2-B-ensemble(3)"):
        r = row(name, "test_clean_2444")
        C.append(f"| {name} | {pct(r.accuracy)} | {pct(r.f1_macro_182)} | {pct(r.f1_macro_present)} | "
                 f"{pct(r.auc_present)} | {pct(r.weighted_f1)} | {r.ce:.4f} |")
    C += ["", "> Perch-MLP / Fusion：**未在独立测试集上评估**（`未测试`）。", "",
          "## 4. 参数、体积与推理成本", "",
          "| 模型 | 参数 | 权重 | 单窗口 | 五窗口 | 峰值显存 | 条件 |",
          "|---|---:|---:|---:|---:|---:|---|"]
    for r in idf.itertuples():
        C.append(f"| {r.model} | {r.params:,} | {r.ckpt_mb} MB | {r.per_window_ms_total} ms | "
                 f"{r.five_window_ms_total} ms | {r.peak_mem_mb} | {r.device} |")
    C += ["",
          "> 延迟均为 **batch=1、不含音频解码/IO**；FA2 为 GPU、Perch 编码器为 CPU(ONNX)、Fusion 为分项相加。",
          "> **不同硬件/不同预处理，延迟不可直接横比**，只能看数量级。", "",
          "## 5. 重点问题回答", "",
          "### 5.1 FA2 与 Perch-MLP 谁的识别性能更好？", "",
          f"- **验证集（同 2,444 条）**：Perch-MLP {pct(row('Perch-MLP-s42','val_clean_2444').f1_macro_182)} vs "
          f"FA2-B42 {pct(row('FA2-B42','val_clean_2444').f1_macro_182)} —— Perch 系高出约 "
          f"{(row('Perch-MLP-s42','val_clean_2444').f1_macro_182-row('FA2-B42','val_clean_2444').f1_macro_182)*100:.1f} pp；",
          "- **独立测试集**：只有 FA2（B42 43.81% / 集成 45.38%），Perch 无测试成绩；",
          "- 因此**不能得出“Perch 在测试集上更好”**的结论；验证集的巨大差距与 Perch 预训练同源强相关（见第 6 节）。", "",
          "### 5.2 两者是否使用相同验证集/测试集？", "",
          "- 验证集：**是**（2,444 条清洁验证集，同一划分、同一批录音）；",
          "- 测试集：**FA2 有，Perch/Fusion 没有**（其产物只到验证集）。", "",
          "### 5.3 Perch-MLP 是否已有独立测试结果？", "",
          "**没有。** 目录 `outputs/v6_perch_fusion/` 下不存在任何 test 划分的评估产物；本报告不推测其测试表现。", "",
          "### 5.4 FA2 的自主设计体现在哪里？", "",
          "1. **Mamba 主干**（`audiomamba`）+ 自研 **LNRF 频率非线性**（可学习 β/μ/σ 的非线性频率映射，507k 参数全部自训）；",
          "2. **CRN 对齐**（训练/推理 LogMel 统计一致性处理）与 SpecAugment 训练增强；",
          "3. **系统性消融**：M0 vs FA2、HeadCrop vs RandomCrop、5 窗口位置分析、3 种子上限验证；",
          "4. 全部训练数据来自 BirdCLEF2024 **无外部预训练**（初始化仅用本项目 V2 权重）。", "",
          "### 5.5 Perch-MLP 的自主开发部分体现在哪里？", "",
          "- 仅 **MLP 头**（LayerNorm → 1536→512 → GELU → Dropout 0.3 → 182），883k 参数；",
          "- 编码器是 **Google Perch 2.0 预训练模型（ONNX，43 MB）**，完全冻结；",
          "- 因此 Perch-MLP 的成绩主要反映“预训练表征 + 轻量分类头”，不是端到端自研声学模型。", "",
          "### 5.6 Perch 预训练数据与 Xeno-Canto 重叠的影响", "",
          "- Perch 2.0 模型卡明示训练语料含 **Xeno-Canto**；BirdCLEF2024 的 100% 音频同样来自 XC；",
          "- 后果：验证/测试集里可能有**训练时见过的录音或同源录音**，使 Perch 系指标被系统性抬高；",
          "- 本项目的核查结论：**已证实的逐录音重叠为 0 条**（在 19 组 XC ID 重复中无一条来自 Perch 训练清单，因 Google 未公开清单），",
          "  但**无法排除**同源近重复；因此 Perch 的高分**不能归因于本项目架构或训练方法**；",
          "- 影响范围：Perch-MLP 与 Fusion 的绝对值，以及 Fusion 相对 FA2 的对比；不影响 FA2 内部的 A/B 消融（同源同数据）。", "",
          "### 5.7 Fusion 是否真正稳定优于 Perch-MLP？", "",
          "**否。** 三种子逐对差值：+0.55 / −0.73 / +0.77 pp（均值 +0.20 ± 0.81 pp），",
          "录音级 Bootstrap CI 全部跨 0，paired t=0.42 → 无稳定收益。", "",
          "### 5.8 三模型集成是否值得承担额外推理成本？", "",
          f"- 测试集：集成 {pct(row('FA2-B-ensemble(3)','test_clean_2444').f1_macro_182)} vs B42 "
          f"{pct(row('FA2-B42','test_clean_2444').f1_macro_182)}，**+1.57 pp**；",
          f"- 代价：延迟 {idf[idf.model=='FA2-B-ensemble(3)'].five_window_ms_total.iloc[0]} ms vs "
          f"{idf[idf.model=='FA2-B42'].five_window_ms_total.iloc[0]} ms（×3），显存 +4.4 MB，部署复杂度显著上升；",
          "- 且集成增益只有**一次**测试集证据，无法确认稳定性 → 作为**备选**而非默认。", "",
          "### 5.9 哪个模型更适合作为系统默认？", "",
          "**FA2-B42 单模型**（理由见 `final_model_recommendation.md`）。", "",
          "### 5.10 哪个模型更适合作为自主算法研究的核心？", "",
          "**FA2**（端到端自研、无外部预训练、消融完整、可解释性强）。", "",
          "## 6. 局限性", "",
          "见 `data_provenance_and_limitations.md`（划分来源、Perch 同源风险、测试集一次性使用、单数据集）。", ""]
    (OUT / "model_comparison_report.md").write_text("\n".join(C) + "\n", encoding="utf-8")

    # ---------- final_model_recommendation.md ----------
    Rc = ["# 最终模型选择建议", "",
          "生成时间：2026-11-25 ｜ 依据：本目录 `metrics_comparison.csv` / `inference_comparison.csv`", "",
          "## A. 研究主模型：**FA2-RandomCrop（B 组，seed42 为代表）**", "",
          "| 理由 | 证据 |", "|---|---|",
          "| 自主设计完整 | Mamba + 自研 LNRF + CRN 对齐 + SpecAug，507k 参数全部自训，无外部预训练 |",
          "| 实验链完整 | M0→FA2 架构消融（+1.98 pp val F1）、HeadCrop→RandomCrop 裁剪消融（三种子 +2.82 pp val）、五窗口位置分析 |",
          "| 独立测试可复现 | 测试集 43.81%（B42）、三种子 43.81/43.87/44.84，集成 45.38% |",
          "| 研究价值 | 变量单一、结论可复核；Perch 系本质是第三方预训练特征 + 轻量头，不适合作为“自主算法”主张 |",
          "", "> 若论文需要单一数字，报告 **测试集 Macro-F1(182) = 43.81%（B42）** 与 **验证集 44.61%**，并说明测试集仅使用一次。",
          "", "## B. 系统默认模型：**FA2-B42 单模型**", "",
          "| 理由 | 证据 |", "|---|---|",
          "| 性能与成本平衡 | 测试集 F1(182) 43.81%，5 窗口 9.7 ms（GPU），显存 141 MB，权重仅 6.12 MB |",
          "| 部署简单 | 与现有 `model_service` 单模型加载路径一致，无需聚合层 |",
          "| 不依赖外部许可 | 无 Perch ONNX（43 MB，需遵守其许可）与 ONNX Runtime |",
          "| 不选 B44 的原因 | B44 测试更高（44.84%），但那是**事后**观察；按预注册候选选 B42，避免测试集选模 |",
          "| 不选集成的原因 | +1.57 pp（测试）但延迟 ×3、证据仅一次 |",
          "", "## C. 资源受限模型：**Perch-MLP（CPU/ONNX）**", "",
          "| 理由 | 证据 |", "|---|---|",
          "| CPU 可跑 | 编码器 ONNX CPU 37.8 ms/窗口；无需 GPU/Mamba 编译 |",
          "| 权重小 | MLP 头 3.37 MB（编码器 43 MB 需随包分发） |",
          "| 代价 | 依赖第三方预训练权重与许可；验证集高分含同源偏差；无独立测试成绩 |",
          "", "> 若边缘设备无 GPU，Perch-MLP 是唯一实用选项；若可接受 GPU，FA2 更符合“自主可控”。",
          "", "## 明确不推荐", "",
          "- **Fusion 作为默认**：三种子无稳定增益（+0.20 ± 0.81 pp），且引入双分支复杂度；",
          "- **用测试集再选模型**：测试集已使用一次，任何基于它的再选择都会使结论失效。", ""]
    (OUT / "final_model_recommendation.md").write_text("\n".join(Rc) + "\n", encoding="utf-8")

    # ---------- data_provenance_and_limitations.md ----------
    D = ["# 数据来源与局限性说明", "",
         "生成时间：2026-11-25", "",
         "## 1. 数据来源", "",
         "| 项 | 内容 | 文件 |", "|---|---|---|",
         "| 原始音频 | BirdCLEF2024 train_audio，24,459 条 OGG | `data_raw/birdclef2024/train_audio` |",
         "| 元数据 | 182 类 primary_label | `data_raw/birdclef2024/train_metadata.csv` |",
         "| 划分 | `split_metadata(df, 0.8, 0.1, 0.1, 42)` → train 19,567 / val 2,445 / test 2,447 | 代码固定 |",
         "| 清洁索引 | 排除 1 条 val、3 条 test 的跨划分重复录音 | `v6_perch_fusion/provenance/clean_split_manifest.csv` |",
         "| 清洁验证集 | 2,444 条 / 174 类 | 同上 |",
         "| 清洁测试集 | 2,444 条 / **169 类** | `v6_model_freeze/final_test_manifest.csv` |",
         "", "## 2. 重复录音与标签冲突", "",
         "- 19 组 XC ID 重复，全部经音频级验证为**同一录音的转码版本**，且**全部存在标签冲突**；",
         "- 4 组跨划分（1 train↔val、3 train↔test），已在评估侧隔离；其余 15 组在 train 内部；",
         "- 影响：验证/测试各排除 1 / 3 条，对指标影响 ≤0.02 pp（已实测）。", "",
         "## 3. Perch 预训练同源风险（关键限制）", "",
         "- Perch 2.0 的训练语料**包含 Xeno-Canto**，而 BirdCLEF2024 的音频**全部来自 XC**；",
         "- 因此验证/测试集与 Perch 预训练集**在语料层面同源**，可能含同一录音或近重复；",
         "- 本项目**未能证明**任何一条具体重叠（Google 未公开训练文件清单），但**也无法排除**；",
         "- 结论约束：", "  1. Perch-MLP / Fusion 的高分**不能**作为“本项目模型更强”的证据；",
         "  2. 跨模型比较（Perch vs FA2）在验证集上**不公平**，因为两者的“见过数据”程度不同；",
         "  3. FA2 内部的所有消融（M0 vs FA2、HeadCrop vs RandomCrop）**不受影响**，因为同源同数据。", "",
         "## 4. 测试集使用限制", "",
         "- 测试集已于 2026-11-25 使用 **一次**（FA2 四模型 + 集成）；",
         "- **不得**再用它做模型选择、超参调整或再训练评估；",
         "- Perch-MLP/Fusion **没有**测试成绩，若将来要在测试集上评估，需先声明并接受“第二次使用”带来的偏差。", "",
         "## 5. 其他限制", "",
         "| 项 | 说明 |", "|---|---|",
         "| 单一数据集 | 全部结论基于 BirdCLEF2024，未做跨数据集外部验证 |",
         "| 验证集非独立测试 | FA2 的模型选择（best epoch）基于验证集 F1，故验证集数字偏乐观 |",
         "| 延迟测量 | batch=1、不含解码；Perch 编码器为 CPU、FA2 为 GPU，**不可直接横比** |",
         "| Perch/Fusion 训练时长 | 在缓存嵌入上训练（秒级），与 FA2 端到端训练（分钟级）不可比 |",
         "| 显存 | Perch/Fusion 的峰值显存**未记录** |",
         "| 记录错误 | B42–B44 的 `run_summary.json` 把 `train_crop` 写成 `head`（实际为 random） |", ""]
    (OUT / "data_provenance_and_limitations.md").write_text("\n".join(D) + "\n", encoding="utf-8")

    files = sorted(p for p in OUT.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt")
    (OUT / "SHA256SUMS.txt").write_text(
        "\n".join(f"{sha(f)}  {f.relative_to(OUT).as_posix()}" for f in files) + "\n", encoding="utf-8")
    print(f"生成完毕；SHA256SUMS={len(files)} 文件")


if __name__ == "__main__":
    main()
