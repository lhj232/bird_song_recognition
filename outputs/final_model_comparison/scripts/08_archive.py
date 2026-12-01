# -*- coding: utf-8 -*-
"""最终归档：决策、实验摘要、贡献声明、数据来源、元数据勘误、指标表、检查点清单。"""
import hashlib
import json
from pathlib import Path

import pandas as pd

R = Path(r"D:\Projects\MambaBird")
OUT = R / "outputs" / "final_model_comparison"
ARC = OUT / "final_archive"
FT = R / "outputs/final_test/fa2_randomcrop"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    ARC.mkdir(parents=True, exist_ok=True)
    met = pd.read_csv(OUT / "metrics_comparison.csv")
    inv = pd.read_csv(OUT / "checkpoints_audit.csv")
    idf = pd.read_csv(OUT / "inference_comparison.csv")
    tm = json.loads((FT / "test_metrics.json").read_text(encoding="utf-8"))
    boot = json.loads((FT / "bootstrap_results.json").read_text(encoding="utf-8"))
    deltas = json.loads((FT / "test_deltas.json").read_text(encoding="utf-8"))

    # ---------- final_metrics_table.csv ----------
    rows = []
    for _, r in met.iterrows():
        rows.append({
            "model": r.model, "family": r.family, "eval_set": r.eval_set, "n_records": int(r.n),
            "n_classes_evaluated": int(r.n_classes_eval),
            "accuracy": round(float(r.accuracy), 4),
            "macro_f1_182": round(float(r.f1_macro_182), 4),
            "macro_f1_present": round(float(r.f1_macro_present), 4),
            "macro_auc_present": round(float(r.auc_present), 4),
            "weighted_f1": round(float(r.weighted_f1), 4),
            "cross_entropy": round(float(r.ce), 4),
            "window_aggregation": r.window_agg,
            "source_file": r.source,
            "note": ("" if pd.isna(r.note) else r.note),
        })
    mt = pd.DataFrame(rows).sort_values(["eval_set", "family", "model"])
    mt.to_csv(ARC / "final_metrics_table.csv", index=False, encoding="utf-8-sig")

    # ---------- checkpoint_manifest.csv ----------
    role = {
        "FA2-A42": "对照：HeadCrop 基线（seed42）",
        "FA2-B42": "系统默认部署候选（预注册 seed42）",
        "FA2-B43": "随机裁剪复现（seed43）",
        "FA2-B44": "随机裁剪复现（seed44）",
        "perch_mlp_seed42": "迁移学习对照（Perch 2.0 冻结嵌入 + 自研 MLP 头）",
        "perch_mlp_seed43": "迁移学习对照（复现）",
        "perch_mlp_seed44": "迁移学习对照（复现）",
        "perch_fusion_seed42": "融合对照（未证明稳定增益）",
        "perch_fusion_seed43": "融合对照（复现）",
        "perch_fusion_seed44": "融合对照（复现）",
        "perch_v2_onnx": "第三方预训练编码器（Google Perch 2.0，非本项目原创）",
    }
    params = {"FA2-A42": 507248, "FA2-B42": 507248, "FA2-B43": 507248, "FA2-B44": 507248,
              "perch_mlp_seed42": 883382, "perch_mlp_seed43": 883382, "perch_mlp_seed44": 883382,
              "perch_fusion_seed42": 984872, "perch_fusion_seed43": 984872, "perch_fusion_seed44": 984872,
              "perch_v2_onnx": None}
    cm = []
    for _, r in inv.iterrows():
        cm.append({"model": r.model, "role": role.get(r.model, ""),
                   "path": r.path, "sha256": r.sha256,
                   "size_kb": round(float(r.size_kb), 1), "params": params.get(r.model),
                   "has_test_result": "yes" if r.model.startswith("FA2") else "no"})
    pd.DataFrame(cm).to_csv(ARC / "checkpoint_manifest.csv", index=False, encoding="utf-8-sig")

    # ---------- final_model_decision.md ----------
    D = ["# 最终模型定位与决策", "",
         "生成时间：2026-11-25 ｜ 依据：`final_metrics_table.csv`、`checkpoint_manifest.csv`", "",
         "## 1. 三个定位", "",
         "| 定位 | 模型 | 依据 |", "|---|---|---|",
         "| **自主研究主模型** | **FA2-RandomCrop（B 组，seed42 为代表）** | 端到端自研（Mamba + LNRF），507,248 参数全部自训，无外部预训练；消融链完整；有独立测试成绩 |",
         "| **系统默认部署候选** | **FA2-B42 单模型** | 预注册的 Seed42 基准检查点；单模型测试 Macro-F1(182) 43.81%，5 窗口 9.7 ms（GPU），权重 6.12 MB |",
         "| **高性能迁移学习对照** | **Perch-MLP** | Google Perch 2.0 冻结嵌入 + 本项目设计训练的 MLP 头（883,382 参数）；**无独立测试成绩** |",
         "| **融合对照（保留，不作默认）** | **Mamba+Perch Fusion** | 三种子对 Perch-MLP 无稳定增益（+0.20 ± 0.81 pp） |",
         "", "## 2. 为什么默认是 B42 而不是 B44", "",
         "| 事实 | 说明 |", "|---|---|",
         "| B44 测试 Macro-F1(182) = 44.84%，高于 B42 的 43.81% | 但这是**测试集用后**才观察到的差异 |",
         "| 测试集已于 2026-11-25 使用一次 | 若按测试成绩改选 B44，即构成**基于测试集的模型选择**，会使结论失效 |",
         "| B42 是预注册候选 | 三种子消融预设“seed42 为代表”，选择它不引入测试信息 |",
         "", "> 结论：**默认部署 B42**；B44 的结果如实记录为“复现种子中的较高值”，不据此改选。", "",
         "## 3. 为什么集成不作默认", "",
         f"- 测试集集成 {deltas['ensemble3']['f1_macro_182']*100:.2f}% vs B42 "
         f"{(tm['models']['B42']['five_window']['f1_macro_182'])*100:.2f}%（+"
         f"{(deltas['ensemble3']['f1_macro_182']-tm['models']['B42']['five_window']['f1_macro_182'])*100:.2f} pp）；",
         "- 代价：延迟 ×3（9.7 → 29.9 ms）、权重 ×3、需聚合层改动后端；",
         "- 且增益仅一次测试证据 → 作为**备选方案**记录，不设为默认。", "",
         "## 4. 禁止事项（本归档生效后）", "",
         "1. 不得再用测试集选择模型或调参；",
         "2. 不得把 B44 的最高分描述为“最佳模型”；",
         "3. 不得把集成成绩当作单模型成绩；",
         "4. 不得把 Perch 编码器描述为本项目自研。", ""]
    (ARC / "final_model_decision.md").write_text("\n".join(D) + "\n", encoding="utf-8")

    # ---------- final_experiment_summary.md ----------
    v = lambda m, e, k: met[(met.model == m) & (met.eval_set == e)].iloc[0][k]
    E = ["# 最终实验摘要", "",
         "生成时间：2026-11-25 ｜ 所有数字可从 `final_metrics_table.csv` 对应的原始文件追溯", "",
         "## 1. 随机裁剪（本项目的最后一次模型优化）", "",
         "| 指标 | 验证集（2,444） | 测试集（2,444 / 169 类） |", "|---|---:|---:|",
         f"| A42（固定头部） Macro-F1(182) | {v('FA2-A42(head)','val_clean_2444','f1_macro_182')*100:.2f}% | "
         f"{v('FA2-A42(head)','test_clean_2444','f1_macro_182')*100:.2f}% |",
         f"| B42（随机裁剪） Macro-F1(182) | {v('FA2-B42','val_clean_2444','f1_macro_182')*100:.2f}% | "
         f"{v('FA2-B42','test_clean_2444','f1_macro_182')*100:.2f}% |",
         f"| 增益 | **+{(v('FA2-B42','val_clean_2444','f1_macro_182')-v('FA2-A42(head)','val_clean_2444','f1_macro_182'))*100:.2f} pp** | "
         f"**+{(v('FA2-B42','test_clean_2444','f1_macro_182')-v('FA2-A42(head)','test_clean_2444','f1_macro_182'))*100:.2f} pp** |",
         "", f"- 测试集增益的录音级 Bootstrap 95%CI：**[{deltas['deltas']['B42_minus_A42']['lo']:+.2f}, "
         f"{deltas['deltas']['B42_minus_A42']['hi']:+.2f}]**（跨 0）；",
         "- 三种子验证集平均增益：**+2.82 ± 1.32 pp**，配对 t=3.69，**p=0.066**（n=3，检验效力有限）；",
         "", "**谨慎结论**：随机裁剪在**验证集**上表现出正向收益（三种子一致），",
         "但**独立测试集**上的增益较小（+0.38 pp，CI 跨 0），**尚不能证明稳定的泛化性能提升**。", "",
         "## 2. 各模型最终成绩（按评估集分开）", "",
         "### 2.1 验证集（清洁 2,444 条 / 174 类，5 窗口平均）", "",
         "| 模型 | Acc | Macro-F1(182) | Macro-F1(174) | AUC(174) | wF1 | CE |",
         "|---|---:|---:|---:|---:|---:|---:|"]
    for m in ("FA2-A42(head)", "FA2-B42", "FA2-B43", "FA2-B44", "FA2-B-ensemble(3)",
              "Perch-MLP-s42", "Perch-MLP-s43", "Perch-MLP-s44",
              "Mamba+Perch Fusion-s42", "Mamba+Perch Fusion-s43", "Mamba+Perch Fusion-s44"):
        r = met[(met.model == m) & (met.eval_set == "val_clean_2444")].iloc[0]
        E.append(f"| {m} | {r.accuracy*100:.2f}% | {r.f1_macro_182*100:.2f}% | {r.f1_macro_present*100:.2f}% | "
                 f"{r.auc_present*100:.2f}% | {r.weighted_f1*100:.2f}% | {r.ce:.4f} |")
    E += ["", "### 2.2 测试集（清洁 2,444 条 / **169 类**，5 窗口平均；**仅 FA2 系**）", "",
          "| 模型 | Acc | Macro-F1(182) | Macro-F1(169) | AUC(169) | wF1 | CE |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for m in ("FA2-A42(head)", "FA2-B42", "FA2-B43", "FA2-B44", "FA2-B-ensemble(3)"):
        r = met[(met.model == m) & (met.eval_set == "test_clean_2444")].iloc[0]
        E.append(f"| {m} | {r.accuracy*100:.2f}% | {r.f1_macro_182*100:.2f}% | {r.f1_macro_present*100:.2f}% | "
                 f"{r.auc_present*100:.2f}% | {r.weighted_f1*100:.2f}% | {r.ce:.4f} |")
    E += ["", "| Perch-MLP / Fusion | **未测试** | — | — | — | — | — |", "",
          "> **口径警告**：测试集只出现 169 类，`Macro-F1(182)` 对缺失的 13 类计 0，可与验证集的 182 类口径直接对照；",
          "> `Macro-F1(169)` 只在实际出现的类别上计算，**不能与验证集的 174 类数值互换**。", "",
          "## 3. 成本对照", "",
          "| 模型 | 参数 | 权重 | 单窗口 | 五窗口 | 峰值显存 | 训练成本 |",
          "|---|---:|---:|---:|---:|---:|---|",
          "| FA2-B42 | 507,248 | 6.12 MB | 1.93 ms（GPU） | 9.7 ms | 141.4 MB | 16.7 min（端到端） |",
          "| FA2 集成×3 | 1,521,744 | 18.35 MB | 5.99 ms | 29.9 ms | 145.8 MB | 51.7 min（三次） |",
          "| Perch-MLP | 883,382 | 3.37 MB + ONNX 43.03 MB | 37.8 ms（编码器，CPU）+ 0.16 ms（头，GPU） | ≈190 ms | 未记录 | 8.6 s（缓存特征） |",
          "| Fusion | 984,872 | 1.83 MB + ONNX 43.03 MB | ≈40 ms | ≈200 ms | 未记录 | 9.6 s（缓存特征） |", ""]
    (ARC / "final_experiment_summary.md").write_text("\n".join(E) + "\n", encoding="utf-8")

    # ---------- model_contribution_statement.md ----------
    M = ["# 模型贡献声明（用于软著/结题/论文）", "",
         "生成时间：2026-11-25", "",
         "## 1. 本项目自主研发部分", "",
         "| 组件 | 归属 | 说明 |", "|---|---|---|",
         "| **FA2 声学模型整体** | 本项目 | Mamba 主干（507,248 参数）从零训练，初始化仅用本项目 V2 权重 |",
         "| **LNRF 频率非线性** | 本项目 | 可学习 β/μ/σ 的非线性频率映射，用于改善 LogMel 频率分辨率 |",
         "| **CRN 对齐 / SpecAugment 策略** | 本项目 | 训练-推理 LogMel 统计一致性处理与时间/频率掩蔽增强 |",
         "| **五窗口推理与概率平均** | 本项目 | 0/25/50/75/100% 偏移 + softmax 算术平均 |",
         "| **随机时间裁剪（RandomCrop）** | 本项目 | 训练集随机起点裁剪，三种子消融验证 |",
         "| **Perch-MLP 的 MLP 分类头** | 本项目 | LayerNorm→1536→512→GELU→Dropout0.3→182，883,382 参数 |",
         "| **Fusion 融合头与门控** | 本项目 | 双分支投影 + 样本级 Softmax 门控 + 182 类头（477,624 可训参数） |",
         "| **数据处理与评估管线** | 本项目 | 划分、去重审计、清洁索引、指标与 Bootstrap |", "",
         "## 2. 非本项目原创（必须声明）", "",
         "| 组件 | 来源 | 声明方式 |", "|---|---|---|",
         "| **Perch 2.0 编码器** | Google（`cgeorgiaw/Perch`，ONNX 43.03 MB） | **第三方预训练模型，冻结使用**；本项目只在其输出嵌入上训练分类头 |",
         "| Mamba 实现 | `mamba_ssm` 开源库 | 使用开源实现，未修改核心算子 |",
         "| BirdCLEF2024 数据 | Kaggle / Xeno-Canto | 公开数据集，遵守其许可 |", "",
         "## 3. 表述红线", "",
         "1. **不得**写“Perch 编码器由本项目研发”或“本项目提出 Perch 架构”；",
         "2. 涉及 Perch-MLP 时应写：**“基于 Google Perch 2.0 预训练嵌入的下游迁移学习分类模型，MLP 分类头由本项目设计并训练”**；",
         "3. 涉及 FA2 时应写：**“端到端自研声学模型，无外部预训练权重”**；",
         "4. Fusion 应写：**“探索性融合对照，未证明稳定优于 Perch-MLP”**。", ""]
    (ARC / "model_contribution_statement.md").write_text("\n".join(M) + "\n", encoding="utf-8")

    # ---------- data_provenance_limitations.md ----------
    P = ["# 数据来源与局限性（归档版）", "",
         "生成时间：2026-11-25", "",
         "## 1. 数据来源", "",
         "| 项 | 内容 |", "|---|---|",
         "| 原始音频 | BirdCLEF2024 `train_audio`，24,459 条 OGG，**全部来自 Xeno-Canto** |",
         "| 标签空间 | 182 类 `primary_label` |",
         "| 划分 | `split_metadata(df, 0.8, 0.1, 0.1, 42)` → train 19,567 / val 2,445 / test 2,447 |",
         "| 清洁验证集 | 2,444 条（排除 1 条跨划分重复录音），出现 174 类 |",
         "| 清洁测试集 | 2,444 条（排除 3 条跨划分重复录音），出现 **169 类** |",
         "| 重复审计 | 19 组 XC ID 重复，全部经音频级验证为同一录音转码，且全部标签冲突 |", "",
         "## 2. Perch 预训练数据重叠风险（**准确表述**）", "",
         "> Perch 2.0 的预训练语料与 BirdCLEF2024 在 **Xeno-Canto 数据来源平台**上存在重叠，",
         "> 因此存在**潜在的预训练数据重叠风险**；但**尚未确认**具体测试录音是否进入 Perch 预训练集。", "",
         "| 项 | 状态 |", "|---|---|",
         "| 已证实的逐录音重叠 | **0 条**（在 19 组已审计的 XC ID 中，无一被证实同时出现在 Perch 预训练清单） |",
         "| 是否可能同源近重复 | **可能**——无法排除（Google 未公开训练文件清单） |",
         "| 对指标的影响 | **未量化**；不能断言“指标被系统性抬高”，只能说**存在被抬高的风险** |",
         "| 受影响对象 | Perch-MLP、Fusion 的绝对指标，以及二者与 FA2 的跨模型比较 |",
         "| 不受影响 | FA2 内部消融（M0 vs FA2、HeadCrop vs RandomCrop）——同源同数据 |", "",
         "## 3. 测试集使用限制", "",
         "- 测试集已于 2026-11-25 使用 **一次**（FA2 四模型 + 集成），结果见 `outputs/final_test/fa2_randomcrop/`；",
         "- **不得**再用它做模型选择、超参调整或再训练评估；",
         "- Perch-MLP 与 Fusion **没有**测试成绩；若将来评估，须声明为“第二次使用”。", "",
         "## 4. 其他局限", "",
         "| 项 | 说明 |", "|---|---|",
         "| 单一数据集 | 未做跨数据集外部验证 |",
         "| 验证集非独立 | best epoch 依据验证集选择，验证数字偏乐观 |",
         "| 延迟测量 | batch=1、不含解码；GPU（FA2）与 CPU（Perch 编码器）不可直接横比 |",
         "| 训练时长 | Perch/Fusion 在缓存嵌入上训练（秒级），与 FA2 端到端（分钟级）不可比 |",
         "| 显存 | Perch/Fusion 峰值显存未记录 |", ""]
    (ARC / "data_provenance_limitations.md").write_text("\n".join(P) + "\n", encoding="utf-8")

    # ---------- metadata_corrections.md ----------
    C = ["# 实验元数据勘误", "",
         "生成时间：2026-11-25 ｜ **未修改任何权重、未覆盖原始文件**", "",
         "## 1. 勘误对象", "",
         "| 文件 | 字段 | 原始值（错误） | 核实值（正确） |", "|---|---|---|---|",
         "| `outputs/v6_fa2_randomcrop/runs/V5_FA2_RANDCROP_m0lnrf_s42_*/run_summary.json` | `train_crop` | `head` | **`random`** |",
         "| 同上（s43） | `train_crop` | `head` | **`random`** |",
         "| 同上（s44） | `train_crop` | `head` | **`random`** |",
         "| 三个 run 的 `config_snapshot.yaml` | `data.crop` | `head` | **实际未生效**（数据集类显式传 `crop_mode=\"random\"`，忽略该字段） |", "",
         "## 2. 证据链", "",
         "| # | 证据 | 内容 |", "|---|---|---|",
         "| 1 | 训练脚本 `scripts/v5/train_fa2_randomcrop.py` L231 | "
         "`tr_ds = RandomCropAudioDataset(tr, ..., crop_mode=\"random\")` |",
         "| 2 | 同脚本 L232（验证集） | `va_ds = HeadCropAudioDataset(va, ...)` → **验证集确实固定头部** |",
         "| 3 | 同脚本 L220（划分记录字符串） | `\"train_crop\": \"random\", \"val_crop\": \"head\"` → 与最终 summary 自相矛盾 |",
         "| 4 | 同脚本 L306（最终 summary 字典） | `\"train_crop\": \"head\"` → **硬编码字面量，即错误来源** |",
         "| 5 | 三个训练日志 `logs/train_seed4*.log` | `[划分] ... 原始解码 | 训练随机起点 / 验证固定头部` |",
         "| 6 | `config_snapshot.yaml` | `data.crop: head` —— 该字段被 B 组脚本原样拷贝，但**未被数据集使用** |",
         "| 7 | 行为验证 `preflight.json` | 同一文件连续两次取样：头部裁剪 20/20 相同，随机裁剪 **19/20 不同** |",
         "| 8 | `training_crop_statistics.csv` | 随机起点分布（RNG 回放统计，非逐样本记录） |", "",
         "## 3. 更正原因", "",
         "`run_summary.json` 的 `train_crop` 不是从数据集实例读取，而是脚本末尾 summary 字典中的**静态字面量**（L306），",
         "在派生 B 组脚本时未同步修改；而同一脚本的划分记录（L220）与日志（L5 证据）已正确写为 random。",
         "`config_snapshot.yaml` 中的 `data.crop: head` 同理——它是基础配置的拷贝，B 组通过更换数据集类实现随机裁剪，",
         "没有回写该字段（`RandomCropAudioDataset` 的 `crop_mode` 参数优先，配置字段被忽略）。", "",
         "## 4. 影响评估", "",
         "| 项 | 是否受影响 | 说明 |", "|---|---|---|",
         "| 模型权重 | **否** | 权重只由数据集实例决定，与元数据字段无关 |",
         "| 验证/测试指标 | **否** | 评估脚本独立构造推理管线，不读 `train_crop` |",
         "| 实验结论（随机裁剪有效） | **否** | 证据来自数据集类与日志，不依赖该字段 |",
         "| 复现实验 | **是（需注意）** | 若有人按 `run_summary` 复现，会误用 head 裁剪 |", "",
         "## 5. 处置", "",
         "- **不修改**原始 `run_summary.json`（遵守“不覆盖历史产物”）；",
         "- 以本文件作为**勘误声明**，引用时以 L220 / 日志 / 数据集类为准；",
         "- 后续新实验的 summary 应改为从 `dataset.crop_mode` 读取，而不是写死字面量。", "",
         "## 6. 附带修正：文档表述", "",
         "| 文件 | 原表述 | 改为 |", "|---|---|---|",
         "| `final_model_comparison/data_provenance_and_limitations.md` | “使 Perch 系指标被系统性抬高” | "
         "“存在潜在预训练数据重叠风险，尚未确认具体测试录音是否进入 Perch 预训练集” |",
         "| `final_model_comparison/model_comparison_report.md` | 同上表述 | 同上 |", ""]
    (ARC / "metadata_corrections.md").write_text("\n".join(C) + "\n", encoding="utf-8")
    (OUT / "metadata_corrections.md").write_text("\n".join(C) + "\n", encoding="utf-8")

    # 修正旧文档中的过强表述
    for f in (OUT / "data_provenance_and_limitations.md", OUT / "model_comparison_report.md"):
        t = f.read_text(encoding="utf-8")
        t = t.replace("使 Perch 系指标被系统性抬高；",
                      "存在**潜在的预训练数据重叠风险**，但**尚未确认**具体测试录音是否进入 Perch 预训练集；")
        t = t.replace("后果：验证/测试集里可能有**训练时见过的录音或同源录音**，使 Perch 系指标被系统性抬高；",
                      "后果：验证/测试集里可能有**训练时见过的录音或同源录音**；"
                      "这只构成**潜在重叠风险**，尚未确认具体录音是否进入 Perch 预训练集；")
        f.write_text(t, encoding="utf-8")

    files = sorted(p for p in ARC.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt")
    (ARC / "SHA256SUMS.txt").write_text(
        "\n".join(f"{sha(f)}  {f.relative_to(ARC).as_posix()}" for f in files) + "\n", encoding="utf-8")
    print(f"归档完成：{len(files)} 文件")


if __name__ == "__main__":
    main()
