# -*- coding: utf-8 -*-
"""生成 final_project_archive 的 6 份交付物。"""
import hashlib
import json
from pathlib import Path

import pandas as pd

R = Path(r"D:\Projects\MambaBird")
OUT = R / "outputs" / "final_project_archive"
OUT.mkdir(parents=True, exist_ok=True)


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    claims = pd.read_csv(OUT / "_claim_checks.csv").rename(columns={"pass": "ok"})
    inv = pd.read_csv(R / "outputs/v6_model_freeze/model_freeze_manifest.csv")
    tm = json.loads((R / "outputs/final_test/fa2_randomcrop/test_metrics.json").read_text(encoding="utf-8"))
    wabad = json.loads((R / "outputs/external_validation/wabad_final_evaluation/metrics_summary.json").read_text(encoding="utf-8"))
    bench = json.loads((R / "outputs/v6_model_freeze/deployment_bench.json").read_text(encoding="utf-8"))

    # ---------- 1. inventory ----------
    I = ["# 最终实验清单（final_experiment_inventory）", "",
         "生成时间：2026-11-25 ｜ 本文件只做盘点，不改变任何实验产物", "",
         "## 1. 模型与检查点", "",
         "| 代号 | 类别 | 参数量 | 权重大小 | epoch | 验证 F1(182) | SHA256（前 16） | 状态 |",
         "|---|---|---:|---:|---:|---:|---|---|"]
    role = {("A", 42): "HeadCrop 对照", ("B", 42): "**最终部署候选**", ("B", 43): "随机裁剪复现",
            ("B", 44): "随机裁剪复现"}
    for r in inv.itertuples():
        I.append(f"| FA2-{r.group}{r.seed} | {role.get((r.group, int(r.seed)), '')} | {int(r.n_params):,} | "
                 f"{r.size_mb:.2f} MB | {int(r.epoch)} | {r.val_f1_macro*100:.2f}% | `{r.sha256[:16]}` | 冻结 |")
    I += ["", "| 代号 | 类别 | 参数 | 大小 | 测试结果 | 备注 |", "|---|---|---:|---:|---|---|",
          "| Perch-MLP s42/43/44 | 迁移学习对照（Perch 2.0 冻结编码器 + 自研 MLP 头） | 883,382 | 3.37 MB | **无** | 仅有验证集结果 |",
          "| Mamba+Perch Fusion s42/43/44 | 融合对照 | 984,872（477,624 可训 + 507,248 冻结） | 1.83 MB | **无** | 三种子无稳定增益 |",
          "| Perch 2.0 ONNX | 第三方编码器（非本项目原创） | — | 43.03 MB | — | 需遵守其许可 |", "",
          "## 2. 数据集与清单", "",
          "| 数据 | 规模 | 用途 | 状态 |", "|---|---|---|---|",
          "| BirdCLEF2024 | 24,459 条 / 182 类 | 训练/验证/测试 | 原始数据未修改 |",
          "| 清洁验证集 | 2,444 条 / 174 类 | 模型选择与消融 | 冻结 |",
          "| 清洁测试集 | 2,444 条 / 169 类 | **一次性正式测试** | 已使用一次，冻结 |",
          "| WABAD 三站点 | 129 录音 / 1,548 窗 / 30 物种 | 外部独立评估 | 推理完成，冻结 |", "",
          "## 3. 关键结果目录", "",
          "| 目录 | 内容 | 冻结 |", "|---|---|---|",
          "| `outputs/v5_fa2/` | FA2 基线（A42/A43/A44）训练与验证 | ✅ |",
          "| `outputs/v6_fa2_randomcrop/` | 随机裁剪 B42/B43/B44 训练 + 三种子消融 | ✅ |",
          "| `outputs/final_test/fa2_randomcrop/` | 一次性测试集评估（4 模型 + 集成） | ✅ |",
          "| `outputs/v6_perch_fusion/` | Perch 特征、MLP/Fusion 复现、去重与清洁索引 | ✅ |",
          "| `outputs/v6_fa2_diagnostics/` | FA2 错误诊断（逐类/混淆/窗口） | ✅ |",
          "| `outputs/v6_model_freeze/` | 六模型冻结清单与部署基准 | ✅ |",
          "| `outputs/final_model_comparison/` | 模型对比审计与归档 | ✅ |",
          "| `outputs/external_validation/wabad_final_evaluation/` | WABAD 外部评估 | ✅ |", ""]
    (OUT / "final_experiment_inventory.md").write_text("\n".join(I), encoding="utf-8")

    # ---------- 2. consistency audit ----------
    C = ["# 结果一致性与报告口径审计", "",
         "生成时间：2026-11-25 ｜ 逐项机器校验，全部对照真实文件", "",
         f"## 1. 校验结果：**{int(claims['ok'].sum())}/{len(claims)} 通过**", "",
         "| 项目 | 声明值 | 实际值 | 结果 | 来源 |", "|---|---|---|---|---|"]
    for r in claims.itertuples():
        C.append(f"| {r.item} | {r.expected} | {r.actual} | {'OK' if r.ok else 'FAIL'} | `{r.source}` |")
    C += ["", "## 2. 已知的记录问题（均已标注，不修改历史文件）", "",
          "| # | 问题 | 影响 | 处置 |", "|---|---|---|---|",
          "| 1 | B42/B43/B44 的 `run_summary.json` 中 `train_crop` 写成 `head` | 元数据错误，**不影响权重与指标** | 已在 `final_model_comparison/final_archive/metadata_corrections.md` 记录，原文件未改 |",
          "| 2 | 首轮 `v6_fa2_randomcrop/randomcrop_ablation_report.md` 的 A 列三行都写 41.07% | 应为 41.07/40.00/43.16；Δ 列为 bootstrap 均值 | 以 `final_evaluation/randomcrop_ablation_report.md` 为正式版 |",
          "| 3 | WABAD 录音数常被写成 60/48/69 | 那是音频文件数；**入清单 59/30/40**（合计 129） | 已在 `preflight_audit_report.md` 更正 |",
          "| 4 | 验证集“174 类”与测试集“169 类” | 两者出现类数不同，名称不可互换 | 报告统一写 `Macro-F1(182)` 与 `Macro-F1(present, n)` |",
          "| 5 | 推理延迟 9.7 ms 为 GPU 单模型五窗口 | 不可与 Perch 的 CPU 编码器延迟换算倍数 | 已在 `inference_comparison.csv` 标注 |", "",
          "## 3. 关键数字的正式口径", "",
          "| 指标 | 数值 | 口径 | 来源 |", "|---|---|---|---|",
          "| B42 测试 Macro-F1(182) | **43.81%** | 2,444 条 / 169 类 / 五窗口平均 | `final_test/fa2_randomcrop/test_metrics.json` |",
          "| B42 验证 Macro-F1(182) | 44.61% | 2,444 条 / 174 类 | `final_evaluation/metrics_per_seed.csv` |",
          "| B42 参数量 | 507,248 | 全参数自训 | `model_freeze_manifest.csv` |",
          "| B42 权重 | 6.12 MB | — | 文件系统 |",
          "| B42 五窗口延迟 | 9.7 ms | GPU batch=1，不含解码 | `deployment_bench.json` |",
          "| 随机裁剪三种子增益 | +2.82 ± 1.32 pp | 验证集，点估计，p=0.066 | `cross_seed_statistics.csv` |",
          "| 随机裁剪测试增益 | +0.38 pp，CI [−1.32, +2.92] | 点估计 + 录音级 bootstrap | `test_deltas.json` |", ""]
    (OUT / "final_result_consistency_audit.md").write_text("\n".join(C), encoding="utf-8")

    # ---------- 3. positioning ----------
    P = ["# 最终模型定位", "",
         "生成时间：2026-11-25", "",
         "## 1. 三个定位", "",
         "| 定位 | 模型 | 理由 |", "|---|---|---|",
         "| **自主研究主模型** | **FA2-RandomCrop（B42 代表）** | 端到端自研（Mamba + LNRF），507,248 参数全自训，无外部预训练；消融完整；有独立测试成绩 |",
         "| **系统默认部署候选** | **FA2-B42 单模型** | 预注册 seed42；测试 F1(182) 43.81%；9.7 ms/5 窗；6.12 MB |",
         "| **迁移学习对照** | **Perch-MLP** | Google Perch 2.0 冻结编码器 + 自研 MLP 头；**无独立测试成绩** |", "",
         "## 2. 为什么不是 B44", "",
         "- B44 测试 44.84% > B42 43.81%，但这是**测试集使用后**的观察；",
         "- 按测试成绩改选即构成测试集模型选择，会使结论失效；",
         "- B42 是三种子消融预注册的代表模型。", "",
         "## 3. 为什么不用 Fusion / 集成", "",
         f"- Fusion 对 Perch-MLP：三 seed 均值 +0.20 ± 0.81 pp，CI 全跨 0 → 无稳定收益；",
         f"- 集成：测试 45.38% vs B42 43.81%（+1.57 pp），但延迟 ×3（9.7→29.9 ms）、需聚合层、仅一次证据。", "",
         "## 4. 部署建议（实测）", "",
         "| 方案 | 参数 | 权重 | 单窗口 | 五窗口 | 显存 | 复杂度 |", "|---|---:|---:|---:|---:|---:|---|",
         f"| B42 单模型 | 507,248 | 6.12 MB | {bench['single_B42']['per_window_ms']} ms | "
         f"{bench['single_B42']['five_window_ms']} ms | {bench['single_B42']['peak_gpu_mb']} MB | 低 |",
         f"| 三模型集成 | 1,521,744 | 18.35 MB | {bench['ensemble_3']['per_window_ms']} ms | "
         f"{bench['ensemble_3']['five_window_ms']} ms | {bench['ensemble_3']['peak_gpu_mb']} MB | 高（需聚合层） |", "",
         "> 结论：**默认 B42 单模型**；集成仅作为备选记录。", ""]
    (OUT / "final_model_positioning.md").write_text("\n".join(P), encoding="utf-8")

    # ---------- 4. contributions & limitations ----------
    G = ["# 研究贡献与局限", "",
         "生成时间：2026-11-25", "",
         "## 1. 真实完成的贡献（有代码与实验证据）", "",
         "| 贡献 | 证据 | 状态 |", "|---|---|---|",
         "| **Mamba 主干声学模型** | `mambabird/v5/freq_nonlinear.py`（M0LNRFModel），507,248 参数从零训练 | ✅ 已实现并用于最终模型 |",
         "| **FA2-LNRF 局部频率非线性残差分支** | 同上；M0→FA2 消融：清洁验证 F1 39.08→41.07 | ✅ 已实现并验证 |",
         "| **SpecAugment 数据增强** | `mambabird/v5/specaugment.py`，训练期生效、eval 关闭 | ✅ 已实现 |",
         "| **随机时间裁剪训练策略** | `mambabird/v5/random_crop.py` + 三种子消融 | ✅ 已实现并验证（+2.82 pp 验证，+0.38 pp 测试） |",
         "| **五窗口推理与概率平均** | 评估脚本；头尾差 6.55 pp → 平均后 +7.0 pp | ✅ 已实现 |",
         "| **Perch 迁移学习对比** | 冻结 ONNX + 883k MLP 头，三种子复现 | ✅ 已实现（对照，非自主编码器） |",
         "| **WABAD 外部独立评估** | 1,548 窗 / 30 物种 / 三站点 cmAP-AUROC | ✅ 已完成 |", "",
         "## 2. 代码中存在但**未进入最终模型**的模块（不得声称已生效）", "",
         "| 模块 | 代码 | 是否用于最终模型 | 正确表述 |", "|---|---|---|---|",
         "| 拓扑特征分支（持续同调 → PI → TopologyEncoder → FiLM） | `mambabird/topology/`、`models/topology_fusion.py`、`v5/models.py` | ❌ 最终模型 `model.type: m0`、`topo_control: none` | “探索过拓扑特征分支（M1/M2 消融），最终模型未采用” |",
         "| mCAF 可学习前端 | `mambabird/frontend/mcaf/__init__.py`（仅占位） | ❌ registry 中已注释 | “仅预留接口，未实现” |", "",
         "## 3. **不存在**的模块（禁止出现在任何材料中）", "",
         "| 说法 | 事实 |", "|---|---|",
         "| 拓扑损失（topological loss） | 代码中**无** `topo_loss`；只有拓扑**特征融合**，没有把拓扑项写进损失函数 |",
         "| 知识蒸馏 | 全库检索 `distill` **0 命中** |",
         "| 模型量化 | 仅有 `cached_int16_quantization`（波形缓存）与 PI 量化消融脚本，**无模型量化** |",
         "| mCAF 模块 | 仅空 `__init__.py`，未注册、未训练 |", "",
         "## 4. 局限", "",
         "| 项 | 说明 |", "|---|---|",
         "| 单一主数据集 | 主结果基于 BirdCLEF2024；外部仅 WABAD 三站点（30 物种） |",
         "| 验证集非独立 | best epoch 依据验证集选择，验证数字偏乐观 |",
         "| 随机裁剪证据强度 | 验证集 3 seed p=0.066；测试集 +0.38 pp、CI 跨 0 |",
         "| 测试集一次性 | 已使用一次，不可再用于选择 |",
         "| Perch 同源风险 | Perch 预训练含 XC，BirdCLEF 全来自 XC；精确重叠未知 |",
         "| WABAD 标签 | 目标物种强标注，未标注鸟种存在假阴性；`annotated_no_target_event` ≠ 无鸟声 |",
         "| PITI 16 kHz | 升采样不恢复 8–16 kHz |",
         "| POZO | 仅 1 物种 ≥5 正样本，探索性 |", ""]
    (OUT / "research_contributions_and_limitations.md").write_text("\n".join(G), encoding="utf-8")

    # ---------- 5. writing outline ----------
    W = ["# 最终报告写作大纲（含真实材料映射）", "",
         "生成时间：2026-11-25", "",
         "## 第 1 章 引言", "",
         "- 内容：鸟声识别背景、PAM 需求、BirdCLEF2024 任务。",
         "- 材料：`outputs/final_model_comparison/final_archive/data_provenance_limitations.md`（数据来源）。", "",
         "## 第 2 章 数据", "",
         "- 内容：BirdCLEF2024（24,459 / 182 类）、划分（19,567/2,445/2,447）、去重与清洁集（2,444）。",
         "- 材料：`v6_perch_fusion/provenance/clean_split_manifest.csv`、`duplicate_xc_audit_final.md`、`dedup_statistics.json`。", "",
         "## 第 3 章 方法", "",
         "- 3.1 Mamba 主干 + LogMel 前端；",
         "- 3.2 FA2-LNRF 分支（β/μ/σ 可学习频率非线性）；",
         "- 3.3 SpecAugment；",
         "- 3.4 随机时间裁剪训练；",
         "- 3.5 五窗口推理。",
         "- 材料：`mambabird/v5/freq_nonlinear.py`、`random_crop.py`、`specaugment.py`；`v6_fa2_randomcrop/final_evaluation/`。", "",
         "## 第 4 章 实验设置", "",
         "- 超参：Focal(0.25,2)、AdamW(5e-4,1e-4)、Cosine T=30、bs32、30 epoch、3 seed。",
         "- 材料：`v6_model_freeze/model_freeze_manifest.csv`（六个权重的配置与哈希）。", "",
         "## 第 5 章 结果", "",
         "- 5.1 架构消融：M0 vs FA2（39.08→41.07，+1.99 pp）；",
         "- 5.2 裁剪消融：A42 41.07 → B42 44.61（验证），测试 43.43 → 43.81；三种子 +2.82 ± 1.32（p=0.066）；",
         "- 5.3 测试集：B42 43.81%（169 类口径另报）；",
         "- 5.4 诊断：窗口位置偏差（−6.55 pp）、类间混淆、少样本类。",
         "- 材料：`v6_fa2_randomcrop/final_evaluation/metrics_per_seed.csv`、`final_test/fa2_randomcrop/test_metrics.json`、`v6_fa2_diagnostics/diagnosis_report.md`。", "",
         "## 第 6 章 外部验证", "",
         "- WABAD 三站点：DONG 0.159/0.608、PITI 0.328/0.707、POZO 0.130/0.556（严格规则）。",
         "- 材料：`external_validation/wabad_final_evaluation/`。", "",
         "## 第 7 章 对比与讨论", "",
         "- Perch-MLP（验证 76.97%，无测试成绩）、Fusion（+0.20±0.81，不显著）；",
         "- 必须声明 Perch 同源风险。",
         "- 材料：`final_model_comparison/model_comparison_report.md`。", "",
         "## 第 8 章 局限与结论", "",
         "- 材料：`final_project_archive/research_contributions_and_limitations.md`。", "",
         "## 图表清单（均已存在或可由现有 CSV 生成）", "",
         "| 图 | 来源 |", "|---|---|",
         "| 模型对比柱状图 | `final_model_comparison/metrics_comparison.csv` |",
         "| 逐窗口曲线 | `v6_fa2_randomcrop/final_evaluation/metrics_per_window.csv` |",
         "| 混淆矩阵 | `final_test/fa2_randomcrop/confusion_matrix.csv` |",
         "| 外部验证对比 | `wabad_final_evaluation/site_comparison.csv` |", ""]
    (OUT / "report_writing_outline.md").write_text("\n".join(W), encoding="utf-8")

    # ---------- 6. artifact index ----------
    arts = [
        ("outputs/v6_fa2_randomcrop/runs/V5_FA2_RANDCROP_m0lnrf_s42_20261124_204936/checkpoints/best.pt",
         "B42 最终模型权重", "已冻结", "yes"),
        ("outputs/v6_fa2_randomcrop/runs/V5_FA2_RANDCROP_m0lnrf_s43_20261124_210631/checkpoints/best.pt",
         "B43 复现权重", "已冻结", "yes"),
        ("outputs/v6_fa2_randomcrop/runs/V5_FA2_RANDCROP_m0lnrf_s44_20261124_212456/checkpoints/best.pt",
         "B44 复现权重", "已冻结", "yes"),
        ("outputs/v6_model_freeze/model_freeze_manifest.csv", "六模型冻结清单（哈希/参数/epoch）", "已冻结", "yes"),
        ("outputs/final_test/fa2_randomcrop/test_metrics.json", "一次性测试集指标", "已冻结", "yes"),
        ("outputs/final_test/fa2_randomcrop/test_predictions.csv", "测试集逐录音预测", "已冻结", "yes"),
        ("outputs/v6_fa2_randomcrop/final_evaluation/metrics_per_seed.csv", "验证集逐种子指标", "已冻结", "yes"),
        ("outputs/v6_fa2_randomcrop/final_evaluation/cross_seed_statistics.csv", "跨种子统计（+2.82, p=0.066）", "已冻结", "yes"),
        ("outputs/external_validation/wabad_final_evaluation/strict_metrics_by_site.csv", "WABAD 严格规则主指标", "已冻结", "yes"),
        ("outputs/external_validation/wabad_final_evaluation/inference_predictions.csv", "WABAD 逐窗口预测", "已冻结", "yes"),
        ("outputs/v6_perch_fusion/replication/replication_metrics.csv", "Perch/Fusion 验证集复现", "已冻结", "yes"),
        ("outputs/final_model_comparison/final_archive/final_metrics_table.csv", "全模型指标汇总", "已冻结", "yes"),
        ("outputs/final_project_archive/final_result_consistency_audit.md", "口径一致性审计", "本次生成", "no"),
        ("outputs/v6_fa2_diagnostics/diagnosis_report.md", "FA2 错误诊断", "已冻结", "yes"),
        ("outputs/v6_perch_fusion/provenance/clean_split_manifest.csv", "清洁划分索引", "已冻结", "yes"),
    ]
    rows = []
    for p, purpose, status, frozen in arts:
        ap = R / p
        rows.append({"path": p, "purpose": purpose, "status": status, "frozen": frozen,
                     "exists": ap.is_file(),
                     "size_kb": round(ap.stat().st_size / 1024, 1) if ap.is_file() else None,
                     "sha256": sha(ap) if ap.is_file() else ""})
    pd.DataFrame(rows).to_csv(OUT / "artifact_index.csv", index=False, encoding="utf-8-sig")

    files = sorted(p for p in OUT.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt")
    (OUT / "SHA256SUMS.txt").write_text(
        "\n".join(f"{sha(f)}  {f.relative_to(OUT).as_posix()}" for f in files) + "\n", encoding="utf-8")
    print(f"  生成完成：{len(files)} 文件（含 SHA256SUMS）")


if __name__ == "__main__":
    main()
