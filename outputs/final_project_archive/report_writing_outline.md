# 最终报告写作大纲（含真实材料映射）

生成时间：2026-11-25

## 第 1 章 引言

- 内容：鸟声识别背景、PAM 需求、BirdCLEF2024 任务。
- 材料：`outputs/final_model_comparison/final_archive/data_provenance_limitations.md`（数据来源）。

## 第 2 章 数据

- 内容：BirdCLEF2024（24,459 / 182 类）、划分（19,567/2,445/2,447）、去重与清洁集（2,444）。
- 材料：`v6_perch_fusion/provenance/clean_split_manifest.csv`、`duplicate_xc_audit_final.md`、`dedup_statistics.json`。

## 第 3 章 方法

- 3.1 Mamba 主干 + LogMel 前端；
- 3.2 FA2-LNRF 分支（β/μ/σ 可学习频率非线性）；
- 3.3 SpecAugment；
- 3.4 随机时间裁剪训练；
- 3.5 五窗口推理。
- 材料：`mambabird/v5/freq_nonlinear.py`、`random_crop.py`、`specaugment.py`；`v6_fa2_randomcrop/final_evaluation/`。

## 第 4 章 实验设置

- 超参：Focal(0.25,2)、AdamW(5e-4,1e-4)、Cosine T=30、bs32、30 epoch、3 seed。
- 材料：`v6_model_freeze/model_freeze_manifest.csv`（六个权重的配置与哈希）。

## 第 5 章 结果

- 5.1 架构消融：M0 vs FA2（39.08→41.07，+1.99 pp）；
- 5.2 裁剪消融：A42 41.07 → B42 44.61（验证），测试 43.43 → 43.81；三种子 +2.82 ± 1.32（p=0.066）；
- 5.3 测试集：B42 43.81%（169 类口径另报）；
- 5.4 诊断：窗口位置偏差（−6.55 pp）、类间混淆、少样本类。
- 材料：`v6_fa2_randomcrop/final_evaluation/metrics_per_seed.csv`、`final_test/fa2_randomcrop/test_metrics.json`、`v6_fa2_diagnostics/diagnosis_report.md`。

## 第 6 章 外部验证

- WABAD 三站点：DONG 0.159/0.608、PITI 0.328/0.707、POZO 0.130/0.556（严格规则）。
- 材料：`external_validation/wabad_final_evaluation/`。

## 第 7 章 对比与讨论

- Perch-MLP（验证 76.97%，无测试成绩）、Fusion（+0.20±0.81，不显著）；
- 必须声明 Perch 同源风险。
- 材料：`final_model_comparison/model_comparison_report.md`。

## 第 8 章 局限与结论

- 材料：`final_project_archive/research_contributions_and_limitations.md`。

## 图表清单（均已存在或可由现有 CSV 生成）

| 图 | 来源 |
|---|---|
| 模型对比柱状图 | `final_model_comparison/metrics_comparison.csv` |
| 逐窗口曲线 | `v6_fa2_randomcrop/final_evaluation/metrics_per_window.csv` |
| 混淆矩阵 | `final_test/fa2_randomcrop/confusion_matrix.csv` |
| 外部验证对比 | `wabad_final_evaluation/site_comparison.csv` |
