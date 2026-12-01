# outputs/ — 实验产物与结项证据

本目录保存 MambaBird V5/V6/V7、V3 mCAF、V4 DGCR 的实验产物、冻结结果、结项报告和系统验收证据。V1/V2 早期训练产物主要在 `experiments/`，不在本目录。

> 根目录项目说明见 [`../README.md`](../README.md)。
> 本目录是**证据库**，不是源代码目录；不要为了让报告“好看”而修改已冻结的指标、日志或报告。

---

## 1. 先看什么

如果只关心结项结论，按下面顺序看：

| 目的 | 文件 |
|---|---|
| 结题报告正文 | `final_project_report_20261128/MambaBird_结题报告_V2.0.pdf` |
| 报告修改记录 | `final_project_report_20261128/结题报告V2.0修改记录.md` |
| 结项材料目录 | `final_project_report_20261128/结项材料目录.md` |
| 系统验收 | `final_research/system_acceptance_report.md` |
| 用户手册 V4 | `final_research/user_manual_v2.0/MambaBird_V1.0_用户手册_V4.pdf` |
| 最终模型决策 | `final_model_comparison/final_model_recommendation.md` |
| 全模型对比 | `project_route_review_20261128/all_models_comparison.md` |
| V3 正式结论 | `V3_mCAF/formal_main/V3_formal_main_report.md` |
| V3 最终测试 | `V3_mCAF/formal_main/final_test/V3_final_test_report.md` |
| V4 最终归档 | `V4_dynamic_topology/final_archive/V4_DGCR_final_report.md` |
| WABAD 外部验证 | `final_research/final_external_validation.md` |
| V5–V7 总览 | `final_research/final_experiment_report.md` |

---

## 2. 体量与版本

- 当前约 **2.8 GB、6,000+ 文件**（含 checkpoint、预测数组、日志、截图）。
- 大部分内容**不适合提交到普通 Git 仓库**；结项材料只复制报告、必要权重、哈希清单和最终截图。
- 正式结果以小而关键的 `metrics*.json`、`*_report.md`、`*_results.csv` 为准；`logs/` 是过程记录，不是结论文件。
- 目录中同时存在 V1.0、V1.1、V2.0 报告；**当前版本是 V2.0**。V1.0/V1.1 仅作历史版本保留。

---

## 3. 顶层目录地图

| 目录 | 内容 | 状态/用途 |
|---|---|---|
| `final_project_report_20261128/` | 结题报告 V1.0/V1.1/V2.0、内容稿、大纲、材料目录、修改记录 | **当前结项主目录** |
| `final_research/` | V5–V7 冻结总览、系统验收、WABAD、用户手册、演示音频 | **结项证据主目录** |
| `V3_mCAF/` | mCAF 矩形 OT、A/B/C × 3 seeds、最终测试、冻结与审计 | **V3 正式研究** |
| `V4_dynamic_topology/` | DGCR 实现、pilot、η 诊断、最终归档 | **V4 负结果/已停止** |
| `v5_fa2/` | FA2/LNRF 主实验、评估、多种子汇总、接入报告 | V5 主线 |
| `v5_raw_pipeline_ab/` | M0/A′ 原始 OGG 管线对照 | V5 基线 |
| `v5_specaugment_ab/`、`v5_specaugment_multiseed/` | SpecAugment 对照 | V5 增强 |
| `v5_random_crop/`、`v6_fa2_randomcrop/` | A42/B42 裁剪对照与 B42 正式训练 | **B42 默认模型来源** |
| `v5_msnet_seed42/`、`v5_class_sampling_analysis/` | MSNet/类别采样探索 | 探索性 |
| `v5_stage2_topo_ablation/`、`v5_stage2_val_inference/` | 阶段二拓扑消融与验证推理 | V5 PI 支撑 |
| `v5_specaugment_topology_seed42/`、`v5_topo_permutations_s42/`、`v5_topology_diagnostics/` | PI 对照、置换对照、诊断 | PI 负结果 |
| `topology_pi_v5_*`、`topology_cache/`、`topology_validation/` | PI 缓存、probe、验证 | 支撑材料 |
| `v6_fa2_diagnostics/` | B42/FA2 诊断 | 支撑材料 |
| `v6_perch_fusion/` | Perch-MLP、Fusion、ONNX、provenance、去重审计 | 扩展对照 |
| `v6_model_freeze/` | 六模型冻结清单、部署基准、测试数据审计 | **部署/冻结** |
| `final_test/fa2_randomcrop/` | B42/A42/B43/B44 清洁测试、bootstrap、逐类 | **正式测试** |
| `final_model_comparison/` | 全模型指标、延迟、决策、冻结归档 | **模型选择** |
| `external_validation/` | WABAD 与外部数据源审计、评估清单、最终评估 | **外部验证** |
| `final_project_archive/` | 结项产物索引、归档哈希 | 归档 |
| `project_route_review_20261128/` | 路线复审、全模型对比、V3/V4 补充、清理清单 | 结项整理 |
| `research_audit_20261121_182902/`、`defense_audit/` | 研究审计与答辩审计 | 审计 |
| `software_copyright_manual/` | 软著材料准备 | **不证明已获证** |
| `system_model_integration_plan/` | 系统模型接入方案 | 过程文档 |
| `audio_analysis_revision/` | 音频分析修订 | 过程文档 |
| `v5_showcase/` | 展示材料 | 展示 |

> 顶层还有 `research_audit_20261121_182902.zip`，是审计目录的压缩副本；不要同时修改两边。

---

## 4. 按问题找证据

### B42 为什么是默认模型？

- `final_test/fa2_randomcrop/final_test_report.md`
- `final_test/fa2_randomcrop/test_metrics.json`
- `final_test/fa2_randomcrop/test_deltas.json`
- `final_model_comparison/final_archive/final_model_decision.md`
- `v6_model_freeze/model_freeze_manifest.csv`

关键数字：

- B42 清洁测试 Accuracy 65.92%、Macro-F1 43.81%；
- B42−A42：Accuracy +1.15 pp，Macro-F1 +0.38 pp（95% CI [-1.32, 2.92]）；
- B44 测试更高，但属于测试后观察，不据此改选；
- B-ensemble 更高但延迟 ×3，只作备选。

### V3 mCAF 到底得出了什么？

- `V3_mCAF/formal_main/V3_formal_main_report.md`
- `V3_mCAF/formal_main/V3_formal_main_results.csv`
- `V3_mCAF/formal_main/final_test/V3_final_test_report.md`
- `V3_mCAF/final_archive/V3_mCAF_final_archive_report.md`

关键数字：

- C−A 验证 Macro-F1 +3.86 pp，95% CI [2.64, 5.08]，p=0.00535；
- C−B +0.54 pp，95% CI [-2.34, 3.42]，p=0.5052；
- C 测试 Accuracy 65.50 ± 0.64%、Macro-F1 42.68 ± 0.10%、Weighted-F1 63.73 ± 0.53%；
- A/B 没有测试结果，不能把 C 的测试成绩与 B42 做测试集排名。

### V4 DGCR 为什么停止？

- `V4_dynamic_topology/final_archive/V4_DGCR_final_report.md`
- `V4_dynamic_topology/diagnostics_eta/V4_eta_diagnostic_report.md`
- `V4_dynamic_topology/diagnostics_eta/V4_eta_diagnostic_metrics.json`

关键结论：η=0.05/0.10/0.20 均未超过 D0；能量下降但分类 F1 未上升；只有 seed42，不足以支撑部署。

### Perch/Fusion 的证据边界

- `v6_perch_fusion/experiment_summary.json`
- `v6_perch_fusion/experiment_comparison.csv`
- `v6_perch_fusion/checkpoint_manifest.json`
- `v6_perch_fusion/provenance/`（包括 XC 去重与预训练重叠审计）
- `final_model_comparison/final_archive/final_metrics_table.csv`

关键结论：Perch/Fusion 只有验证集结果，没有 BirdCLEF 独立测试；Fusion 三 seed 均值不高于 Perch-MLP，不能写成“有效融合提升”。

### WABAD 外部验证

- `external_validation/wabad_final_evaluation/final_external_evaluation_report.md`
- `external_validation/wabad_eval_manifest/`
- `final_research/final_external_validation.md`

关键口径：129 条录音、30 个交集物种、1,548 个无重叠 5 s 窗、2,967 个滑动评测窗；录音级 Bootstrap。POZO 为低支持度探索性结论。

### 系统是否验收？

- `final_research/system_acceptance_report.md`
- `final_research/acceptance_results.json`
- `final_research/acceptance_protocol_check.json`
- `final_research/user_manual_v2.0/`

验收报告包含 14 项功能、五模型加载、逐窗 Top-1 23/23 一致性、概率差、长音频窗口数等。浏览器侧完成人工全流程实测与截图；自动化 DOM/交互脚本未执行。

### 结项报告/用户手册用哪版？

- 结题报告：`final_project_report_20261128/MambaBird_结题报告_V2.0.docx` / `.pdf`
- 用户手册：`final_research/user_manual_v2.0/MambaBird_V1.0_用户手册_V4.docx` / `.pdf`
- 软著材料：`software_copyright_manual/`；证书状态以实际受理/登记结果为准，不把“已申请”写成“已获证”。

---

## 5. 目录内部的常见文件

一个正式实验目录通常包含：

```text
run_dir/
├── config_snapshot.yaml       # 当次实验配置
├── run_summary.json           # 状态、best epoch、参数量、耗时
├── checkpoints/best.pt        # 最佳权重
├── metrics_val.json           # 验证集指标
├── test_metrics.json          # 测试指标（仅在授权测试后）
├── logs/                      # 训练/评估日志
└── *.csv / *.npy              # 逐类、逐窗、预测概率
```

阅读原则：

1. 先看 `*_report.md` 或 `*_summary.md`；
2. 再看 `metrics*.json` / `*_results.csv`；
3. 需要复现时再看 `config_snapshot.yaml` 和日志；
4. 不要用日志里的中间值替代正式指标文件。

---

## 6. 不要做什么

- 不要修改已冻结的 `test_metrics.json`、`final_*.csv`、`*_report.md`；
- 不要把 `logs/` 中的临时结果当成正式结论；
- 不要把 V3/V4 的验证/测试结果与 B42 的清洁测试混在同一张排名表；
- 不要把 20 类噪声结果写成 182 类鲁棒性；
- 不要把 Perch/Fusion 的验证集高分写成“自研模型更强”；
- 不要把 `software_copyright_manual/` 当成已经取得的证书；
- 不要直接把 2.8 GB 的 `outputs/` 全部提交到 Git 或结项系统。

---

## 7. 清理与归档

清理记录：

- `project_route_review_20261128/cleanup_manifest.json`
- `project_route_review_20261128/cleanup_manifest.md`

已清理的是 Python 缓存、失败/中断 run、失败日志和临时锁文件；**没有删除** best checkpoint、正式日志、指标 JSON、最终报告或冻结归档。

归档哈希：

- `final_project_archive/artifact_index.csv`
- `final_project_archive/SHA256SUMS.txt`
- `v6_model_freeze/model_freeze_manifest.csv`
- `final_model_comparison/final_archive/checkpoint_manifest.csv`

---

## 8. 一句话

> `outputs/` 是“结论从哪来”的证据库：先看 `final_project_report_20261128/` 和 `final_research/`，再按模型路线进入 V3/V4/V5/V6 子目录。这里的数字比 README 更权威，但必须连同协议和边界一起读。
