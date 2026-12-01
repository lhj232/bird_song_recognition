# 结果一致性与报告口径审计

生成时间：2026-11-25 ｜ 逐项机器校验，全部对照真实文件

## 1. 校验结果：**26/26 通过**

| 项目 | 声明值 | 实际值 | 结果 | 来源 |
|---|---|---|---|---|
| B42 参数量 | 507248 | 507248 | OK | `model_freeze_manifest.csv` |
| B42 SHA256 与落盘一致 | True | True | OK | `sha256 实测 vs 冻结清单` |
| B42 权重大小(MB) | 6.12 | 6.12 | OK | `文件系统` |
| B42 测试 Macro-F1(182) | 43.81 | 43.81 | OK | `final_test/fa2_randomcrop/test_metrics.json` |
| B42 五窗口延迟(ms) | 9.7 | 9.7 | OK | `deployment_bench.json` |
| 三 seed 平均提升(pp) | 2.82 | 2.82 | OK | `cross_seed_statistics.csv` |
| 配对 t 检验 p | 0.066 | 0.066 | OK | `cross_seed_statistics.csv` |
| 测试集 B42-A42(pp) 点估计 | 0.38 | 0.38 | OK | `test_metrics.json 重算` |
| 测试集配对 Bootstrap CI 下限 | -1.32 | -1.32 | OK | `test_deltas.json` |
| 测试集配对 Bootstrap CI 上限 | 2.92 | 2.92 | OK | `test_deltas.json` |
| WABAD DONG cmAP | 0.159 | 0.159 | OK | `wabad_final_evaluation/strict_metrics_by_site.csv` |
| WABAD DONG AUROC | 0.608 | 0.608 | OK | `同上` |
| WABAD PITI cmAP | 0.328 | 0.328 | OK | `wabad_final_evaluation/strict_metrics_by_site.csv` |
| WABAD PITI AUROC | 0.707 | 0.707 | OK | `同上` |
| WABAD POZO cmAP | 0.13 | 0.13 | OK | `wabad_final_evaluation/strict_metrics_by_site.csv` |
| WABAD POZO AUROC | 0.556 | 0.556 | OK | `同上` |
| WABAD 窗口总数 | 1548 | 1548 | OK | `wabad_pilot_5s_eval.csv` |
| WABAD 站点数 | 3 | 3 | OK | `同上` |
| WABAD 严格正样本窗口 | 815 | 815 | OK | `inference_environment.json` |
| WABAD OR 正样本窗口 | 955 | 955 | OK | `同上` |
| WABAD 多标签(严格) | 195 | 195 | OK | `同上` |
| Fusion vs Perch 三种子均值(pp) | 0.2 | 0.2 | OK | `replication_metrics.csv` |
| Fusion vs Perch 三种子 SD(pp) | 0.81 | 0.81 | OK | `同上` |
| Fusion 正向种子数 | 2 | 2 | OK | `同上` |
| Perch-MLP 有测试成绩 | False | False | OK | `metrics_comparison.csv` |
| Perch-MLP 参数量 | 883382 | 883382 | OK | `model_comparison_report / checkpoints_audit.csv` |

## 2. 已知的记录问题（均已标注，不修改历史文件）

| # | 问题 | 影响 | 处置 |
|---|---|---|---|
| 1 | B42/B43/B44 的 `run_summary.json` 中 `train_crop` 写成 `head` | 元数据错误，**不影响权重与指标** | 已在 `final_model_comparison/final_archive/metadata_corrections.md` 记录，原文件未改 |
| 2 | 首轮 `v6_fa2_randomcrop/randomcrop_ablation_report.md` 的 A 列三行都写 41.07% | 应为 41.07/40.00/43.16；Δ 列为 bootstrap 均值 | 以 `final_evaluation/randomcrop_ablation_report.md` 为正式版 |
| 3 | WABAD 录音数常被写成 60/48/69 | 那是音频文件数；**入清单 59/30/40**（合计 129） | 已在 `preflight_audit_report.md` 更正 |
| 4 | 验证集“174 类”与测试集“169 类” | 两者出现类数不同，名称不可互换 | 报告统一写 `Macro-F1(182)` 与 `Macro-F1(present, n)` |
| 5 | 推理延迟 9.7 ms 为 GPU 单模型五窗口 | 不可与 Perch 的 CPU 编码器延迟换算倍数 | 已在 `inference_comparison.csv` 标注 |

## 3. 关键数字的正式口径

| 指标 | 数值 | 口径 | 来源 |
|---|---|---|---|
| B42 测试 Macro-F1(182) | **43.81%** | 2,444 条 / 169 类 / 五窗口平均 | `final_test/fa2_randomcrop/test_metrics.json` |
| B42 验证 Macro-F1(182) | 44.61% | 2,444 条 / 174 类 | `final_evaluation/metrics_per_seed.csv` |
| B42 参数量 | 507,248 | 全参数自训 | `model_freeze_manifest.csv` |
| B42 权重 | 6.12 MB | — | 文件系统 |
| B42 五窗口延迟 | 9.7 ms | GPU batch=1，不含解码 | `deployment_bench.json` |
| 随机裁剪三种子增益 | +2.82 ± 1.32 pp | 验证集，点估计，p=0.066 | `cross_seed_statistics.csv` |
| 随机裁剪测试增益 | +0.38 pp，CI [−1.32, +2.92] | 点估计 + 录音级 bootstrap | `test_deltas.json` |
