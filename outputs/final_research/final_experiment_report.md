# MambaBird 最终实验报告（V5–V7 冻结）

生成时间：2026-11-26 ｜ 状态：**正式结果冻结**

## 1. 总览
| 阶段 | 内容 | 状态 |
|---|---|---|
| V5 | 随机时间裁剪消融（A42 vs B42/B43/B44） | 完成 |
| V6 | WABAD 外部验证（三站点，cmAP/AUROC） | 完成 |
| V6 | 时间稳定性（主协议 + 1.25 s 相位 + 事件对齐） | 完成 |
| V7-A | 初版时间后处理（平滑/投票/事件提取） | 完成 |
| V7-B | 多标签事件输出与迟滞阈值（5 折交叉拟合） | 完成 |
| V7-C | 统计口径统一、OOF 核验、策略冻结 | 完成（本报告） |

## 2. 数据与协议
- BirdCLEF2024：24,459 条，182 类；清洁测试集 2,444 条 / 169 类（一次性使用）；
- WABAD：129 条 60 s 录音（DONG 59 / PITI 30 / POZO 40），30 物种，2,967 个 5 s 窗；
- 系统滑窗：5 s / 2.5 s；离线研究口径：五等间隔窗；两者不可混用。

## 3. 主要结果
### 3.1 随机裁剪（V5）
- 验证集 +2.91 ± 0.52 pp（3 seeds），seed42 +3.25 pp [1.12, 5.43]；
- 测试集 B42−A42 **+0.38 pp [−1.32, +2.92]**，不显著；不可宣称跨域泛化提升。

### 3.2 外部验证（V6）
- Perch-MLP 在 DONG/PITI 显著优于 B42（cmAP +0.116/+0.074），POZO 不领先；
- Fusion 无稳定融合增益；M0 在 PITI/POZO 的 AUROC 反而更高；
- cmAP/AUROC 不可与 Macro-F1 比较。

### 3.3 时间稳定性（V6）
- 位置敏感性主导：稳定事件窗切换率 M0 0.61、A42 0.57、B42 0.53、Perch 0.39、Fusion 0.40；
- 相位 1.25 s 仍引起 0.36–0.45 切换率；
- Perch/Fusion 最稳，B42 在 Mamba 系中最好。

### 3.4 事件检测（V7）
- Perch/Fusion 事件 F1 0.129/0.123，短事件召回 0.084/0.078；
- B42 0.031/0.016；M0 0.025/0.015；A42 0.028/0.014；
- 迟滞阈值只对弱模型有效（M0 0.041、B42 0.039）；
- Perch/Fusion vs B42 事件 F1 差异 **+0.107/+0.097**（CI 不含 0）。

## 4. 候选输出策略
| 模型 | 离线推荐 | 实时推荐 |
|---|---|---|
| M0 | 迟滞 OOF（0.041） | raw / causal3（0.026/0.024） |
| A42 | 迟滞 OOF（0.034） | raw（0.029） |
| B42 | 迟滞 OOF（0.039） | raw / causal3（0.030） |
| Perch-MLP | smooth3（0.129） | causal3（0.124） |
| Fusion | smooth3（0.123） | causal3（0.117） |

## 5. 统计口径（V7-C 统一）
- 推断：录音等权均值 + 2,000/5,000 次录音级 Bootstrap；
- 描述：池化率（按窗口加权）；
- 多重比较：BH-FDR；
- 事件匹配：IoU≥0.3（主）、重叠≥0.5 s（敏感性）。


## 5.1 V7-C 核验结论

| 检查 | 结果 |
|---|---|
| 折划分 | 5 折 26/26/26/26/25 录音，同一录音全部窗口同折 ✅ |
| 阈值数量 | 每模型 150 个（5 折 × 30 物种）✅ |
| OOF 复现 | 4/5 模型 0 不一致；B42 1/89,010 个浮点边界单元（score 0.01898 vs off 0.019） |
| 泄漏 | 结构性隔离成立（阈值仅用训练折）；抽检受并列平票影响，标记 inconclusive |
| 口径 | 推断用录音等权 + Bootstrap；描述用池化率，已分列 |
| 优势复核 | Perch−B42 事件 F1 +0.107 [0.076, 0.138]；Fusion−B42 +0.097 [0.067, 0.128] |
| 候选策略 | M0/A42/B42：离线迟滞、实时 raw/causal3；Perch/Fusion：离线 smooth3、实时 causal3 |

## 6. 冻结与限制
- V5/V6/V7 正式结果冻结，SHA256 见 `SHA256SUMS.txt` 与各阶段 freeze 文件；
- 限制：5 s 窗口 vs 0.7 s 事件、30/182 物种标注、softmax 未校准、POZO 低支持度、WABAD 为 60 s 片段。

## 7. 文件
`final_model_comparison.csv`、`final_ablation_report.md`、`final_external_validation.md`、
`final_temporal_stability.md`、`final_event_detection.md`、`model_checkpoint_manifest.csv`、
`v7c_audit.json`、`v7c_advantage_check.csv`、`v7c_advantage_bootstrap.csv`、`v7c_strategy_candidates.csv`。
