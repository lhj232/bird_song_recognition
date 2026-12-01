# V3 mCAF 最终测试报告（C42/C43/C44）

日期：2026-11-28
范围：候选 C（mCAF + 矩形 OT），seeds 42/43/44
测试集：BirdCLEF2024 内部 test split，2,447 条（固定划分 seed42）
测试次数：每个 checkpoint **仅一次**
状态：`test_evaluated=true`（仅 final_test/status.json；九个正式训练 run 的原始 `test_evaluated=false` 未改动）

---

## 1. 最终模型冻结信息

冻结文件：`outputs/V3_mCAF/formal_main/final_freeze/V3_final_freeze_manifest.json`
冻结时间：2026-11-28 13:04:10

| run | seed | best epoch | checkpoint SHA256（前 16 位） | config SHA256（前 16 位） |
|---|---:|---:|---|---|
| C_s42 | 42 | 25 | `3844388e17117f71` | `e4b421676775ca39` |
| C_s43 | 43 | 24 | `5571b89e37a3d25c` | `d67bf1f2653b9826` |
| C_s44 | 44 | 25 | `68a7a31131561525` | `11e0b6acf602c988` |

代码哈希（完整值见冻结清单）：
- `models/sinkhorn.py` `d4d2b67a10ca6f3a…`
- `models/mcaf.py` `8a20a1e6391c84db…`
- `scripts/train_v3.py` `c9f2a317ecb83036…`
- `scripts/eval_v3.py` `6c3761c380094e27…`
- `scripts/eval_test_v3.py`（本次测试代码，冻结时哈希）
- 数据预处理：`audio_cleaning.py`、`label_parser.py`、`birdclef_dataset.py`、`random_crop.py`

环境：Python 3.10.20、PyTorch 2.1.1+cu118、torchaudio 2.1.1+cu118、CUDA 11.8、RTX 4060 Laptop。
类别顺序：182 类，class_order sha256 `4649309f0c01c5e2…`。
测试集：2,447 条，test_names sha256 `cbb6e0cdcbe9c43a…`，与 train/val 交集均为 0。
输入：32 kHz、5 s（160,000 点）、五窗口 0/25/50/75/100%。

选择依据：3 seeds 验证集 5 窗 Macro-F1 均值最高（C 42.40% > B 41.86% > A 38.54%）；C−B 不显著。

---

## 2. 测试集评估协议

- 只评估 C42、C43、C44；A/B 不做测试评估。
- 每条记录 5 个窗口：起点 `round(j*(L−N)/4)`，j=0..4；L≤N 时全 0。
- 5 窗 softmax 概率取算术平均，argmax 为预测；与验证评估完全一致。
- 不重新训练、不选 epoch、不调阈值、不调参数。
- 预处理与验证一致：torchaudio 读取、单声道、32 kHz、5 s。
- 每个 checkpoint 只运行一次。

---

## 3. 三个 seed 的独立测试结果

| 组 | seed | Acc | Macro-F1(182) | Weighted-F1 | 评估耗时 |
|---|---:|---:|---:|---:|---:|
| C42 | 42 | 65.43% | 42.80% | 63.88% | 2.1 min |
| C43 | 43 | 66.16% | 42.61% | 64.17% | 1.3 min |
| C44 | 44 | 64.90% | 42.62% | 63.15% | 1.3 min |

---

## 4. 均值与标准差（3 seeds）

| 指标 | 测试集 | 验证集 | 测试−验证（pp） |
|---|---:|---:|---:|
| Accuracy | 65.50 ± 0.64% | 64.39 ± 0.63% | +1.11 ± 0.17 |
| Macro-F1(182) | 42.68 ± 0.10% | 42.40 ± 0.57% | +0.28 ± 0.62 |
| Weighted-F1 | 63.73 ± 0.53% | 62.45 ± 0.52% | +1.29 ± 0.12 |

逐 seed 的测试−验证差距：
- C42：Acc +1.30 pp，F1 +0.61 pp，WF1 +1.42 pp；
- C43：Acc +1.05 pp，F1 −0.44 pp，WF1 +1.20 pp；
- C44：Acc +0.97 pp，F1 +0.66 pp，WF1 +1.23 pp。

**测试集记录层 bootstrap（各 seed 单独，1000 次）**：

| seed | Macro-F1 均值 | 95% CI |
|---|---:|---:|
| 42 | 42.66% | [39.92, 45.28] |
| 43 | 42.44% | [39.71, 45.27] |
| 44 | 42.69% | [39.86, 45.51] |

该区间只反映记录抽样不确定性，不含训练 seed 不确定性。

---

## 5. 逐类识别结果

测试集共出现 **169/182** 类（13 个单样本类；33 个类 F1=0，多为低支持类）。

**F1 最高的类（support ≥5）**：

| 类 | F1 | support |
|---|---:|---:|
| grnsan | 0.890 | 51 |
| bkwsti | 0.876 | 52 |
| comros | 0.852 | 58 |
| zitcis1 | 0.852 | 60 |
| comgre | 0.844 | 53 |

**F1 最低的类（support ≥5）**：

| 类 | F1 | support |
|---|---:|---:|
| purswa3 | 0.074 | 7 |
| brwowl1 | 0.048 | 6 |
| orihob2 | 0.000 | 6 |
| maghor2 | 0.000 | 6 |
| ingori1 | 0.000 | 6 |

逐类明细见 `final_test/C_s*/per_class_metrics.csv` 与 `final_test/per_class_mean.csv`。

---

## 6. 混淆矩阵分析

三 seed 混淆矩阵求和后的前 5 个混淆对：

| 真实类 | 预测类 | 次数 |
|---|---|---:|
| purher1 | graher1 | 29 |
| graher1 | purher1 | 22 |
| comior1 | putbab1 | 15 |
| greegr | litegr | 15 |
| commoo3 | eurcoo | 14 |

主要混淆集中在近缘/同域物种（purher1↔graher1、commoo3↔eurcoo），符合声学相似性预期；逐类与混淆矩阵文件见 `final_test/C_s*/confusion_matrix.*`。

---

## 7. 验证集与测试集性能差距

- 三个 seed 的测试 F1 与验证 F1 差距为 +0.61、−0.44、+0.66 pp，均值 +0.28 pp；
- Accuracy 三个 seed 均高于验证（+0.97～+1.30 pp）；
- 没有“验证集明显高于测试集”的过拟合信号；测试集略高可能与划分差异、类别构成有关；
- 由于验证/测试都来自同一 BirdCLEF2024 训练集划分，不能把该差距解释为跨数据集泛化。

---

## 8. 泛化能力分析

- 3 个 seed 的测试 Macro-F1 极差仅 0.19 pp（42.61–42.80），标准差 0.10 pp，说明 C 的训练在当前设置下较稳定；
- 测试集 169 类、长尾明显，33 个类 F1=0，整体 Macro-F1 受低支持类拖累；
- 测试结果只描述 C 在**内部 test split** 的表现，不等同于 BirdCLEF 隐藏测试集或野外跨域泛化；
- 没有 B/A 的测试结果，无法在测试集上比较 C 与 B/A。

---

## 9. 研究结论

1. **候选 C 的测试表现**：Macro-F1 42.68 ± 0.10%，Accuracy 65.50 ± 0.64%，三个 seed 稳定。
2. **可学习前端 vs 固定 LogMel**：验证集上 C−A 为 +3.86 pp（CI [2.64, 5.08]）；**测试集未评估 A，不能把该结论扩展到测试集**。
3. **Sinkhorn 约束的独立贡献**：正式验证集 C−B 仅 +0.54 pp（CI [−2.34, 3.42]，p=0.505）；**测试集未评估 B**；因此没有证据证明 Sinkhorn 约束带来独立分类收益，测试结果也不能改变这一判断。
4. **候选选择**：C 是按预注册“3 seeds 验证 Macro-F1 均值最高”规则选出；B 是更简单的等价备选。
5. **不得宣称**：不能因 C 测试 F1 42.68% 就写“mCAF/Sinkhorn 有效”或“优于 B”；测试集没有 B/A 对照。

---

## 10. 实验局限

1. 测试集是项目内部划分（2,447 条，来自 train_metadata），不是 BirdCLEF 隐藏测试集；
2. 仅评估 C；A/B 无测试结果，无法做测试集三组比较；
3. 3 seeds，seed 层不确定性仍有限；
4. 长尾严重：169 类出现、33 类 F1=0、13 个单样本类；Macro-F1 对低支持类敏感；
5. 没有低 SNR 实验，不能声称噪声鲁棒性；
6. 单一数据集、单一 AudioMamba 主干；
7. 测试集只运行一次，未做阈值/校准调整；
8. B44 训练期间主机休眠，wall time 异常，但不影响其验证指标与本次测试（B 未测试）。

---

## 11. 状态与文件

- 冻结清单：`final_freeze/V3_final_freeze_manifest.json`
- 测试状态：`final_test/status.json`（3 个 run `test_evaluated=true`）
- 测试指标：`final_test/C_s*/test_metrics.json`
- 逐类：`final_test/C_s*/per_class_metrics.csv`、`final_test/per_class_mean.csv`
- 混淆：`final_test/C_s*/confusion_matrix.{npy,csv}`
- 预测：`final_test/C_s*/test_probs_mean.npy`、`test_probs_windows.npy`、`test_labels.npy`
- 汇总：`final_test/V3_final_test_stats.json`、`V3_final_test_results.csv`
- 日志：`final_test/logs/`、`final_test/run.log`、`analysis.log`

**本次授权范围已完成：C42/C43/C44 各一次测试评估。未重新训练、未评估 A/B、未跑低 SNR、未启动 V4。**
