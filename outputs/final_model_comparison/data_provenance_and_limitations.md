# 数据来源与局限性说明

生成时间：2026-11-25

## 1. 数据来源

| 项 | 内容 | 文件 |
|---|---|---|
| 原始音频 | BirdCLEF2024 train_audio，24,459 条 OGG | `data_raw/birdclef2024/train_audio` |
| 元数据 | 182 类 primary_label | `data_raw/birdclef2024/train_metadata.csv` |
| 划分 | `split_metadata(df, 0.8, 0.1, 0.1, 42)` → train 19,567 / val 2,445 / test 2,447 | 代码固定 |
| 清洁索引 | 排除 1 条 val、3 条 test 的跨划分重复录音 | `v6_perch_fusion/provenance/clean_split_manifest.csv` |
| 清洁验证集 | 2,444 条 / 174 类 | 同上 |
| 清洁测试集 | 2,444 条 / **169 类** | `v6_model_freeze/final_test_manifest.csv` |

## 2. 重复录音与标签冲突

- 19 组 XC ID 重复，全部经音频级验证为**同一录音的转码版本**，且**全部存在标签冲突**；
- 4 组跨划分（1 train↔val、3 train↔test），已在评估侧隔离；其余 15 组在 train 内部；
- 影响：验证/测试各排除 1 / 3 条，对指标影响 ≤0.02 pp（已实测）。

## 3. Perch 预训练同源风险（关键限制）

- Perch 2.0 的训练语料**包含 Xeno-Canto**，而 BirdCLEF2024 的音频**全部来自 XC**；
- 因此验证/测试集与 Perch 预训练集**在语料层面同源**，可能含同一录音或近重复；
- 本项目**未能证明**任何一条具体重叠（Google 未公开训练文件清单），但**也无法排除**；
- 结论约束：
  1. Perch-MLP / Fusion 的高分**不能**作为“本项目模型更强”的证据；
  2. 跨模型比较（Perch vs FA2）在验证集上**不公平**，因为两者的“见过数据”程度不同；
  3. FA2 内部的所有消融（M0 vs FA2、HeadCrop vs RandomCrop）**不受影响**，因为同源同数据。

## 4. 测试集使用限制

- 测试集已于 2026-11-25 使用 **一次**（FA2 四模型 + 集成）；
- **不得**再用它做模型选择、超参调整或再训练评估；
- Perch-MLP/Fusion **没有**测试成绩，若将来要在测试集上评估，需先声明并接受“第二次使用”带来的偏差。

## 5. 其他限制

| 项 | 说明 |
|---|---|
| 单一数据集 | 全部结论基于 BirdCLEF2024，未做跨数据集外部验证 |
| 验证集非独立测试 | FA2 的模型选择（best epoch）基于验证集 F1，故验证集数字偏乐观 |
| 延迟测量 | batch=1、不含解码；Perch 编码器为 CPU、FA2 为 GPU，**不可直接横比** |
| Perch/Fusion 训练时长 | 在缓存嵌入上训练（秒级），与 FA2 端到端训练（分钟级）不可比 |
| 显存 | Perch/Fusion 的峰值显存**未记录** |
| 记录错误 | B42–B44 的 `run_summary.json` 把 `train_crop` 写成 `head`（实际为 random） |

