# 实验元数据勘误

生成时间：2026-11-25 ｜ **未修改任何权重、未覆盖原始文件**

## 1. 勘误对象

| 文件 | 字段 | 原始值（错误） | 核实值（正确） |
|---|---|---|---|
| `outputs/v6_fa2_randomcrop/runs/V5_FA2_RANDCROP_m0lnrf_s42_*/run_summary.json` | `train_crop` | `head` | **`random`** |
| 同上（s43） | `train_crop` | `head` | **`random`** |
| 同上（s44） | `train_crop` | `head` | **`random`** |
| 三个 run 的 `config_snapshot.yaml` | `data.crop` | `head` | **实际未生效**（数据集类显式传 `crop_mode="random"`，忽略该字段） |

## 2. 证据链

| # | 证据 | 内容 |
|---|---|---|
| 1 | 训练脚本 `scripts/v5/train_fa2_randomcrop.py` L231 | `tr_ds = RandomCropAudioDataset(tr, ..., crop_mode="random")` |
| 2 | 同脚本 L232（验证集） | `va_ds = HeadCropAudioDataset(va, ...)` → **验证集确实固定头部** |
| 3 | 同脚本 L220（划分记录字符串） | `"train_crop": "random", "val_crop": "head"` → 与最终 summary 自相矛盾 |
| 4 | 同脚本 L306（最终 summary 字典） | `"train_crop": "head"` → **硬编码字面量，即错误来源** |
| 5 | 三个训练日志 `logs/train_seed4*.log` | `[划分] ... 原始解码 | 训练随机起点 / 验证固定头部` |
| 6 | `config_snapshot.yaml` | `data.crop: head` —— 该字段被 B 组脚本原样拷贝，但**未被数据集使用** |
| 7 | 行为验证 `preflight.json` | 同一文件连续两次取样：头部裁剪 20/20 相同，随机裁剪 **19/20 不同** |
| 8 | `training_crop_statistics.csv` | 随机起点分布（RNG 回放统计，非逐样本记录） |

## 3. 更正原因

`run_summary.json` 的 `train_crop` 不是从数据集实例读取，而是脚本末尾 summary 字典中的**静态字面量**（L306），
在派生 B 组脚本时未同步修改；而同一脚本的划分记录（L220）与日志（L5 证据）已正确写为 random。
`config_snapshot.yaml` 中的 `data.crop: head` 同理——它是基础配置的拷贝，B 组通过更换数据集类实现随机裁剪，
没有回写该字段（`RandomCropAudioDataset` 的 `crop_mode` 参数优先，配置字段被忽略）。

## 4. 影响评估

| 项 | 是否受影响 | 说明 |
|---|---|---|
| 模型权重 | **否** | 权重只由数据集实例决定，与元数据字段无关 |
| 验证/测试指标 | **否** | 评估脚本独立构造推理管线，不读 `train_crop` |
| 实验结论（随机裁剪有效） | **否** | 证据来自数据集类与日志，不依赖该字段 |
| 复现实验 | **是（需注意）** | 若有人按 `run_summary` 复现，会误用 head 裁剪 |

## 5. 处置

- **不修改**原始 `run_summary.json`（遵守“不覆盖历史产物”）；
- 以本文件作为**勘误声明**，引用时以 L220 / 日志 / 数据集类为准；
- 后续新实验的 summary 应改为从 `dataset.crop_mode` 读取，而不是写死字面量。

## 6. 附带修正：文档表述

| 文件 | 原表述 | 改为 |
|---|---|---|
| `final_model_comparison/data_provenance_and_limitations.md` | “使 Perch 系指标被系统性抬高” | “存在潜在预训练数据重叠风险，尚未确认具体测试录音是否进入 Perch 预训练集” |
| `final_model_comparison/model_comparison_report.md` | 同上表述 | 同上 |

