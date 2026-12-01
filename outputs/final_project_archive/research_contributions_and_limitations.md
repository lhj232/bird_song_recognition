# 研究贡献与局限

生成时间：2026-11-25

## 1. 真实完成的贡献（有代码与实验证据）

| 贡献 | 证据 | 状态 |
|---|---|---|
| **Mamba 主干声学模型** | `mambabird/v5/freq_nonlinear.py`（M0LNRFModel），507,248 参数从零训练 | ✅ 已实现并用于最终模型 |
| **FA2-LNRF 局部频率非线性残差分支** | 同上；M0→FA2 消融：清洁验证 F1 39.08→41.07 | ✅ 已实现并验证 |
| **SpecAugment 数据增强** | `mambabird/v5/specaugment.py`，训练期生效、eval 关闭 | ✅ 已实现 |
| **随机时间裁剪训练策略** | `mambabird/v5/random_crop.py` + 三种子消融 | ✅ 已实现并验证（+2.82 pp 验证，+0.38 pp 测试） |
| **五窗口推理与概率平均** | 评估脚本；头尾差 6.55 pp → 平均后 +7.0 pp | ✅ 已实现 |
| **Perch 迁移学习对比** | 冻结 ONNX + 883k MLP 头，三种子复现 | ✅ 已实现（对照，非自主编码器） |
| **WABAD 外部独立评估** | 1,548 窗 / 30 物种 / 三站点 cmAP-AUROC | ✅ 已完成 |

## 2. 代码中存在但**未进入最终模型**的模块（不得声称已生效）

| 模块 | 代码 | 是否用于最终模型 | 正确表述 |
|---|---|---|---|
| 拓扑特征分支（持续同调 → PI → TopologyEncoder → FiLM） | `mambabird/topology/`、`models/topology_fusion.py`、`v5/models.py` | ❌ 最终模型 `model.type: m0`、`topo_control: none` | “探索过拓扑特征分支（M1/M2 消融），最终模型未采用” |
| mCAF 可学习前端 | `mambabird/frontend/mcaf/__init__.py`（仅占位） | ❌ registry 中已注释 | “仅预留接口，未实现” |

## 3. **不存在**的模块（禁止出现在任何材料中）

| 说法 | 事实 |
|---|---|
| 拓扑损失（topological loss） | 代码中**无** `topo_loss`；只有拓扑**特征融合**，没有把拓扑项写进损失函数 |
| 知识蒸馏 | 全库检索 `distill` **0 命中** |
| 模型量化 | 仅有 `cached_int16_quantization`（波形缓存）与 PI 量化消融脚本，**无模型量化** |
| mCAF 模块 | 仅空 `__init__.py`，未注册、未训练 |

## 4. 局限

| 项 | 说明 |
|---|---|
| 单一主数据集 | 主结果基于 BirdCLEF2024；外部仅 WABAD 三站点（30 物种） |
| 验证集非独立 | best epoch 依据验证集选择，验证数字偏乐观 |
| 随机裁剪证据强度 | 验证集 3 seed p=0.066；测试集 +0.38 pp、CI 跨 0 |
| 测试集一次性 | 已使用一次，不可再用于选择 |
| Perch 同源风险 | Perch 预训练含 XC，BirdCLEF 全来自 XC；精确重叠未知 |
| WABAD 标签 | 目标物种强标注，未标注鸟种存在假阴性；`annotated_no_target_event` ≠ 无鸟声 |
| PITI 16 kHz | 升采样不恢复 8–16 kHz |
| POZO | 仅 1 物种 ≥5 正样本，探索性 |
