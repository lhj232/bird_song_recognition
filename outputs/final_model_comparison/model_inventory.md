# 模型与检查点清单（model_inventory）

生成时间：2026-11-25 ｜ 全部来自实际文件，SHA256 为本次重新计算

## 1. 检查点

| 模型 | 路径 | 大小 | SHA256 |
|---|---|---:|---|
| FA2-A42 | `outputs\v5_fa2\runs\V5_FA2_LNRF_seed42_m0lnrf_s42_20261123_163105\checkpoints\best.pt` | 6264.1 KB | `aabcbd0bde930e6654d5af09…` |
| FA2-B42 | `outputs\v6_fa2_randomcrop\runs\V5_FA2_RANDCROP_m0lnrf_s42_20261124_204936\checkpoints\best.pt` | 6264.1 KB | `171038164da3b21e5a6d9667…` |
| FA2-B43 | `outputs\v6_fa2_randomcrop\runs\V5_FA2_RANDCROP_m0lnrf_s43_20261124_210631\checkpoints\best.pt` | 6264.1 KB | `6d463bc7285dd4acce2fd13d…` |
| FA2-B44 | `outputs\v6_fa2_randomcrop\runs\V5_FA2_RANDCROP_m0lnrf_s44_20261124_212456\checkpoints\best.pt` | 6264.1 KB | `a3dda5413abb2b2d7c25edba…` |
| perch_mlp_seed42 | `outputs\v6_perch_fusion\replication\perch_mlp_seed42.pt` | 3453.7 KB | `7b3ebf600d89c71cc3db5ce5…` |
| perch_fusion_seed42 | `outputs\v6_perch_fusion\replication\perch_fusion_seed42.pt` | 1870.5 KB | `651f415796d759f20cd75159…` |
| perch_mlp_seed43 | `outputs\v6_perch_fusion\replication\perch_mlp_seed43.pt` | 3453.7 KB | `c9a83ffdb8f89954b4f479d6…` |
| perch_fusion_seed43 | `outputs\v6_perch_fusion\replication\perch_fusion_seed43.pt` | 1870.5 KB | `5cfe2af2892ea6fb5db00ae8…` |
| perch_mlp_seed44 | `outputs\v6_perch_fusion\replication\perch_mlp_seed44.pt` | 3453.7 KB | `830d89ba2ae5b50a2d689c3d…` |
| perch_fusion_seed44 | `outputs\v6_perch_fusion\replication\perch_fusion_seed44.pt` | 1870.5 KB | `b6259d046058cb3c3f9f953b…` |
| perch_v2_onnx | `outputs\v6_perch_fusion\third_party\perch_v2_embedding_only.onnx` | 44066.1 KB | `26ec3494adc6aa693824f5cd…` |

## 2. 参数量与结构

| 模型 | 参数量 | 说明 |
|---|---:|---|
| FA2（A42/B42/B43/B44） | 507,248 | Mamba 主干 + LNRF 频率非线性 + 182 类头，全部参数自训 |
| Perch-MLP | 883,382 | 仅 MLP 头（1536→512→182）可训练；Perch 编码器冻结 |
| Mamba+Perch Fusion | 984,872 | 头 477,624 可训练 + 冻结 Mamba 507,248 |
| Perch 2.0 编码器（ONNX） | 未统计（外部模型） | 43.03 MB，输入 160,000 采样点 → 1536 维嵌入 |

## 3. 训练产物与日志

| 模型 | epoch（best） | 训练耗时 | 峰值显存 |
|---|---:|---:|---:|
| FA2-A42 | 26 | 16.7 min | 610 MB |
| FA2-A43 | 18 | 29.7 min | 610 MB |
| FA2-A44 | 20 | 29.9 min | 610 MB |
| FA2-B42 | 28 | 16.7 min | 610 MB |
| FA2-B43 | 29 | 18.2 min | 610 MB |
| FA2-B44 | 29 | 16.8 min | 610 MB |
| Perch-MLP（每种子） | 11 / 23 / 19 | 8.6–8.9 s | 未记录 |
| Fusion（每种子） | 21 / 29 / 12 | 9.5–9.6 s | 未记录 |

> Perch/Fusion 训练在**预提取的冻结嵌入**上进行（19,567×1536），故耗时为秒级，与 FA2 的端到端训练（分钟级）不可直接比较。

## 4. 记录一致性问题（审计发现）

| 项 | 发现 | 影响 |
|---|---|---|
| B42–B44 的 `run_summary.json` 中 `train_crop` 写为 `head` | 实际训练用的是 `RandomCropAudioDataset(crop_mode="random")` | **仅为元数据记录错误**，不影响权重与评估；但引用配置时须注意 |
| Perch/Fusion 无测试集产物 | 仅有 `val` 概率与指标 | 不能与 FA2 的测试成绩并列 |

