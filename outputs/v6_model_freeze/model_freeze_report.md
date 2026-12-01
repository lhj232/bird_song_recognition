# 六模型冻结报告

生成时间：2026-11-25 07:06 ｜ **未修改任何 checkpoint、未训练**

## 1. 结论

- 六个 FA2 模型（A/B × seed 42/43/44）**全部冻结成功**；
- 6/6 SHA256 与上一阶段记录**逐一匹配**；6/6 `strict=True` 加载成功；
- `state_dict` 键结构完全一致（同一键哈希），参数量均为 **507,248**；
- 记录 epoch 与 checkpoint 内 epoch 全部一致（26, 28, 18, 29, 20, 29）；
- LogMel / LNRF / SpecAugment 配置逐项一致（见 manifest 的 config 字段）。

## 2. 清单

| 组 | seed | epoch | 训练时 val F1(182) | 参数 | 严格加载 | β | SHA256 前 16 |
|---|---:|---:|---:|---:|---|---:|---|
| A | 42 | 26 | 37.03% | 507,248 | ✅ | 2.5157 | `aabcbd0bde930e66` |
| B | 42 | 28 | 37.51% | 507,248 | ✅ | 2.5323 | `171038164da3b21e` |
| A | 43 | 18 | 36.66% | 507,248 | ✅ | 2.5757 | `d1db79dfbe9a5c7e` |
| B | 43 | 29 | 36.71% | 507,248 | ✅ | 2.6113 | `6d463bc7285dd4ac` |
| A | 44 | 20 | 37.83% | 507,248 | ✅ | 2.6208 | `0da03813e0609bce` |
| B | 44 | 29 | 38.18% | 507,248 | ✅ | 2.5589 | `a3dda5413abb2b2d` |

## 3. 冻结定义

- 冻结 = **不再训练、不再调参、不再选择**；权重文件保持只读；
- 后续测试集评估**只能使用本清单中的 SHA256**，任何哈希变化都视为冻结被破坏；
- FA2-RandomCrop（B 组）为**优先候选**；FA2-HeadCrop（A 组）保留为对照，不删除。

## 4. 配置文件一致性（抽样）

- frontend：`{"type": "logmel", "n_mels": 128, "n_fft": 1024, "hop_length": 320, "win_length": 1024, "fmin": 0, "fmax": 16000}`
- specaugment：`{"enabled": true, "time_masks": 2, "time_width": 20, "freq_masks": 2, "freq_width": 16, "fill": "mean"}`
- LNRF：`{"channels": 8, "kernel": 5, "beta_init": 1.0, "norm": "fixed", "pad_mode": "replicate"}`

