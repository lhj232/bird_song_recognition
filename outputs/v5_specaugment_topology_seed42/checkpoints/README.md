# checkpoints 说明

本轮四组的最佳权重保存在各自的实验目录中（未在本目录重复拷贝，避免 25 MB 冗余）：

- A (M0+SpecAug):   D:\Projects\MambaBird\experiments_v5\v5_182cls_m0-specaug_s42_20261122_153246\checkpoints\best.pt
- B (M1+SpecAug):   D:\Projects\MambaBird\outputs\v5_specaugment_topology_seed42\runs\v5_182cls_m1-normal_s42_20261122_180023\checkpoints\best.pt
- C (M2-normal):    D:\Projects\MambaBird\outputs\v5_specaugment_topology_seed42\runs\v5_182cls_m2-normal_s42_20261122_182145\checkpoints\best.pt
- D (M2-shuffle):   report\checkpoints\best.pt

每组同时保留 last.pt。所有训练均在 467-488 MB 显存内完成，无 OOM。
