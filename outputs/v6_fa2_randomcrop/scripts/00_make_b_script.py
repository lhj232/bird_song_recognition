# -*- coding: utf-8 -*-
"""由 scripts/v5/train_fa2.py 派生 B 组入口：训练集随机起点裁剪（其余完全一致）。

仅三处差异（其余逐行保留）：
  1. EXP_NAME → V5_FA2_RANDCROP
  2. --out-root 默认 outputs/v6_fa2_randomcrop/runs
  3. 训练集数据集 HeadCropAudioDataset → RandomCropAudioDataset(crop_mode="random")
     （验证集仍用 HeadCropAudioDataset，保证验证口径与 A 组一致）
"""
import re
from pathlib import Path

SRC = Path(r"D:\Projects\MambaBird\scripts\v5\train_fa2.py")
DST = Path(r"D:\Projects\MambaBird\scripts\v5\train_fa2_randomcrop.py")

t = SRC.read_text(encoding="utf-8")

t = t.replace('EXP_NAME = "V5_FA2_LNRF_seed42"', 'EXP_NAME = "V5_FA2_RANDCROP"', 1)
t = t.replace('ap.add_argument("--out-root", default="outputs/v5_fa2/runs")',
              'ap.add_argument("--out-root", default="outputs/v6_fa2_randomcrop/runs")', 1)
t = t.replace('from mambabird.v5.random_crop import HeadCropAudioDataset, make_worker_init',
              'from mambabird.v5.random_crop import HeadCropAudioDataset, RandomCropAudioDataset, make_worker_init', 1)

old_train = "    tr_ds = HeadCropAudioDataset(tr, audio_root, fc, lc, l2i, N, sr, seed)"
new_train = "    tr_ds = RandomCropAudioDataset(tr, audio_root, fc, lc, l2i, N, sr, seed, crop_mode=\"random\")"
assert old_train in t, "训练集构造行未找到"
t = t.replace(old_train, new_train, 1)

# 记录：训练集裁剪模式写入划分记录
t = t.replace('"pipeline": "raw_decode", "train_crop": "head", "val_crop": "head"}',
              '"pipeline": "raw_decode", "train_crop": "random", "val_crop": "head"}', 1)
t = t.replace('原始解码 | 固定头部', '原始解码 | 训练随机起点 / 验证固定头部', 1)

DST.write_text(t, encoding="utf-8")
print("written:", DST)
print("  checks:",
      'RandomCropAudioDataset(tr' in t,
      t.count("crop_mode=\"random\"") == 1,
      'EXP_NAME = "V5_FA2_RANDCROP"' in t)
