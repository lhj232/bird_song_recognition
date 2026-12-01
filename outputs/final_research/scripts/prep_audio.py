# -*- coding: utf-8 -*-
"""准备验收测试音频：WAV/FLAC/OGG/MP3 与 180 s 长音频。"""
from pathlib import Path

import numpy as np
import soundfile as sf

R = Path(r"D:\Projects\MambaBird")
TMP = R / "outputs" / "final_research" / "test_audio"
TMP.mkdir(parents=True, exist_ok=True)
SRC20 = R / "outputs/system_model_integration_plan/tmp/supp_20s.wav"
OGG = R / "data_raw/birdclef2024/unlabeled_soundscapes/1000170626.ogg"

y, sr = sf.read(str(SRC20), always_2d=False)
if y.ndim > 1:
    y = y.mean(1)
print("src:", y.shape, sr)

# FLAC
sf.write(str(TMP / "sample_20s.flac"), y.astype(np.float32), sr, format="FLAC")
# MP3（若 libsndfile 支持写）
mp3_ok = True
try:
    sf.write(str(TMP / "sample_20s.mp3"), y.astype(np.float32), sr, format="MP3")
except Exception as e:  # noqa: BLE001
    mp3_ok = False
    print("MP3 write failed:", e)
print("mp3 written:", (TMP / "sample_20s.mp3").is_file(), mp3_ok)

# 180 s 长音频：3×60 s 拼接（OGG 解码）
yo, sro = sf.read(str(OGG), always_2d=False)
if yo.ndim > 1:
    yo = yo.mean(1)
if sro != 32000:
    import librosa
    yo = librosa.resample(np.asarray(yo, np.float32), orig_sr=sro, target_sr=32000)
long = np.concatenate([yo[: 60 * 32000]] * 3)
sf.write(str(TMP / "long_180s.wav"), long, 32000, subtype="PCM_16")
print("long:", long.shape, 32000, "->", len(long) / 32000, "s")
for p in sorted(TMP.iterdir()):
    print(f"  {p.name:22s} {p.stat().st_size/1024/1024:6.2f} MB")
