# -*- coding: utf-8 -*-
"""为手册演示挑选高置信度且 Top-1 正确的 BirdCLEF 训练音频。"""
import json
import random
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

R = Path(r"D:\Projects\MambaBird")
OUT = R / "outputs" / "final_research" / "demo_audio"
OUT.mkdir(parents=True, exist_ok=True)
MANIFEST = R / "outputs/final_research/manual_assets"
MANIFEST.mkdir(parents=True, exist_ok=True)

import sys
sys.path.insert(0, str(R / "web_app"))
sys.path.insert(0, str(R))
from backend.services.model_service import model_service  # noqa: E402

TRAIN = R / "data_raw/birdclef2024/train_audio"
meta = R / "data_raw/birdclef2024/train_metadata.csv"
import pandas as pd
df = pd.read_csv(meta)
files = list(TRAIN.rglob("*.ogg"))
random.seed(7)
random.shuffle(files)
cands = files[:90]

model_service.load_all()
rows = []
for p in cands:
    try:
        dur = sf.info(str(p)).duration
        if dur < 4:
            continue
        r = model_service.predict(p, "v6_fa2_randomcrop")
        top1 = r["top5"][0]
        label = p.parent.name
        rows.append({"file": str(p), "species_dir": label, "duration": round(float(dur), 1),
                     "top1": top1["label"], "conf": round(float(top1["confidence"]), 4),
                     "correct": top1["label"] == label})
    except Exception as e:
        rows.append({"file": str(p), "error": str(e)[:100]})

dfr = pd.DataFrame(rows).sort_values("conf", ascending=False)
dfr.to_csv(MANIFEST / "audio_candidates.csv", index=False, encoding="utf-8-sig")
print(dfr.head(20).to_string(index=False))
# 选短音频（4-20s，正确，高置信）与长音频（>=40s，正确）
short = dfr[(dfr.get("correct") == True) & (dfr.duration.between(5, 20))].head(3)
long_ = dfr[(dfr.get("correct") == True) & (dfr.duration >= 40)].head(1)
print("\nshort picks:\n", short[["species_dir", "duration", "top1", "conf"]].to_string(index=False))
print("\nlong picks:\n", long_[["species_dir", "duration", "top1", "conf"]].to_string(index=False))
( MANIFEST / "picks.json").write_text(json.dumps({
    "short": short[["file", "species_dir", "duration", "top1", "conf"]].to_dict("records"),
    "long": long_[["file", "species_dir", "duration", "top1", "conf"]].to_dict("records"),
}, ensure_ascii=False, indent=2), encoding="utf-8")
