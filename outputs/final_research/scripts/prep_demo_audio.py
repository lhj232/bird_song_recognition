# -*- coding: utf-8 -*-
"""准备手册演示音频，并检查五模型在短样本上的一致性。"""
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

R = Path(r"D:\Projects\MambaBird")
OUT = R / "outputs/final_research/demo_audio"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(R / "web_app"))
sys.path.insert(0, str(R))
from backend.services.model_service import model_service  # noqa: E402

picks = json.loads((R / "outputs/final_research/manual_assets/picks.json").read_text(encoding="utf-8"))
short = picks["short"]
long_ = picks["long"]

names = ["demo1_rorpar.ogg", "demo2_comsan.ogg", "demo3_woosan.ogg"]
for rec, nm in zip(short, names):
    shutil.copy(rec["file"], OUT / nm)
    rec["demo_name"] = nm
for rec in long_:
    nm = "demo_long_houspa.ogg"
    shutil.copy(rec["file"], OUT / nm)
    rec["demo_name"] = nm

model_service.load_all()
MODELS = ["v5_m0_specaug", "v5_fa2_lnrf", "v6_fa2_randomcrop", "perch_mlp_s42", "perch_fusion_s42"]
rows = []
for rec in short:
    p = OUT / rec["demo_name"]
    for m in MODELS:
        r = model_service.predict(p, m)
        top1 = r["top5"][0]
        rows.append({"demo": rec["demo_name"], "true": rec["species_dir"], "model": m,
                     "top1": top1["label"], "conf": round(float(top1["confidence"]), 4),
                     "windows": r["num_windows"], "ms": r.get("inference_ms")})
df = pd.DataFrame(rows)
df.to_csv(R / "outputs/final_research/manual_assets/five_model_check.csv", index=False, encoding="utf-8-sig")
print(df.pivot_table(index=["demo", "true"], columns="model", values="top1", aggfunc="first").to_string())
print()
print(df.pivot_table(index="demo", columns="model", values="conf", aggfunc="first").round(3).to_string())
(OUT / "picks_manifest.json").write_text(json.dumps({"short": short, "long": long_}, ensure_ascii=False, indent=2), encoding="utf-8")
for p in sorted(OUT.glob("*.ogg")):
    print(f"  {p.name:28s} {p.stat().st_size/1024:8.1f} KB")
