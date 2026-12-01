# -*- coding: utf-8 -*-
"""记录修改前的预测基线（用于可视化改动后的回归比对）。"""
import json, sys, os, hashlib
from pathlib import Path
import numpy as np

ROOT = Path(r"D:\Projects\MambaBird")
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "web_app"))
os.chdir(ROOT)

FILES = [
    "comsan/XC721325.ogg",      # 18.5 s
    "comkin1/XC397189.ogg",     # 6.7 s
    "grewar3/XC182937.ogg",     # 123 s
]
M0 = ROOT / "outputs/v5_raw_pipeline_ab/runs/v5_182cls_m0-specaug-headraw_s42_20261123_135156"
FA = ROOT / "outputs/v5_fa2/runs/V5_FA2_LNRF_seed42_m0lnrf_s42_20261123_163105"


def main():
    from backend.services.model_service import model_service
    for m in model_service.models.values():
        m.load()
    out = {"checkpoints": {}, "predictions": {}}
    for tag, run in (("v5_m0_specaug", M0), ("v5_fa2_lnrf", FA)):
        p = run / "checkpoints/best.pt"
        out["checkpoints"][tag] = hashlib.sha256(p.read_bytes()).hexdigest()
    audio = ROOT / "data_raw/birdclef2024/train_audio"
    for rel in FILES:
        rec = {}
        for name in ("v5_m0_specaug", "v5_fa2_lnrf"):
            r = model_service.predict(audio / rel, name)
            rec[name] = {"top5": [(t["label"], round(t["confidence"], 6)) for t in r["top5"]],
                         "num_windows": r["num_windows"],
                         "windows": [round(w["top5"][0]["confidence"], 6) for w in r["windows"]],
                         "window_labels": [w["top5"][0]["label"] for w in r["windows"]]}
        out["predictions"][rel] = rec
        print(f"  {rel}: " + " | ".join(
            f"{k}={v['top5'][0][0]}({v['top5'][0][1]:.4f})" for k, v in rec.items()))
    p = ROOT / "outputs/v5_showcase/summary/prediction_baseline_before_viz.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n基线已保存: {p}")


if __name__ == "__main__":
    main()
