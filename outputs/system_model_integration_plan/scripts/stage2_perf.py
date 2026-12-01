# -*- coding: utf-8 -*-
"""阶段2 性能测量：冷启动、懒加载耗时、首次/预热推理（5 s 片段）。"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

R = Path(r"D:\Projects\MambaBird")
sys.path.insert(0, str(R / "web_app"))
sys.path.insert(0, str(R))
OUT = R / "outputs" / "system_model_integration_plan"
TMP = OUT / "tmp"
TMP.mkdir(parents=True, exist_ok=True)
SRC = R / "data_raw/birdclef2024/unlabeled_soundscapes/1000170626.ogg"


def main():
    import torch
    from backend.services.model_service import model_service

    y, sr = sf.read(str(SRC), always_2d=False)
    if y.ndim > 1:
        y = y.mean(1)
    clip = TMP / "smoke_5s.wav"
    sf.write(str(clip), y[: 5 * sr].astype(np.float32), sr)

    t = time.time(); model_service.load_all(); cold = time.time() - t
    res = {"cold_load_all_s": round(cold, 2)}

    for name in ("perch_mlp_s42", "perch_fusion_s42"):
        a = model_service.models[name]._adapter
        t = time.time(); a.ensure_loaded(); res[f"{name}_lazy_load_s"] = round(time.time() - t, 2)

    for name in ("v5_m0_specaug", "v5_fa2_lnrf", "v6_fa2_randomcrop", "perch_mlp_s42", "perch_fusion_s42"):
        t = time.time(); r1 = model_service.predict(clip, name); first = (time.time() - t) * 1000
        t = time.time(); r2 = model_service.predict(clip, name); warm = (time.time() - t) * 1000
        res[name] = {"first_ms": round(first, 1), "warm_ms": round(warm, 1),
                     "num_windows": r1["num_windows"],
                     "top1": r1["top5"][0]["label"],
                     "device": r1["device"]}

    if torch.cuda.is_available():
        res["gpu_peak_mb"] = round(torch.cuda.max_memory_allocated() / 1024 / 1024, 1)
        res["gpu_name"] = torch.cuda.get_device_name(0)
    try:
        import psutil
        p = psutil.Process()
        res["rss_mb"] = round(p.memory_info().rss / 1024 / 1024, 1)
    except Exception:
        pass
    (OUT / "stage2_performance.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
