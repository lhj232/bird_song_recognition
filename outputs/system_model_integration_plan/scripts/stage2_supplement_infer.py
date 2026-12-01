# -*- coding: utf-8 -*-
"""补充证据：在指定环境下对五路线各推理一次（独立样例音频，非正式测试集）。"""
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
SRC = R / "data_raw/birdclef2024/unlabeled_soundscapes/1000308629.ogg"
CLIP = TMP / "supp_20s.wav"
NAMES = ["v5_m0_specaug", "v5_fa2_lnrf", "v6_fa2_randomcrop", "perch_mlp_s42", "perch_fusion_s42"]


def main(tag: str):
    import torch
    from backend.services.model_service import model_service

    if not CLIP.is_file():
        y, sr = sf.read(str(SRC), always_2d=False)
        if y.ndim > 1:
            y = y.mean(1)
        sf.write(str(CLIP), y[: 20 * sr].astype(np.float32), sr)

    t0 = time.time()
    model_service.load_all()
    load_s = time.time() - t0

    rows = {}
    for name in NAMES:
        entry = {"loaded": model_service.is_loaded(name)}
        t = time.time()
        try:
            r = model_service.predict(CLIP, name)
            entry.update({
                "ok": True,
                "top1": r["top5"][0]["label"],
                "top1_conf": round(float(r["top5"][0]["confidence"]), 4),
                "top5": [x["label"] for x in r["top5"]],
                "n_classes": len(r["probs"]),
                "probs_finite": bool(np.all(np.isfinite(np.array(r["probs"], dtype=float)))),
                "probs_sum": round(float(sum(r["probs"])), 5),
                "n_windows": r["num_windows"],
                "device": r["device"],
                "inference_ms": r.get("inference_ms"),
                "total_ms": round((time.time() - t) * 1000, 1),
            })
        except Exception as e:  # noqa: BLE001
            entry.update({"ok": False, "error": f"{type(e).__name__}: {e}",
                          "total_ms": round((time.time() - t) * 1000, 1)})
        rows[name] = entry

    res = {"env_tag": tag, "python": sys.version.split()[0], "executable": sys.executable,
           "audio": SRC.name, "clip_seconds": 20, "load_all_seconds": round(load_s, 2),
           "torch": torch.__version__, "cuda": torch.cuda.is_available(),
           "models": rows}
    try:
        import onnxruntime
        res["onnxruntime"] = onnxruntime.__version__
    except Exception:
        res["onnxruntime"] = "MISSING"
    path = OUT / f"stage2_supplement_inference_{tag}.json"
    path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2)[:2500])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "unknown")
