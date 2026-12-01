# -*- coding: utf-8 -*-
"""阶段1 冒烟测试：默认模型 B42 端到端识别 1 条 WABAD 音频（系统推理，非评估）。"""
import sys
import time
from pathlib import Path

R = Path(r"D:\Projects\MambaBird")
sys.path.insert(0, str(R / "web_app"))
sys.path.insert(0, str(R))

from backend.services.model_service import model_service  # noqa: E402

wav = R / "outputs/external_validation/wabad_pilot_3sites/POZO/Recordings/POZO_20220216_074500.wav"
if not wav.is_file():
    cands = list((R / "outputs/external_validation/wabad_pilot_3sites/POZO/Recordings").glob("*.wav"))
    wav = cands[0]
print("audio:", wav.name)

model_service.load_all()
for name in ("v6_fa2_randomcrop", "v5_fa2_lnrf"):
    t0 = time.time()
    r = model_service.predict(wav, name)
    dt = (time.time() - t0) * 1000
    print(f"\n{name}: {r['display_name']} | windows={r['num_windows']} | {dt:.0f} ms")
    for x in r["top5"][:3]:
        print(f"   {x['label']:10s} {x['confidence']:.4f}")
