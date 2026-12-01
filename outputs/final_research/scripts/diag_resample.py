# -*- coding: utf-8 -*-
"""诊断：服务端与冻结数据集的预测差异是否来自重采样实现（librosa vs resample_poly）。"""
import json
import sys
import urllib.request
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import yaml
from scipy.signal import resample_poly

R = Path(r"D:\Projects\MambaBird")
W = R / "outputs/external_validation"
Z = W / "wabad_temporal_stability_v1/unified_window_predictions.npz"
sys.path.insert(0, str(R))
from mambabird.v5.deploy import build_fa2_model  # noqa: E402

BASE = "http://127.0.0.1:8010"
DONG = W / "wabad_pilot_3sites/DONG/Recordings/DONG_20210303_063000.wav"
_z = np.load(W / "wabad_temporal_stability_v1/unified_window_predictions.npz", allow_pickle=True)
_pozo_name = [str(x) for x, s in zip(_z["recording_id"], _z["site"]) if s == "POZO"][0]
POZO = W / "wabad_pilot_3sites/POZO/Recordings" / _pozo_name
RUN = R / "outputs/v6_fa2_randomcrop/runs/V5_FA2_RANDCROP_m0lnrf_s42_20261124_204936"


def offline_probs(path, mode):
    y, sr = sf.read(str(path), always_2d=False)
    if y.ndim > 1:
        y = y.mean(1)
    y = y.astype(np.float32)
    if sr != 32000:
        if mode == "poly":
            g = gcd(int(sr), 32000)
            y = resample_poly(y, 32000 // g, int(sr) // g).astype(np.float32)
        else:
            import librosa
            y = librosa.resample(y, orig_sr=sr, target_sr=32000)
    m = build_fa2_model(RUN / "config_snapshot.yaml", num_classes=182).cuda().eval()
    m.load_state_dict(torch.load(str(RUN / "checkpoints/best.pt"), map_location="cpu", weights_only=False)["model_state_dict"])
    probs = []
    for s in range(0, len(y) - 160000 + 1, 80000):
        xb = torch.from_numpy(y[s:s + 160000]).float().unsqueeze(0).cuda()
        with torch.inference_mode():
            probs.append(torch.softmax(m(xb, None).float(), 1).cpu().numpy()[0])
    return np.stack(probs)


def main():
    z = np.load(Z, allow_pickle=True)
    out = {}
    # POZO 32k：无重采样
    rec = POZO.name
    mask = np.array([Path(str(x)).name == rec for x in z["recording_id"]])
    frozen = z["v6_fa2_randomcrop"][mask].astype(np.float32)
    with open(POZO, "rb") as f:
        content = f.read()
    boundary = "----diag"
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{rec}\"\r\n"
            f"Content-Type: audio/wav\r\n\r\n").encode() + content + b"\r\n" + \
           f"--{boundary}\r\nContent-Disposition: form-data; name=\"model_name\"\r\n\r\nv6_fa2_randomcrop\r\n".encode() + \
           f"--{boundary}--\r\n".encode()
    req = urllib.request.Request(BASE + "/api/recognition/predict", data=body,
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}, method="POST")
    out["pozo_service_status_note"] = "需要登录；此处仅比较离线两种重采样"
    # 离线：POZO 32k 直接
    p32 = offline_probs(POZO, "none")
    out["pozo_32k_offline_vs_frozen"] = float(np.abs(p32 - frozen).max())
    # DONG 48k：poly vs librosa
    pp = offline_probs(DONG, "poly")
    mask_d = np.array([Path(str(x)).name == DONG.name for x in z["recording_id"]])
    fd = z["v6_fa2_randomcrop"][mask_d].astype(np.float32)
    out["dong_poly_vs_frozen"] = float(np.abs(pp - fd).max())
    pl = offline_probs(DONG, "librosa")
    out["dong_librosa_vs_frozen"] = float(np.abs(pl - fd).max())
    out["dong_poly_vs_librosa"] = float(np.abs(pp - pl).max())
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
