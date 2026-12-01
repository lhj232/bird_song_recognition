# -*- coding: utf-8 -*-
"""修正 T8：服务端整段概率 = 各窗口概率均值；逐窗 Top-1 与冻结数据逐窗比对。"""
import json
import sys
from pathlib import Path

import numpy as np

R = Path(r"D:\Projects\MambaBird")
sys.path.insert(0, str(R / "web_app"))
sys.path.insert(0, str(R))
from backend.services.model_service import model_service  # noqa: E402

OUT = R / "outputs/final_research"
D = R / "outputs/external_validation/wabad_pilot_3sites/DONG/Recordings/DONG_20210303_063000.wav"
Z = R / "outputs/external_validation/wabad_temporal_stability_v1/unified_window_predictions.npz"
MODELS = ["v5_m0_specaug", "v5_fa2_lnrf", "v6_fa2_randomcrop", "perch_mlp_s42", "perch_fusion_s42"]


def main():
    label_map = json.loads((R / "outputs/v6_perch_fusion/features/label_map.json").read_text(encoding="utf-8"))
    z = np.load(Z, allow_pickle=True)
    mask = np.array([Path(str(x)).name == D.name for x in z["recording_id"]])
    starts = z["window_start"][mask]
    order = np.argsort(starts)
    model_service.load_all()
    res = {}
    for m in MODELS:
        frozen = z[m][mask][order].astype(np.float32)
        r = model_service.predict(D, m)
        probs = np.array(r["probs"], dtype=np.float32)
        expected = frozen.mean(0)
        # 逐窗 top1 一致性
        svc_tops = [w["top5"][0]["label"] for w in r["windows"]]
        frz_tops = [label_map[int(i)] for i in frozen.argmax(1)]
        agree = sum(1 for a, b in zip(svc_tops, frz_tops) if a == b)
        res[m] = {"n_windows": r["num_windows"],
                  "aggregate_max_abs_diff": round(float(np.abs(probs - expected).max()), 6),
                  "per_window_top1_agree": f"{agree}/{len(frz_tops)}",
                  "starts_match": bool(np.allclose([w["start"] for w in r["windows"]], starts[order], atol=1e-3))}
    (OUT / "acceptance_protocol_check.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
