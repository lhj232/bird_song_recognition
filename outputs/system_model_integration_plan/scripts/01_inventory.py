# -*- coding: utf-8 -*-
"""盘点模型产物、推理代码与系统能力，生成 artifact 清单。"""
import hashlib
import json
import re
from pathlib import Path

import pandas as pd
import torch

R = Path(r"D:\Projects\MambaBird")
OUT = R / "outputs" / "system_model_integration_plan"
OUT.mkdir(parents=True, exist_ok=True)
W = R / "web_app"


def sha(p: Path):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


MODELS = [
    ("M0-SpecAug (A′ seed42)", "M0 基线",
     R / "outputs/v5_raw_pipeline_ab/runs/v5_182cls_m0-specaug-headraw_s42_20261123_135156/checkpoints/best.pt",
     "v5_m0", "head"),
    ("FA2-HeadCrop A42", "随机裁剪消融的固定头部控制组",
     R / "outputs/v5_fa2/runs/V5_FA2_LNRF_seed42_m0lnrf_s42_20261123_163105/checkpoints/best.pt",
     "v5_fa2", "head"),
    ("FA2-RandomCrop B42", "**最终推荐模型**",
     R / "outputs/v6_fa2_randomcrop/runs/V5_FA2_RANDCROP_m0lnrf_s42_20261124_204936/checkpoints/best.pt",
     "v5_fa2", "random"),
    ("FA2-RandomCrop B43", "同架构不同种子（非新架构）",
     R / "outputs/v6_fa2_randomcrop/runs/V5_FA2_RANDCROP_m0lnrf_s43_20261124_210631/checkpoints/best.pt",
     "v5_fa2", "random"),
    ("FA2-RandomCrop B44", "同架构不同种子（非新架构）",
     R / "outputs/v6_fa2_randomcrop/runs/V5_FA2_RANDCROP_m0lnrf_s44_20261124_212456/checkpoints/best.pt",
     "v5_fa2", "random"),
]
for s in (42, 43, 44):
    MODELS.append((f"Perch-MLP seed{s}", "迁移学习对照（Perch 2.0 冻结编码器 + 自研 MLP 头）",
                   R / f"outputs/v6_perch_fusion/replication/perch_mlp_seed{s}.pt", "perch_mlp", "任何"))
    MODELS.append((f"Fusion seed{s}", "融合对照（FA2+Mamba 与 Perch 特征）",
                   R / f"outputs/v6_perch_fusion/replication/perch_fusion_seed{s}.pt", "fusion", "任何"))


def main():
    rows = []
    for name, role, p, build, crop in MODELS:
        rec = {"model": name, "role": role, "checkpoint": str(p.relative_to(R)),
               "exists": p.is_file(), "build_mode": build, "train_crop": crop}
        if p.is_file():
            rec["size_mb"] = round(p.stat().st_size / 1024 / 1024, 2)
            rec["sha256"] = sha(p)
            try:
                st = torch.load(p, map_location="cpu", weights_only=False)
                sd = st.get("model_state_dict", st)
                rec["n_params_in_ckpt"] = int(sum(v.numel() for v in sd.values() if hasattr(v, "numel")))
                rec["epoch"] = st.get("epoch") if isinstance(st, dict) else None
            except Exception as e:  # noqa: BLE001
                rec["load_error"] = str(e)[:100]
        rows.append(rec)
    onnx = R / "outputs/v6_perch_fusion/third_party/perch_v2_embedding_only.onnx"
    rows.append({"model": "Perch 2.0 ONNX 编码器", "role": "第三方冻结编码器（非本项目原创）",
                 "checkpoint": str(onnx.relative_to(R)), "exists": onnx.is_file(),
                 "build_mode": "onnxruntime", "train_crop": "—",
                 "size_mb": round(onnx.stat().st_size / 1024 / 1024, 2) if onnx.is_file() else None,
                 "sha256": sha(onnx) if onnx.is_file() else None})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "model_artifact_inventory.csv", index=False, encoding="utf-8-sig")
    print(df[["model", "exists", "size_mb", "build_mode"]].to_string(index=False))

    # 推理代码存在性
    svc = (W / "backend/services/model_service.py").read_text(encoding="utf-8")
    rec = (W / "backend/routers/recognition.py").read_text(encoding="utf-8")
    cfg = (W / "model_config.py").read_text(encoding="utf-8")
    facts = {
        "registered_models": re.findall(r'"(v5_[a-z0-9_]+)":\s*\{', cfg),
        "default_model": re.search(r'DEFAULT_MODEL\s*=\s*"([^"]+)"', cfg).group(1),
        "build_modes_in_service": sorted(set(re.findall(r'== "(v5_m0|v5_fa2|topology_fusion|legacy_audiomamba|bird_sound_classifier)"', svc))),
        "has_predict": "def predict(" in svc,
        "has_predict_compare": "def predict_compare(" in svc,
        "has_perch_build": "perch" in svc.lower(),
        "has_fusion_build": "fusion" in svc.lower(),
        "window_seconds": re.search(r"WINDOW_SECONDS\s*=\s*([\d.]+)", cfg).group(1),
        "hop_seconds": re.search(r"HOP_SECONDS\s*=\s*([\d.]+)", cfg).group(1),
        "device": re.search(r'DEVICE\s*=\s*"([^"]+)"', cfg).group(1),
        "recognition_routes": sorted(set(re.findall(r'@router\.(get|post)\("([^"]+)"', rec))),
        "frontend_has_compare": "compareAll" in (W / "frontend/src/views/Recognize.vue").read_text(encoding="utf-8"),
    }
    (OUT / "_system_facts.json").write_text(json.dumps(facts, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n", json.dumps(facts, ensure_ascii=False, indent=2)[:1200])


if __name__ == "__main__":
    main()
