# -*- coding: utf-8 -*-
"""读取 M0 参数量与冻结清单条目（供文档引用）。"""
import json
from pathlib import Path

import torch

R = Path(r"D:\Projects\MambaBird")
p = R / "outputs/v5_raw_pipeline_ab/runs/v5_182cls_m0-specaug-headraw_s42_20261123_135156/checkpoints/best.pt"
st = torch.load(p, map_location="cpu", weights_only=False)
sd = st["model_state_dict"]
print("M0 params:", sum(v.numel() for v in sd.values() if hasattr(v, "numel")))
print("M0 epoch:", st.get("epoch"), "keys:", len(sd))

cfg = json.loads((R / "outputs/external_validation/wabad_final_report_v2/bootstrap_config.json").read_text(encoding="utf-8"))
print("bootstrap_config keys:", list(cfg)[:8])

fa = R / "outputs/external_validation/wabad_final_report_v2/experiment_freeze_artifacts.csv"
print("freeze csv lines:", len(fa.read_text(encoding="utf-8").splitlines()) - 1)
