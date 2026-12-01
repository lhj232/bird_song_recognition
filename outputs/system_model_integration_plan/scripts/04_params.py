# -*- coding: utf-8 -*-
"""核对 M0 / A42 / B42 的真实参数量（构建模型后统计）。"""
import json
import sys
from pathlib import Path

import torch
import yaml

R = Path(r"D:\Projects\MambaBird")
sys.path.insert(0, str(R))
from mambabird.v5.deploy import build_fa2_model  # noqa: E402
from mambabird.v5.specaugment import SpecAugModel  # noqa: E402

M0 = R / "outputs/v5_raw_pipeline_ab/runs/v5_182cls_m0-specaug-headraw_s42_20261123_135156"
A42 = R / "outputs/v5_fa2/runs/V5_FA2_LNRF_seed42_m0lnrf_s42_20261123_163105"
B42 = R / "outputs/v6_fa2_randomcrop/runs/V5_FA2_RANDCROP_m0lnrf_s42_20261124_204936"

cfg_m = yaml.safe_load((M0 / "config_snapshot.yaml").read_text(encoding="utf-8"))
m0 = SpecAugModel(cfg_m, num_classes=182)
print("M0  model params:", sum(p.numel() for p in m0.parameters()))
sd = torch.load(M0 / "checkpoints/best.pt", map_location="cpu", weights_only=False)["model_state_dict"]
print("M0  state_dict numel:", sum(v.numel() for v in sd.values() if hasattr(v, "numel")))

for name, d in (("A42", A42), ("B42", B42)):
    m = build_fa2_model(d / "config_snapshot.yaml", num_classes=182)
    print(f"{name} model params:", sum(p.numel() for p in m.parameters()))

# 输出维度与类别顺序
print("M0 out:", m0(torch.randn(1, 160000))[0].shape if False else "skip")
print("M0 classifier out_features:", [l for l in m0.modules() if isinstance(l, torch.nn.Linear)][-1].out_features)
