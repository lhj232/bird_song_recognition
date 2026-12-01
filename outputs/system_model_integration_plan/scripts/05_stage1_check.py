# -*- coding: utf-8 -*-
"""阶段1 验证：注册表、默认模型、SHA256、兼容性、服务加载。"""
import hashlib
import importlib.util
import sys
from pathlib import Path

R = Path(r"D:\Projects\MambaBird")
spec = importlib.util.spec_from_file_location("mc", R / "web_app" / "model_config.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

print("MODELS:", list(m.MODELS))
print("DEFAULT_MODEL:", m.DEFAULT_MODEL)
print("WINDOW/HOP/DEVICE:", m.WINDOW_SECONDS, m.HOP_SECONDS, m.DEVICE)
print()
hdr = f"{'id':20s} {'family':8s} {'params':>9s} {'MB':>6s} {'sha_ok':7s} {'exists':6s}"
print(hdr)
for name, cfg in m.MODELS.items():
    p = Path(cfg["checkpoint"])
    ok = p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() == cfg["expected_sha256"]
    print(f"{name:20s} {cfg.get('family',''):8s} {cfg.get('n_params',0):9,d} "
          f"{cfg.get('size_mb',0):6.2f} {str(ok):7s} {str(p.is_file()):6s}")

print("\n-- 兼容性：旧 ID 是否仍指向原权重 --")
for name, expect in (("v5_fa2_lnrf", "V5_FA2_LNRF_seed42"), ("v5_m0_specaug", "m0-specaug-headraw_s42")):
    p = str(m.MODELS[name]["checkpoint"])
    print(f"  {name}: {expect in p}  ({p.split(chr(92))[-3]})")

print("\n-- Fusion 的 Mamba 分支 --")
print("  ", str(m.MODELS["perch_fusion_s42"]["extra"]["mamba_checkpoint"]).split(chr(92))[-4])
print("   sha match A42:", m.MODELS["perch_fusion_s42"]["extra"]["mamba_checkpoint_sha256"]
      == m.MODELS["v5_fa2_lnrf"]["expected_sha256"])
