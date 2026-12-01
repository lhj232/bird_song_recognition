# tests/test_diag_keys.py
import sys
from pathlib import Path
from collections import Counter

# ---- 全部写死，避免 __file__ 相对路径问题 ----
PROJECT_ROOT = Path(r"D:\Projects\MambaBird")
CKPT_PATH    = PROJECT_ROOT / "experiments" / "v4_topology_fusion_topology_fusion_20261028_122959" / "checkpoints" / "best.pt"
CFG_PATH     = PROJECT_ROOT / "experiments" / "v4_topology_fusion_topology_fusion_20261028_122959" / "config_snapshot.yaml"

sys.path.insert(0, str(PROJECT_ROOT))

import torch
import yaml
from mambabird.models.topology_fusion import build_topology_fusion_model

print("PROJECT_ROOT =", PROJECT_ROOT)
print("CKPT_PATH    =", CKPT_PATH, "exists=", CKPT_PATH.is_file())
print("CFG_PATH     =", CFG_PATH,  "exists=", CFG_PATH.is_file())
print()

with CFG_PATH.open("r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

cfg.setdefault("model", {})
cfg["model"]["num_classes"] = 182
cfg["model"]["v2_checkpoint_path"] = None

model = build_topology_fusion_model(config=cfg, num_classes=182)
model_keys = list(model.state_dict().keys())

ckpt = torch.load(str(CKPT_PATH), map_location="cpu")
ckpt_keys = list(ckpt["model_state_dict"].keys())

def prefix2(k):
    parts = k.split(".")
    return ".".join(parts[:2]) if len(parts) >= 2 else parts[0]

print("=== 模型 state_dict 总数:", len(model_keys))
print("=== checkpoint 总数:", len(ckpt_keys))
print()

print("--- 模型 key 按前缀分组 ---")
for p, c in sorted(Counter(prefix2(k) for k in model_keys).items()):
    print(f"  {c:4d}  {p}")
print()

print("--- checkpoint key 按前缀分组 ---")
for p, c in sorted(Counter(prefix2(k) for k in ckpt_keys).items()):
    print(f"  {c:4d}  {p}")
print()

# 只打印去掉前缀后的"尾名"，用于人工比对
print("--- 模型 key 尾名（去掉前两级，前 40）---")
for k in model_keys[:40]:
    parts = k.split(".")
    tail = ".".join(parts[2:]) if len(parts) > 2 else k
    print(f"  {k:60s}  ->  {tail}")
print()

print("--- checkpoint key 尾名（去掉前两级，前 40）---")
for k in ckpt_keys[:40]:
    parts = k.split(".")
    tail = ".".join(parts[2:]) if len(parts) > 2 else k
    print(f"  {k:60s}  ->  {tail}")