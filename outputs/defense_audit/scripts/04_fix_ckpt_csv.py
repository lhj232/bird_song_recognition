# -*- coding: utf-8 -*-
"""补强 checkpoint_verification.csv：增加可训练参数量与缓冲区明细列（只读）。"""
import csv
from pathlib import Path

import torch

OUT = Path(r"D:\Projects\MambaBird\outputs\defense_audit")
CSV = OUT / "checkpoint_verification.csv"
BUFFER_HINTS = ("window", "fb", "mu", "sig")

rows = list(csv.DictReader(open(CSV, encoding="utf-8-sig")))
for r in rows:
    p = Path(r["path"])
    o = torch.load(p, map_location="cpu", weights_only=False)
    sd = o["model_state_dict"]
    total = sum(v.numel() for v in sd.values() if hasattr(v, "numel"))
    buf = {k: v.numel() for k, v in sd.items() if any(h in k.lower() for h in BUFFER_HINTS)}
    r["n_trainable_params"] = total - sum(buf.values())
    r["buffer_numel_total"] = sum(buf.values())
    r["buffer_detail"] = ";".join(f"{k}={v}" for k, v in buf.items())
    r["label_count"] = len(o.get("label_names", []))
    r["has_seed_in_ckpt"] = "seed" in o
    r["has_config_in_ckpt"] = "config" in o

fields = list(rows[0].keys())
with open(CSV, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
print("updated:", len(rows), "rows;", "cols:", len(fields))
for r in rows:
    print(f"  {r['role']} seed{r['seed']}: trainable={r['n_trainable_params']:,} "
          f"buffer={r['buffer_numel_total']:,} labels={r['label_count']} "
          f"seed_in_ckpt={r['has_seed_in_ckpt']} config_in_ckpt={r['has_config_in_ckpt']}")
