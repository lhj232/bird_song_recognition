# -*- coding: utf-8 -*-
"""只读探查：metrics.json / multiseed_summary.json 结构与关键字段。"""
import json
from pathlib import Path

FA2 = Path(r"D:\Projects\MambaBird\outputs\v5_fa2")


def show(path: Path, max_items=40):
    d = json.loads(path.read_text(encoding="utf-8"))
    print(f"\n--- {path.relative_to(FA2)} ---")
    if isinstance(d, dict):
        for k, v in list(d.items())[:max_items]:
            if isinstance(v, dict):
                print(f"  {k}: dict keys={list(v.keys())[:10]}")
            elif isinstance(v, list):
                print(f"  {k}: list len={len(v)} head={v[:3]}")
            else:
                print(f"  {k}: {v}")
    return d


for p in ("eval/metrics.json", "eval_seed43/metrics.json", "eval_seed44/metrics.json"):
    show(FA2 / p)

d = show(FA2 / "multiseed_summary.json")
