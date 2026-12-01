# -*- coding: utf-8 -*-
"""汇总两环境补充推理结果。"""
import json
from pathlib import Path

OUT = Path(r"D:\Projects\MambaBird\outputs\system_model_integration_plan")
for tag in ("mamba", "perch"):
    p = OUT / f"stage2_supplement_inference_{tag}.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    print(f"\n=== {tag} | python {d['python']} | ort {d['onnxruntime']} | load_all {d['load_all_seconds']}s ===")
    for name, r in d["models"].items():
        if r.get("ok"):
            print(f"  {name:20s} OK   top1={r['top1']:<9} conf={r['top1_conf']:<7} "
                  f"classes={r['n_classes']} finite={r['probs_finite']} sum={r['probs_sum']} "
                  f"win={r['n_windows']} ms={r['inference_ms']}")
        else:
            print(f"  {name:20s} FAIL {r.get('error','')[:90]}")
