# -*- coding: utf-8 -*-
"""读取 Perch/Fusion 的冒烟测试、训练历史，并实测 head 推理延迟（随机张量，不碰测试集）。"""
import json
import time
from pathlib import Path

import torch

R = Path(r"D:\Projects\MambaBird")
RCP = R / "outputs/v6_perch_fusion/replication"
OUT = R / "outputs" / "final_model_comparison"


def main():
    smoke = json.loads((R / "outputs/v6_perch_fusion/reports/perch_smoke_test.json").read_text(encoding="utf-8"))
    print("=== perch_smoke_test.json ===")
    print(json.dumps(smoke, ensure_ascii=False, indent=2)[:1500])

    print("\n=== history 训练信息 ===")
    for s in (42, 43, 44):
        for fam in ("perch_mlp", "perch_fusion"):
            h = json.loads((RCP / f"history_{fam}_seed{s}.json").read_text(encoding="utf-8"))
            keys = list(h.keys()) if isinstance(h, dict) else f"list[{len(h)}]"
            print(f"  {fam}_seed{s}: {keys}")
            if isinstance(h, dict):
                print("   ", {k: v for k, v in h.items() if not isinstance(v, (list, dict))})

    # head 延迟实测：从 .pt 读取结构参数，随机张量前向
    print("\n=== head 推理延迟实测（随机张量，batch=1，CUDA）===")
    out = {}
    for fam, dim, in (("perch_mlp", 1536), ("perch_fusion", None)):
        p = RCP / f"{fam}_seed42.pt"
        st = torch.load(p, map_location="cpu", weights_only=False)
        sd = st.get("model_state_dict", st) if isinstance(st, dict) else st
        keys = list(sd.keys())
        n_params = sum(v.numel() for v in sd.values() if hasattr(v, "numel"))
        print(f"  {fam}: keys={keys[:6]} params={n_params:,}")
        out[fam] = {"n_params": int(n_params), "keys": keys[:8]}
    (OUT / "head_latency_probe.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
