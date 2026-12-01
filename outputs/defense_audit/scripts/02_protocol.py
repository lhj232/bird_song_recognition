# -*- coding: utf-8 -*-
"""只读探查 2：参数量（剔除缓冲区）、配置快照、标签映射、窗口偏移、验证集一致性。"""
import hashlib
import json
from pathlib import Path

import torch
import yaml

ROOT = Path(r"D:\Projects\MambaBird")
FA2 = ROOT / "outputs" / "v5_fa2"
M0_RUN = ROOT / "outputs" / "v5_raw_pipeline_ab" / "runs" / "v5_182cls_m0-specaug-headraw_s42_20261123_135156"
RUNS = {
    ("FA2", 42): FA2 / "runs" / "V5_FA2_LNRF_seed42_m0lnrf_s42_20261123_163105",
    ("FA2", 43): FA2 / "runs" / "seed43",
    ("FA2", 44): FA2 / "runs" / "seed44",
    ("M0", 42): M0_RUN,
    ("M0", 43): FA2 / "runs" / "seed43_aprime",
    ("M0", 44): FA2 / "runs" / "seed44_aprime",
}
BUFFER_HINTS = ("window", "fb", "mu", "sig")


def main():
    print("=== 1. 参数量（剔除缓冲区）===")
    for (role, seed), run in RUNS.items():
        ck = run / "checkpoints" / "best.pt"
        if not ck.is_file():
            print(f"  {role} seed{seed}: 缺失")
            continue
        o = torch.load(ck, map_location="cpu", weights_only=False)
        sd = o["model_state_dict"]
        total = sum(v.numel() for v in sd.values() if hasattr(v, "numel"))
        buf = {k: v.numel() for k, v in sd.items() if any(h in k.lower() for h in BUFFER_HINTS)}
        n_train = total - sum(buf.values())
        print(f"  {role} seed{seed}: state_dict={total:,} | 可训练参数={n_train:,} | 缓冲区={buf} | "
              f"epoch={o.get('epoch')} | model_type={o.get('model_type')} | labels={len(o.get('label_names', []))}")
        print(f"      val_metrics={o.get('val_metrics')}")
        print(f"      selection_metric={o.get('selection_metric')}")

    print("\n=== 2. 标签映射一致性 ===")
    labels = {}
    for (role, seed), run in RUNS.items():
        o = torch.load(run / "checkpoints" / "best.pt", map_location="cpu", weights_only=False)
        lab = o.get("label_names") or []
        labels[(role, seed)] = hashlib.sha256("\n".join(lab).encode()).hexdigest()[:16]
    for k, v in labels.items():
        print(f"  {k}: label_hash={v}")
    print(f"  全部一致: {len(set(labels.values())) == 1}")

    print("\n=== 3. 配置快照 ===")
    for name, run in (("M0_seed42", M0_RUN), ("FA2_seed42", RUNS[("FA2", 42)])):
        for f in ("config_snapshot.yaml", "config_frozen.yaml", "config.yaml"):
            p = run / f
            if p.is_file():
                cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
                print(f"  {name}/{f}:")
                for key in ("experiment", "data", "frontend", "specaugment", "train", "model"):
                    if key in cfg:
                        print(f"    {key}: {json.dumps(cfg[key], ensure_ascii=False)[:300]}")
                break

    print("\n=== 4. 窗口偏移文件一致性 ===")
    for d in ("eval", "eval_seed43", "eval_seed44"):
        p = FA2 / d / "window_offsets.csv"
        if p.is_file():
            h = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
            head = p.read_text(encoding="utf-8").splitlines()[:3]
            print(f"  {d}: sha={h} | 前两行={head}")

    print("\n=== 5. 评估指标完整性（metrics.json 顶层）===")
    for d in ("eval", "eval_seed43", "eval_seed44"):
        j = json.loads((FA2 / d / "metrics.json").read_text(encoding="utf-8"))
        print(f"  {d}: n_val={j.get('n_val')} n_windows={j.get('n_windows')} "
              f"checkpoints={ {k: Path(v).name for k, v in j.get('checkpoints', {}).items()} }")
        print(f"      window_policy={j.get('window_policy')}")


if __name__ == "__main__":
    main()
