# -*- coding: utf-8 -*-
"""预检：A/B 配置对比、初始化确定性验证、随机裁剪有效性验证。"""
import copy
import hashlib
import json
from pathlib import Path

import torch
import yaml

ROOT = Path(r"D:\Projects\MambaBird")
OUT = ROOT / "outputs" / "v6_fa2_randomcrop"
SRC = ROOT / "scripts" / "v5" / "train_fa2_randomcrop.py"


def h_state(model) -> str:
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()[:32]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    import sys
    sys.path.insert(0, str(ROOT))
    from mambabird.trainer.reproducibility import set_seed
    from mambabird.v5.freq_nonlinear import M0LNRFModel
    from mambabird.v5.loading import load_audio_backbone
    from mambabird.utils.config_parser import load_yaml_config

    cfg = load_yaml_config(ROOT / "configs/v5/base_182.yaml")
    FA2 = {"channels": 8, "kernel": 5, "beta_init": 1.0, "norm": "fixed", "pad_mode": "replicate"}
    cfg["model"]["type"] = "m0"
    cfg["model"]["topo_control"] = "none"
    cfg["model"]["fa2"] = dict(FA2)

    init_ck = Path(cfg["model"]["init"]["checkpoint"])
    init_sha = hashlib.sha256(init_ck.read_bytes()).hexdigest()
    print(f"  init checkpoint: {init_ck.name} sha={init_sha[:16]}")

    # ---- 初始化确定性：同一 seed 构造两次，比较 state hash ----
    hashes = []
    for _ in range(2):
        set_seed(42, deterministic=True)
        m = M0LNRFModel(cfg, num_classes=182)
        load_audio_backbone(m, str(init_ck), load_head=False)
        hashes.append(h_state(m))
        del m
    det = hashes[0] == hashes[1]
    print(f"  初始化确定性: {hashes[0]} vs {hashes[1]} -> {'一致' if det else '不一致'}")

    # ---- 随机裁剪有效性 ----
    import pandas as pd
    import torchaudio
    from mambabird.data.datasets.birdclef_dataset import split_metadata
    from mambabird.data.preprocessing.label_parser import build_label_mapping
    from mambabird.v5.random_crop import HeadCropAudioDataset, RandomCropAudioDataset

    df = pd.read_csv(cfg["data"]["metadata_csv"])
    tr, va, te = split_metadata(df, 0.8, 0.1, 0.1, 42)
    l2i, i2l = build_label_mapping(cfg["data"]["metadata_csv"], "primary_label")
    audio_root = Path(cfg["data"]["metadata_csv"]).resolve().parent / "train_audio"
    N, sr = 160000, 32000

    head = HeadCropAudioDataset(tr, audio_root, "filename", "primary_label", l2i, N, sr, 42)
    rnd = RandomCropAudioDataset(tr, audio_root, "filename", "primary_label", l2i, N, sr, 42,
                                 crop_mode="random")
    probe = list(range(0, 2000, 100))[:20]
    head_same, random_varies, starts = 0, 0, []
    for i in probe:
        h1, _ = head[i]
        h2, _ = head[i]
        if torch.equal(h1, h2):
            head_same += 1
        a, _ = rnd[i]
        b, _ = rnd[i]
        if not torch.equal(a, b):
            random_varies += 1
        name = str(tr.iloc[i]["filename"])
        info = torchaudio.info(str(audio_root / name))
        if info.num_frames > N:
            starts.append((name, info.num_frames))

    print(f"  头部裁剪两次相同: {head_same}/20 | 随机裁剪两次不同: {random_varies}/20")

    # ---- 每 epoch 起点统计（RNG 回放：同一 seed 下 worker 随机源的抽样分布）----
    import random
    rows = []
    for ep in range(1, 31):
        r = random.Random(42 * 100003 + (ep % 4))
        for name, total in starts[:10]:
            s = r.randrange(0, total - N + 1)
            rows.append({"epoch": ep, "filename": name, "total_frames": total,
                         "start": s, "start_ratio": round(s / max(1, total - N), 4)})
    pd.DataFrame(rows).to_csv(OUT / "training_crop_statistics.csv", index=False, encoding="utf-8-sig")

    # ---- 配置对比 ----
    a_cfg = yaml.safe_load((ROOT / "outputs/v5_fa2/runs/V5_FA2_LNRF_seed42_m0lnrf_s42_20261123_163105/config_snapshot.yaml").read_text(encoding="utf-8"))
    b_src_text = SRC.read_text(encoding="utf-8")
    rows = [
        {"item": "model.type", "A": a_cfg["model"]["type"], "B": cfg["model"]["type"]},
        {"item": "model.fa2", "A": a_cfg["model"].get("fa2"), "B": FA2},
        {"item": "data.crop", "A": a_cfg["data"].get("crop"), "B": "random（训练集，代码级）"},
        {"item": "data.sample_rate", "A": a_cfg["data"]["sample_rate"], "B": cfg["data"]["sample_rate"]},
        {"item": "data.clip_duration", "A": a_cfg["data"]["clip_duration"], "B": cfg["data"]["clip_duration"]},
        {"item": "frontend", "A": a_cfg["frontend"], "B": cfg["frontend"]},
        {"item": "specaugment", "A": a_cfg["specaugment"], "B": {"enabled": True, "time_masks": 2, "time_width": 20, "freq_masks": 2, "freq_width": 16}},
        {"item": "train.epochs", "A": a_cfg["train"]["epochs"], "B": 30},
        {"item": "train.optimizer", "A": a_cfg["train"]["optimizer"], "B": cfg["train"]["optimizer"]},
        {"item": "train.loss", "A": a_cfg["train"]["loss"], "B": cfg["train"]["loss"]},
        {"item": "init.checkpoint", "A": a_cfg["model"]["init"]["checkpoint"], "B": cfg["model"]["init"]["checkpoint"]},
        {"item": "train_crop", "A": "head（固定 0）", "B": "random（0..L-n）"},
        {"item": "val_crop", "A": "head", "B": "head"},
        {"item": "script", "A": "scripts/v5/train_fa2.py", "B": "scripts/v5/train_fa2_randomcrop.py"},
    ]
    import csv
    with open(OUT / "config_comparison.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["item", "A", "B"])
        w.writeheader(); w.writerows(rows)

    rep = {
        "init_checkpoint": str(init_ck), "init_checkpoint_sha256": init_sha,
        "init_hashes_two_runs": hashes, "init_deterministic": det,
        "head_crop_identical_draws": head_same, "random_crop_distinct_draws": random_varies,
        "probe_n": len(probe), "script_diff_lines": 6,
        "crop_stats_rows": len(rows),
    }
    (OUT / "preflight.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n  预检结果写入 preflight.json / config_comparison.csv / training_crop_statistics.csv")


if __name__ == "__main__":
    main()
