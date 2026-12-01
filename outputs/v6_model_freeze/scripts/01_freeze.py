# -*- coding: utf-8 -*-
"""第一部分：六模型冻结核验（只读）。

对比 `final_evaluation/checkpoint_inventory.csv` 中记录的 SHA256，重新计算并逐项核对；
严格加载、state_dict 键结构、参数量、配置一致性、best epoch。
"""
import hashlib
import json
from pathlib import Path

import pandas as pd
import torch
import yaml

ROOT = Path(r"D:\Projects\MambaBird")
OUT = ROOT / "outputs" / "v6_model_freeze"
FE = ROOT / "outputs" / "v6_fa2_randomcrop" / "final_evaluation"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    inv = pd.read_csv(FE / "checkpoint_inventory.csv")
    rows = []
    for r in inv.itertuples():
        p = Path(r.path)
        rec = {"group": r.group, "seed": int(r.seed), "path": str(p),
               "exists": p.is_file(), "expected_sha256": r.sha256,
               "expected_epoch": int(r.epoch), "expected_val_f1": float(r.val_f1_macro)}
        if not p.is_file():
            rec["error"] = "missing"
            rows.append(rec)
            continue
        rec["sha256"] = sha(p)
        rec["sha256_match"] = rec["sha256"] == r.sha256
        rec["size_mb"] = round(p.stat().st_size / 1024 / 1024, 2)
        st = torch.load(p, map_location="cpu", weights_only=False)
        sd = st["model_state_dict"]
        rec["epoch"] = int(st.get("epoch"))
        rec["epoch_match"] = rec["epoch"] == r.epoch
        rec["n_tensors"] = len(sd)
        rec["state_dict_keys_sha"] = hashlib.sha256(
            "\n".join(sorted(sd.keys())).encode()).hexdigest()[:32]
        rec["label_names"] = len(st.get("label_names") or [])
        rec["val_f1_macro"] = (st.get("val_metrics") or {}).get("f1_macro")

        # 严格加载 + 参数量 + 配置
        cfg = yaml.safe_load((p.parent.parent / "config_snapshot.yaml").read_text(encoding="utf-8"))
        import sys
        sys.path.insert(0, str(ROOT))
        from mambabird.v5.freq_nonlinear import M0LNRFModel
        m = M0LNRFModel(cfg, num_classes=182)
        try:
            m.load_state_dict(sd, strict=True)
            rec["strict_load"] = True
        except Exception as e:  # noqa: BLE001
            rec["strict_load"] = False
            rec["load_error"] = f"{type(e).__name__}: {e}"
        rec["n_params"] = sum(pp.numel() for pp in m.parameters())
        rec["lnrf_params"] = sum(pp.numel() for pp in m.lnrf.parameters())
        rec["has_beta"] = "lnrf.beta" in sd
        rec["beta"] = float(m.lnrf.beta) if rec["has_beta"] else None
        rec["mu"] = float(m.lnrf.mu) if "lnrf.mu" in sd else None
        rec["sigma"] = float(m.lnrf.sig) if "lnrf.sig" in sd else None
        del m
        rec["frontend"] = json.dumps(cfg.get("frontend"), ensure_ascii=False)
        rec["specaugment"] = json.dumps(cfg.get("specaugment"), ensure_ascii=False)
        rec["fa2_cfg"] = json.dumps(cfg.get("model", {}).get("fa2"), ensure_ascii=False)
        rec["config_seed"] = (cfg.get("experiment") or {}).get("seed")
        rec["train_crop_in_cfg"] = (cfg.get("data") or {}).get("crop")
        # 训练日志是否存在
        rec["train_log_csv"] = (p.parent.parent / "train_log.csv").is_file()
        rec["history_csv"] = (p.parent.parent / "history.csv").is_file()
        rows.append(rec)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "model_freeze_manifest.csv", index=False, encoding="utf-8-sig")

    # 一致性
    checks = {
        "all_exist": bool(df.exists.all()),
        "all_sha_match": bool(df.sha256_match.all()),
        "all_strict_load": bool(df.strict_load.all()),
        "unique_state_dict_keys": int(df.state_dict_keys_sha.nunique()),
        "unique_param_counts": sorted(set(df.n_params.tolist())),
        "epochs": df.epoch.tolist(),
        "expected_epochs": df.expected_epoch.tolist(),
        "epochs_match": bool(df.epoch_match.all()),
    }
    print(json.dumps(checks, ensure_ascii=False, indent=2))

    with open(OUT / "model_hashes.txt", "w", encoding="utf-8") as f:
        for r in df.itertuples():
            f.write(f"{r.sha256}  {r.path}\n")
    print(f"写入 model_freeze_manifest.csv / model_hashes.txt（{len(df)} 行）")


if __name__ == "__main__":
    main()
