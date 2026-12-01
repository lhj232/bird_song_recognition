# -*- coding: utf-8 -*-
"""阶段一/二：扫描并读取全部已有结果，建立统一清单并核对 FA2 测试数值。"""
import hashlib
import json
from pathlib import Path

import pandas as pd

R = Path(r"D:\Projects\MambaBird")
OUT = R / "outputs" / "final_model_comparison"
FT = R / "outputs/final_test/fa2_randomcrop"
RCP = R / "outputs/v6_perch_fusion/replication"
FE = R / "outputs/v6_fa2_randomcrop/final_evaluation"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("=== 1. FA2 测试结果（与用户提供参考值逐项核对）===")
    tm = json.loads((FT / "test_metrics.json").read_text(encoding="utf-8"))
    ref = {
        "A42": (64.77, 43.43, 46.77, 95.89, 63.68, 1.6994),
        "B42": (65.92, 43.81, 47.18, 96.59, 64.76, 1.6569),
        "B43": (65.75, 43.87, 47.25, 96.50, 64.49, 1.6243),
        "B44": (67.02, 44.84, 48.29, 96.81, 65.90, 1.6127),
    }
    rows = []
    for k in ("A42", "B42", "B43", "B44"):
        m = tm["models"][k]["five_window"]
        got = (m["accuracy"] * 100, m["f1_macro_182"] * 100, m["f1_macro_174"] * 100,
               m["roc_auc_174"] * 100, m["f1_weighted"] * 100, m["ce_on_probs"])
        r = ref[k]
        diffs = [round(g - e, 4) for g, e in zip(got, r)]
        rows.append({"model": k, "acc": round(got[0], 2), "f1_182": round(got[1], 2),
                     "f1_169": round(got[2], 2), "auc_169": round(got[3], 2),
                     "wf1": round(got[4], 2), "ce": round(got[5], 4),
                     "max_abs_diff_vs_user": max(abs(x) for x in diffs)})
        print(f"  {k}: acc={got[0]:.2f} f1_182={got[1]:.2f} f1_169={got[2]:.2f} "
              f"auc={got[3]:.2f} wf1={got[4]:.2f} ce={got[5]:.4f} | 与参考最大差={max(abs(x) for x in diffs):.4f}")
    ens = json.loads((FT / "test_deltas.json").read_text(encoding="utf-8"))["ensemble3"]
    print(f"  ensemble: acc={ens['accuracy']*100:.2f} f1_182={ens['f1_macro_182']*100:.2f} "
          f"f1_169={ens['f1_macro_174']*100:.2f} auc={ens['roc_auc_174']*100:.2f} "
          f"wf1={ens['f1_weighted']*100:.2f} ce={ens['ce_on_probs']:.4f}")

    print("\n=== 2. 验证集指标文件 ===")
    vms = pd.read_csv(FE / "metrics_per_seed.csv")
    print("  final_evaluation/metrics_per_seed.csv 列:", list(vms.columns)[:10])
    rep = pd.read_csv(RCP / "replication_metrics.csv")
    print("  replication_metrics.csv 列:", list(rep.columns))
    print(rep.head(12).to_string(index=False))
    print("\n  replication_summary.json keys:", list(json.loads((RCP / "replication_summary.json").read_text(encoding="utf-8")).keys()))

    print("\n=== 3. 检查点清单 ===")
    ck = []
    for name, p in [("FA2-A42", R / "outputs/v5_fa2/runs/V5_FA2_LNRF_seed42_m0lnrf_s42_20261123_163105/checkpoints/best.pt"),
                    ("FA2-B42", R / "outputs/v6_fa2_randomcrop/runs/V5_FA2_RANDCROP_m0lnrf_s42_20261124_204936/checkpoints/best.pt"),
                    ("FA2-B43", R / "outputs/v6_fa2_randomcrop/runs/V5_FA2_RANDCROP_m0lnrf_s43_20261124_210631/checkpoints/best.pt"),
                    ("FA2-B44", R / "outputs/v6_fa2_randomcrop/runs/V5_FA2_RANDCROP_m0lnrf_s44_20261124_212456/checkpoints/best.pt")]:
        ck.append({"model": name, "path": str(p.relative_to(R)), "exists": p.is_file(),
                   "size_kb": round(p.stat().st_size / 1024, 1) if p.is_file() else None,
                   "sha256": sha(p) if p.is_file() else None})
    for s in (42, 43, 44):
        for fam in ("perch_mlp", "perch_fusion"):
            p = RCP / f"{fam}_seed{s}.pt"
            ck.append({"model": f"{fam}_seed{s}", "path": str(p.relative_to(R)), "exists": p.is_file(),
                       "size_kb": round(p.stat().st_size / 1024, 1) if p.is_file() else None,
                       "sha256": sha(p) if p.is_file() else None})
    onnx = R / "outputs/v6_perch_fusion/third_party/perch_v2_embedding_only.onnx"
    ck.append({"model": "perch_v2_onnx", "path": str(onnx.relative_to(R)) if onnx.is_file() else "缺失",
               "exists": onnx.is_file(), "size_kb": round(onnx.stat().st_size / 1024, 1) if onnx.is_file() else None,
               "sha256": sha(onnx) if onnx.is_file() else None})
    df = pd.DataFrame(ck)
    df.to_csv(OUT / "checkpoints_audit.csv", index=False, encoding="utf-8-sig")
    for r in df.itertuples():
        print(f"  {r.model:20s} exists={r.exists} {r.size_kb} KB  {str(r.sha256)[:16]}")

    (OUT / "raw_readings.json").write_text(json.dumps({
        "fa2_test": rows, "fa2_test_ensemble": ens,
        "n_test": tm["n_test"], "n_classes_present": tm["n_classes_present"],
    }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
