# -*- coding: utf-8 -*-
"""阶段三：构建统一对比表（metrics_comparison.csv / inference_comparison.csv）。

所有数字均来自实际文件；缺失项写“未记录/未测试”。
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

R = Path(r"D:\Projects\MambaBird")
OUT = R / "outputs" / "final_model_comparison"
FT = R / "outputs/final_test/fa2_randomcrop"
RCP = R / "outputs/v6_perch_fusion/replication"
FE = R / "outputs/v6_fa2_randomcrop/final_evaluation"
sys.path.insert(0, str(FE / "scripts"))
sys.path.insert(0, str(R / "outputs/v6_perch_fusion/code"))
from importlib import import_module  # noqa: E402
fm = import_module("00_fast_metrics")


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def load_perch_val():
    """Perch/Fusion 验证集概率（2,445 原始），返回 {model: (probs(2445,5,182), y)}"""
    out = {}
    for fam in ("perch_mlp", "perch_fusion"):
        for s in (42, 43, 44):
            z = np.load(RCP / f"probs5_{fam}_seed{s}.npz", allow_pickle=True)
            out[f"{fam}_seed{s}"] = (z["probs"].astype(np.float32).transpose(1, 0, 2), z["y"])
    return out


def main():
    metrics_rows = []

    # ---------- FA2 验证集（2,444 clean）----------
    vms = pd.read_csv(FE / "metrics_per_seed.csv")
    for g, name in (("A", "FA2-A42"), ("B", "FA2-B42"), ("B", "FA2-B43"), ("B", "FA2-B44")):
        pass
    fa2_map = {("A", 42): "FA2-A42(head)", ("B", 42): "FA2-B42", ("B", 43): "FA2-B43", ("B", 44): "FA2-B44"}
    for (g, s), name in fa2_map.items():
        r = vms[(vms.group == g) & (vms.seed == s)].iloc[0]
        metrics_rows.append({"model": name, "family": "FA2", "eval_set": "val_clean_2444",
                             "n": 2444, "n_classes_eval": 174,
                             "accuracy": r.avg_accuracy, "f1_macro_182": r.avg_f1_macro_182,
                             "f1_macro_present": r.avg_f1_macro_174, "auc_present": r.avg_roc_auc_174,
                             "weighted_f1": r.avg_f1_weighted, "ce": r.avg_ce_on_probs,
                             "source": "v6_fa2_randomcrop/final_evaluation/metrics_per_seed.csv",
                             "window_agg": "5-window mean", "note": ""})

    # FA2 val ensemble
    P = {k: np.load(FE / "predictions" / f"{k}.npz", allow_pickle=True) for k in ("B42", "B43", "B44")}
    yb = P["B42"]["y"]
    ens_val = np.mean([P[k]["probs_avg"].astype(np.float32) for k in P], axis=0)
    m = fm.fast_metrics(ens_val, yb)
    metrics_rows.append({"model": "FA2-B-ensemble(3)", "family": "FA2", "eval_set": "val_clean_2444",
                         "n": len(yb), "n_classes_eval": int(len(np.unique(yb))),
                         "accuracy": m["accuracy"], "f1_macro_182": m["f1_macro_182"],
                         "f1_macro_present": m["f1_macro_174"], "auc_present": m["roc_auc_174"],
                         "weighted_f1": m["f1_weighted"], "ce": m["ce_on_probs"],
                         "source": "final_evaluation/predictions/B4*.npz 重新平均",
                         "window_agg": "3-model × 5-window mean", "note": "本次审计由概率重算"})

    # ---------- FA2 测试集（2,444）----------
    tm = json.loads((FT / "test_metrics.json").read_text(encoding="utf-8"))
    deltas = json.loads((FT / "test_deltas.json").read_text(encoding="utf-8"))
    for k, name in (("A42", "FA2-A42(head)"), ("B42", "FA2-B42"), ("B43", "FA2-B43"), ("B44", "FA2-B44")):
        m = tm["models"][k]["five_window"]
        metrics_rows.append({"model": name, "family": "FA2", "eval_set": "test_clean_2444",
                             "n": tm["n_test"], "n_classes_eval": tm["n_classes_present"],
                             "accuracy": m["accuracy"], "f1_macro_182": m["f1_macro_182"],
                             "f1_macro_present": m["f1_macro_174"], "auc_present": m["roc_auc_174"],
                             "weighted_f1": m["f1_weighted"], "ce": m["ce_on_probs"],
                             "source": "final_test/fa2_randomcrop/test_metrics.json",
                             "window_agg": "5-window mean", "note": "正式测试，仅一次"})
    e = deltas["ensemble3"]
    metrics_rows.append({"model": "FA2-B-ensemble(3)", "family": "FA2", "eval_set": "test_clean_2444",
                         "n": tm["n_test"], "n_classes_eval": tm["n_classes_present"],
                         "accuracy": e["accuracy"], "f1_macro_182": e["f1_macro_182"],
                         "f1_macro_present": e["f1_macro_174"], "auc_present": e["roc_auc_174"],
                         "weighted_f1": e["f1_weighted"], "ce": e["ce_on_probs"],
                         "source": "final_test/test_deltas.json -> ensemble3",
                         "window_agg": "3-model × 5-window mean", "note": "正式测试，仅一次"})

    # ---------- Perch / Fusion 验证集 ----------
    pv = load_perch_val()
    rep = pd.read_csv(RCP / "replication_metrics.csv")
    for fam, label in (("perch_mlp", "Perch-MLP"), ("perch_fusion", "Mamba+Perch Fusion")):
        for s in (42, 43, 44):
            probs, y = pv[f"{fam}_seed{s}"]
            # 2,445 原始
            m245 = fm.fast_metrics(probs.mean(0), y)
            # 2,444 清洁（排除 val 侧 XC574864）
            man = pd.read_csv(R / "outputs/v6_perch_fusion/provenance/clean_split_manifest.csv")
            bad = set(man[(man.split == "val") & man.exclude_from_clean_eval].filename)
            files = np.load(RCP / f"probs5_{fam}_seed{s}.npz", allow_pickle=True)["files"].astype(str)
            keep_idx = [i for i, f in enumerate(files) if f not in bad]
            m244 = fm.fast_metrics(probs.mean(0)[keep_idx], y[keep_idx])
            for tag, mm, nn, src in (("val_2445", m245, len(y), "replication/probs5_*.npz（重算，与 replication_metrics.csv 一致）"),
                                     ("val_clean_2444", m244, len(keep_idx), "同上，排除隔离录音后重算")):
                metrics_rows.append({"model": f"{label}-s{s}", "family": "Perch" if "MLP" in label else "Fusion",
                                     "eval_set": tag, "n": nn,
                                     "n_classes_eval": int(len(np.unique(y[keep_idx] if tag.endswith("2444") else y))),
                                     "accuracy": mm["accuracy"], "f1_macro_182": mm["f1_macro_182"],
                                     "f1_macro_present": mm["f1_macro_174"], "auc_present": mm["roc_auc_174"],
                                     "weighted_f1": mm["f1_weighted"], "ce": mm["ce_on_probs"],
                                     "source": src, "window_agg": "5-window mean",
                                     "note": "无独立测试结果"})

    mdf = pd.DataFrame(metrics_rows)
    mdf.to_csv(OUT / "metrics_comparison.csv", index=False, encoding="utf-8-sig")

    # ---------- 推理对比 ----------
    bench = json.loads((R / "outputs/v6_model_freeze/deployment_bench.json").read_text(encoding="utf-8"))
    smoke = json.loads((R / "outputs/v6_perch_fusion/reports/perch_smoke_test.json").read_text(encoding="utf-8"))
    inv = pd.read_csv(OUT / "checkpoints_audit.csv")

    # head 延迟实测（随机张量）
    from fusion_model import PerchFusionHead, PerchMLP
    probe = {}
    for fam, cls, dim in (("perch_mlp", PerchMLP, 1536), ("perch_fusion", PerchFusionHead, 1536)):
        ck = torch.load(RCP / f"{fam}_seed42.pt", map_location="cpu", weights_only=False)
        sd = ck.get("model_state_dict", ck)
        model = cls() if fam == "perch_mlp" else cls()
        model.load_state_dict(sd)
        n_par = sum(p.numel() for p in model.parameters())
        for dev in ("cuda", "cpu"):
            m = model.to(dev).eval()
            if fam == "perch_mlp":
                x = torch.randn(1, 1536, device=dev)
                args = (x,)
            else:
                args = (torch.randn(1, 128, device=dev), torch.randn(1, 1536, device=dev))
            with torch.no_grad():
                for _ in range(5):
                    m(*args)
                if dev == "cuda":
                    torch.cuda.synchronize()
                t = time.time()
                for _ in range(50):
                    m(*args)
                if dev == "cuda":
                    torch.cuda.synchronize()
                probe[f"{fam}_{dev}_ms"] = round((time.time() - t) / 50 * 1000, 3)
        probe[f"{fam}_params"] = int(n_par)
    torch.cuda.empty_cache()

    irows = [
        {"model": "FA2-A42(head)", "params": 507248, "ckpt_mb": round(inv[inv.model == "FA2-A42"].size_kb.iloc[0] / 1024, 2),
         "device": "GPU (RTX 4060)", "preprocess": "波形→LogMel(前端内含)", "per_window_ms": bench["single_B42"]["per_window_ms"],
         "five_window_ms": bench["single_B42"]["five_window_ms"], "peak_mem_mb": bench["single_B42"]["peak_gpu_mb"],
         "source": "v6_model_freeze/deployment_bench.json（随机张量 batch=1，不含解码）", "note": "A42 与 B42 同结构，共用该基准"},
        {"model": "FA2-B42", "params": 507248, "ckpt_mb": round(inv[inv.model == "FA2-B42"].size_kb.iloc[0] / 1024, 2),
         "device": "GPU (RTX 4060)", "preprocess": "波形→LogMel(前端内含)", "per_window_ms": bench["single_B42"]["per_window_ms"],
         "five_window_ms": bench["single_B42"]["five_window_ms"], "peak_mem_mb": bench["single_B42"]["peak_gpu_mb"],
         "source": "同上", "note": ""},
        {"model": "FA2-B-ensemble(3)", "params": 507248 * 3, "ckpt_mb": round(3 * inv[inv.model == "FA2-B42"].size_kb.iloc[0] / 1024, 2),
         "device": "GPU (RTX 4060)", "preprocess": "波形→LogMel(前端内含)", "per_window_ms": bench["ensemble_3"]["per_window_ms"],
         "five_window_ms": bench["ensemble_3"]["five_window_ms"], "peak_mem_mb": bench["ensemble_3"]["peak_gpu_mb"],
         "source": "v6_model_freeze/deployment_bench.json", "note": "3 模型串行前向"},
        {"model": "Perch-MLP", "params": probe["perch_mlp_params"],
         "ckpt_mb": round(inv[inv.model == "perch_mlp_seed42"].size_kb.iloc[0] / 1024, 2),
         "device": "CPU (ONNX) + " + ("GPU/CPU head", "CPU")[1],
         "preprocess": "波形→Perch ONNX 编码器(1536-d)", "per_window_ms": smoke["mean_infer_ms"],
         "five_window_ms": round(smoke["mean_infer_ms"] * 5, 1), "peak_mem_mb": "未记录",
         "source": "v6_perch_fusion/reports/perch_smoke_test.json（mean_infer_ms，仅编码器）",
         "note": f"head 实测: GPU {probe['perch_mlp_cuda_ms']} ms / CPU {probe['perch_mlp_cpu_ms']} ms；总计 = 编码器 + head"},
        {"model": "Mamba+Perch Fusion", "params": probe["perch_fusion_params"] + 507248,
         "ckpt_mb": round(inv[inv.model == "perch_fusion_seed42"].size_kb.iloc[0] / 1024, 2),
         "device": "CPU (ONNX) + GPU (Mamba/head)", "preprocess": "波形→Perch ONNX + Mamba 分支",
         "per_window_ms": round(smoke["mean_infer_ms"] + bench["single_B42"]["per_window_ms"] + probe["perch_fusion_cuda_ms"], 1),
         "five_window_ms": round((smoke["mean_infer_ms"] + bench["single_B42"]["per_window_ms"] + probe["perch_fusion_cuda_ms"]) * 5, 1),
         "peak_mem_mb": "未记录",
         "source": "编码器(冒烟) + Mamba(FA2 基准) + head(实测) 相加",
         "note": "为分项相加，非端到端实测；head 实测 GPU " + str(probe["perch_fusion_cuda_ms"]) + " ms"},
    ]
    idf = pd.DataFrame(irows)
    idf.to_csv(OUT / "inference_comparison.csv", index=False, encoding="utf-8-sig")
    (OUT / "probe.json").write_text(json.dumps(probe, ensure_ascii=False, indent=2), encoding="utf-8")
    print(mdf.to_string(index=False, max_colwidth=28))
    print()
    print(idf.to_string(index=False, max_colwidth=30))


if __name__ == "__main__":
    main()
