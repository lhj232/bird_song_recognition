# -*- coding: utf-8 -*-
"""
scripts/v5/run_fa2_eval_seed.py

参数化的 FA-2 评估（用于 seed43/44，也可复用于任意 seed）：
  --aprime <dir>  --fa2 <dir>  --out <dir>
协议与 run_fa2_eval.py / run_raw_pipeline_eval.py 完全一致：
  原始 OGG 解码、固定头部 + 五窗口（start_i = round(i*max(0,L-n)/4)）、
  softmax 概率算术平均、指标复用 R.evaluate、按录音重采样 bootstrap、McNemar（仅 Accuracy）。
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "v5"))
os.chdir(PROJECT_ROOT)

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchaudio
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

import run_raw_pipeline_eval as R

try:
    sys.stdout.reconfigure(errors="replace")
except Exception:
    pass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--aprime", required=True)
    ap.add_argument("--fa2", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--n-windows", type=int, default=5)
    a = ap.parse_args()

    from mambabird.data.datasets.birdclef_dataset import split_metadata
    from mambabird.data.preprocessing.label_parser import build_label_mapping
    from mambabird.utils.config_parser import load_yaml_config
    from mambabird.v5.models import count_params
    from mambabird.v5.freq_nonlinear import M0LNRFModel
    from mambabird.v5.specaugment import SpecAugModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    AP, F2, OUT = Path(a.aprime), Path(a.fa2), Path(a.out)
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"A′  = {AP}\nFA-2= {F2}\nOUT = {OUT}", flush=True)

    cfg = load_yaml_config("configs/v5/base_182.yaml")
    df = pd.read_csv(cfg["data"]["metadata_csv"])
    tr, va, te = split_metadata(df, 0.8, 0.1, 0.1, 42)
    l2i, i2l = build_label_mapping(cfg["data"]["metadata_csv"], "primary_label")
    fc, lc = cfg["data"]["filename_column"], cfg["data"]["label_column"]
    names = va[fc].astype(str).tolist()
    y = np.array([l2i[str(x)] for x in va[lc]], dtype=np.int64)
    present = sorted(set(y.tolist())); labels182 = list(range(182))
    audio_root = Path(cfg["data"]["metadata_csv"]).resolve().parent / "train_audio"
    N = int(cfg["data"]["sample_rate"] * cfg["data"]["clip_duration"])
    print(f"验证集 {len(names)} 条 | 类别 {len(present)}/182", flush=True)

    models, metas = {}, {}
    for tag, run in (("Aprime", AP), ("FA2", F2)):
        ck = torch.load(PROJECT_ROOT / run / "checkpoints/best.pt", map_location="cpu", weights_only=False)
        rcfg = load_yaml_config(str(PROJECT_ROOT / run / "config_snapshot.yaml"))
        m = M0LNRFModel(rcfg, 182) if tag == "FA2" else SpecAugModel(rcfg, 182)
        miss = m.load_state_dict(ck["model_state_dict"], strict=False)
        if tag == "Aprime":
            assert not miss.missing_keys and not miss.unexpected_keys
        m = m.to(device).eval()
        metas[tag] = {"run": str(run), "sha256": R.sha256_file(PROJECT_ROOT / run / "checkpoints/best.pt"),
                      "epoch": int(ck["epoch"]), "params": count_params(m)["total"]}
        models[tag] = m
        print(f"  {tag}: epoch={metas[tag]['epoch']} params={metas[tag]['params']:,} "
              f"sha={metas[tag]['sha256'][:16]}…", flush=True)

    tot = np.zeros(len(names), dtype=np.int64)
    off = np.zeros((len(names), a.n_windows), dtype=np.int64)
    for i, n in enumerate(names):
        L = int(torchaudio.info(str(audio_root / n)).num_frames)
        tot[i] = L
        ms = max(0, L - N)
        off[i, :] = [int(round(j * ms / (a.n_windows - 1))) for j in range(a.n_windows)]
    pd.DataFrame({"filename": names, "total_frames": tot,
                  **{f"start_w{k}": off[:, k] for k in range(a.n_windows)}}).to_csv(OUT / "window_offsets.csv", index=False)
    print(f"  窗口 w0 全 0={bool((off[:,0]==0).all())} w4=max_start={bool((off[:,-1]==np.maximum(0,tot-N)).all())}", flush=True)

    nW = a.n_windows
    probs = {t: np.zeros((nW, len(names), 182), dtype=np.float32) for t in ("Aprime", "FA2")}
    nb = (len(names) + a.batch_size - 1) // a.batch_size
    t0 = time.time()
    for k in range(nW):
        for bi in range(nb):
            s, e = bi * a.batch_size, min((bi + 1) * a.batch_size, len(names))
            ws = []
            for i in range(s, e):
                w, _ = torchaudio.load(str(audio_root / names[i]), frame_offset=int(off[i, k]), num_frames=N)
                w = w.mean(dim=0) if w.shape[0] > 1 else w.squeeze(0)
                if w.shape[0] < N:
                    w = F.pad(w, (0, N - w.shape[0]))
                ws.append(w[:N])
            xb = torch.stack(ws).to(device, non_blocking=True)
            for tag in ("Aprime", "FA2"):
                with torch.no_grad():
                    probs[tag][k, s:e] = torch.softmax(models[tag](xb, None).float(), dim=1).cpu().numpy()
        print(f"  window {k} 完成", flush=True)
    print(f"  总推理 {time.time()-t0:.1f}s", flush=True)

    res, per_window = {}, []
    for tag in ("Aprime", "FA2"):
        for k in range(nW):
            met, _ = R.evaluate(probs[tag][k], y, present, labels182)
            per_window.append({"model": tag, "window": k, **met})
        res[tag] = {"head": R.evaluate(probs[tag][0], y, present, labels182)[0],
                    "avg": R.evaluate(probs[tag].mean(0), y, present, labels182)[0],
                    "probs_avg": probs[tag].mean(0), "probs_head": probs[tag][0]}
    pd.DataFrame(per_window).to_csv(OUT / "per_window_metrics.csv", index=False)

    dfpw = pd.DataFrame(per_window)
    print("\n=== 逐窗口 ===")
    for tag in ("Aprime", "FA2"):
        d = dfpw[dfpw.model == tag]
        print(f"  {tag:7s} acc=" + ", ".join(f"{v:.4f}" for v in d.accuracy))
        print(f"  {tag:7s} F1 =" + ", ".join(f"{v:.4f}" for v in d.f1_macro_182))
    print("\n=== 头部 / 五窗口平均 ===")
    for tag in ("Aprime", "FA2"):
        h, v = res[tag]["head"], res[tag]["avg"]
        print(f"  {tag:7s} head acc={h['accuracy']:.4f} F1={h['f1_macro_182']:.4f} AUC={h['roc_auc_174']:.4f}")
        print(f"  {tag:7s} avg  acc={v['accuracy']:.4f} F1={v['f1_macro_182']:.4f} "
              f"F1(174)={v['f1_macro_174']:.4f} AUC={v['roc_auc_174']:.4f} wF1={v['f1_weighted']:.4f}")

    rng = np.random.default_rng(0)
    NB_F1, NB_AUC = 1000, 400
    idxs = [rng.integers(0, len(y), len(y)) for _ in range(NB_F1)]
    def f1m(yy, pp, lab): return f1_score(yy, pp, labels=lab, average="macro", zero_division=0)
    def ci(v): return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
    from scipy.stats import chi2 as chi2d

    def compare(pA, pB, tag):
        yA, yB = pA.argmax(1), pB.argmax(1)
        out = {"d_acc": 100 * ((yB == y).mean() - (yA == y).mean()),
               "d_f1_182": 100 * (f1m(y, yB, labels182) - f1m(y, yA, labels182)),
               "d_f1_174": 100 * (f1m(y, yB, present) - f1m(y, yA, present))}
        bs = {"acc": [], "f182": [], "f174": [], "auc": []}
        for idx in idxs:
            yy = y[idx]
            bs["acc"].append(100 * ((yB[idx] == yy).mean() - (yA[idx] == yy).mean()))
            bs["f182"].append(100 * (f1m(yy, yB[idx], labels182) - f1m(yy, yA[idx], labels182)))
            bs["f174"].append(100 * (f1m(yy, yB[idx], present) - f1m(yy, yA[idx], present)))
        for idx in idxs[:NB_AUC]:
            yy = y[idx]
            cls = [c for c in np.unique(yy) if 0 < (yy == c).sum() < len(yy)]
            if not cls:
                continue
            a_ = np.mean([roc_auc_score((yy == c).astype(int), pA[idx, c]) for c in cls])
            b_ = np.mean([roc_auc_score((yy == c).astype(int), pB[idx, c]) for c in cls])
            bs["auc"].append(100 * (b_ - a_))
        a_auc = np.mean([roc_auc_score((y == c).astype(int), pA[:, c]) for c in present])
        b_auc = np.mean([roc_auc_score((y == c).astype(int), pB[:, c]) for c in present])
        out.update({"acc_ci": ci(bs["acc"]), "f1_182_ci": ci(bs["f182"]), "f1_174_ci": ci(bs["f174"]),
                    "d_auc_174": 100 * (b_auc - a_auc), "auc_ci": ci(bs["auc"]), "auc_boot_n": len(bs["auc"])})
        cA, cB = yA == y, yB == y
        a_only, b_only = int((cB & ~cA).sum()), int((~cB & cA).sum())
        n = a_only + b_only
        p = float(chi2d.sf((abs(a_only - b_only) - 1) ** 2 / n, 1)) if n else 1.0
        out["mcnemar"] = {"aprime_only": a_only, "fa2_only": b_only, "p": p}
        print(f"  [{tag}] ΔAcc={out['d_acc']:+.2f} ({out['acc_ci'][0]:+.2f},{out['acc_ci'][1]:+.2f}) | "
              f"ΔF1(182)={out['d_f1_182']:+.2f} ({out['f1_182_ci'][0]:+.2f},{out['f1_182_ci'][1]:+.2f}) | "
              f"ΔAUC={out['d_auc_174']:+.2f} ({out['auc_ci'][0]:+.2f},{out['auc_ci'][1]:+.2f})", flush=True)
        print(f"         McNemar: A′ {a_only} vs FA-2 {b_only}, p={p:.3g}", flush=True)
        return out

    cmp = {"head": compare(res["Aprime"]["probs_head"], res["FA2"]["probs_head"], "头部单窗口"),
           "avg": compare(res["Aprime"]["probs_avg"], res["FA2"]["probs_avg"], "五窗口平均")}

    cnt_tr = np.bincount(np.array([l2i[str(x)] for x in tr[lc]]), minlength=182)
    cnt_va = np.bincount(y, minlength=182)
    rows = []
    for tag in ("Aprime", "FA2"):
        p = res[tag]["probs_avg"]; pred = p.argmax(1)
        f1c = f1_score(y, pred, labels=labels182, average=None, zero_division=0)
        pc_ = precision_score(y, pred, labels=labels182, average=None, zero_division=0)
        rc = recall_score(y, pred, labels=labels182, average=None, zero_division=0)
        auc_c = np.full(182, np.nan)
        for c in present:
            yb = (y == c).astype(np.int8)
            if 0 < yb.sum() < len(yb):
                auc_c[c] = roc_auc_score(yb, p[:, c])
        for c in labels182:
            rows.append({"model": tag, "class_idx": c, "class_name": i2l[c],
                         "n_train": int(cnt_tr[c]), "n_val": int(cnt_va[c]),
                         "precision": float(pc_[c]), "recall": float(rc[c]), "f1": float(f1c[c]),
                         "roc_auc": (float(auc_c[c]) if np.isfinite(auc_c[c]) else np.nan)})
        cm = confusion_matrix(y, pred, labels=labels182)
        pd.DataFrame(cm).to_csv(OUT / f"confusion_matrix_avg_{tag}.csv", index=False, header=False)
    df_pc = pd.DataFrame(rows)
    df_pc.to_csv(OUT / "per_class_avg.csv", index=False)

    bins = [("10-29", 10, 29), ("30-99", 30, 99), ("100-299", 100, 299), (">=300", 300, 10**9)]
    fb = []
    print("\n=== 频次分箱 ===")
    for name, lo, hi in bins:
        row = {"bin": name}
        for tag in ("Aprime", "FA2"):
            d = df_pc[(df_pc.model == tag) & (df_pc.n_train >= lo) & (df_pc.n_train <= hi) & (df_pc.n_val > 0)]
            row[f"n_{tag}"] = int(len(d))
            for k in ("f1", "recall", "roc_auc"):
                row[f"{k}_{tag}"] = float(d[k].mean())
        fb.append(row)
        print(f"  {name:8s} F1 A′={row['f1_Aprime']:.3f} FA2={row['f1_FA2']:.3f} "
              f"(Δ{row['f1_FA2']-row['f1_Aprime']:+.3f})", flush=True)
    pd.DataFrame(fb).to_csv(OUT / "freq_bin_avg.csv", index=False)

    # 逐录音配对
    hA, hF = probs["Aprime"][0], probs["FA2"][0]
    aA, aF = probs["Aprime"].mean(0), probs["FA2"].mean(0)
    rec = pd.DataFrame({"filename": names, "label": y,
                        "head_correct_Aprime": (hA.argmax(1) == y).astype(int),
                        "head_correct_FA2": (hF.argmax(1) == y).astype(int),
                        "avg_correct_Aprime": (aA.argmax(1) == y).astype(int),
                        "avg_correct_FA2": (aF.argmax(1) == y).astype(int)})
    rec["head_delta"] = rec.head_correct_FA2 - rec.head_correct_Aprime
    rec["avg_delta"] = rec.avg_correct_FA2 - rec.avg_correct_Aprime
    rec.to_csv(OUT / "per_recording_paired.csv", index=False)

    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
    for tag, col in (("Aprime", "#4C72B0"), ("FA2", "#55A868")):
        d = dfpw[dfpw.model == tag]
        ax[0].plot(d.window, d.accuracy, "o-", color=col, label=tag)
        ax[1].plot(d.window, d.f1_macro_182, "o-", color=col, label=tag)
        ax[2].plot(d.window, d.roc_auc_174, "o-", color=col, label=tag)
    for i, t in enumerate(("Accuracy", "Macro-F1(182)", "Macro-AUC(174)")):
        ax[i].set_title(f"{t} by window"); ax[i].set_xlabel("window (0/25/50/75/100%)")
        ax[i].legend(fontsize=8); ax[i].grid(alpha=0.3)
    plt.tight_layout(); fig.savefig(OUT / "per_window_curves.png", dpi=130); plt.close(fig)

    d_f1 = cmp["avg"]["d_f1_182"]; d_auc = cmp["avg"]["d_auc_174"]
    out = {"checkpoints": metas, "n_val": len(y), "n_windows": nW,
           "window_policy": "start_i = round(i*max(0,L-n)/4), i=0..4",
           "metrics": {t: {"head": res[t]["head"], "avg": res[t]["avg"]} for t in ("Aprime", "FA2")},
           "compare": cmp, "freq_bins": fb,
           "decision_seed42_rule": {"d_f1_182_pp": d_f1, "d_auc_174_pp": d_auc,
                                    "pass_F1": bool(d_f1 >= 1.0), "pass_AUC": bool(d_auc >= 0.3),
                                    "keep": bool(d_f1 >= 1.0 and d_auc >= 0.3)}}
    (OUT / "metrics.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    np.savez_compressed(OUT / "predictions.npz",
                        probs_Aprime=probs["Aprime"].astype(np.float32),
                        probs_FA2=probs["FA2"].astype(np.float32),
                        labels=y.astype(np.int16), offsets=off.astype(np.int32), filenames=np.array(names))
    print(f"\n已保存到 {OUT}", flush=True)


if __name__ == "__main__":
    main()
