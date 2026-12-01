# -*- coding: utf-8 -*-
"""B 组评估（清洁验证集 2,444，五窗口）+ A/B 配对 Bootstrap + 跨种子汇总。

只加载 B 组 checkpoint 做前向，不训练；A 组概率直接复用既有 predictions.npz。
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchaudio

ROOT = Path(r"D:\Projects\MambaBird")
OUT = ROOT / "outputs" / "v6_fa2_randomcrop"
FA2 = ROOT / "outputs" / "v5_fa2"
MANI = ROOT / "outputs" / "v6_perch_fusion" / "provenance" / "clean_split_manifest.csv"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "v5"))
import run_raw_pipeline_eval as R  # noqa: E402
from sklearn.metrics import f1_score, precision_recall_fscore_support  # noqa: E402

LABELS = np.arange(182)
N, SR, NW = 160000, 32000, 5
NBOOT = 2000


def find_runs():
    runs = {}
    for d in sorted((OUT / "runs").glob("V5_FA2_RANDCROP_m0lnrf_s*")):
        seed = int(d.name.split("_s")[1][:2])
        ck = d / "checkpoints" / "best.pt"
        if ck.is_file():
            runs[seed] = (d, ck)
    return runs


@torch.no_grad()
def eval_b(run_dir, ckpt, names, labels, audio_root, device="cuda"):
    import yaml
    from mambabird.v5.freq_nonlinear import M0LNRFModel

    cfg = yaml.safe_load((run_dir / "config_snapshot.yaml").read_text(encoding="utf-8"))
    model = M0LNRFModel(cfg, num_classes=182).to(device).eval()
    st = torch.load(ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(st["model_state_dict"])

    probs = np.zeros((NW, len(names), 182), dtype=np.float32)
    t0 = time.time()
    BATCH = 32
    for k in range(NW):
        buf, buf_idx = [], []
        for i, name in enumerate(names):
            path = audio_root / name
            L = torchaudio.info(str(path)).num_frames
            ms = max(0, L - N)
            start = int(round(k * ms / (NW - 1)))
            w, _ = torchaudio.load(str(path), frame_offset=start, num_frames=N)
            w = w.mean(dim=0) if w.shape[0] > 1 else w.squeeze(0)
            if w.shape[0] < N:
                w = torch.nn.functional.pad(w, (0, N - w.shape[0]))
            buf.append(w[:N])
            buf_idx.append(i)
            if len(buf) == BATCH:
                xb = torch.stack(buf).to(device)
                out = torch.softmax(model(xb, None).float(), 1).cpu().numpy()
                probs[k, buf_idx] = out
                buf, buf_idx = [], []
        if buf:
            xb = torch.stack(buf).to(device)
            out = torch.softmax(model(xb, None).float(), 1).cpu().numpy()
            probs[k, buf_idx] = out
        print(f"    window {k} done ({time.time()-t0:.0f}s)", flush=True)
    return probs


def metrics(p, y):
    return R.evaluate(p, y, np.unique(y), LABELS)[0]


def boot_delta(pA, pB, y, n=NBOOT, seed=0):
    rng = np.random.default_rng(seed)
    n_s = len(y)
    d_f1, d_acc, d_auc, d_wf1 = [], [], [], []
    for _ in range(n):
        idx = rng.integers(0, n_s, n_s)
        yy = y[idx]
        mA = R.evaluate(pA[idx], yy, np.unique(yy), LABELS)[0]
        mB = R.evaluate(pB[idx], yy, np.unique(yy), LABELS)[0]
        d_f1.append(mB["f1_macro_182"] - mA["f1_macro_182"])
        d_acc.append(mB["accuracy"] - mA["accuracy"])
        d_auc.append(mB["roc_auc_174"] - mA["roc_auc_174"])
        d_wf1.append(mB["f1_weighted"] - mA["f1_weighted"])
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
    return {"dF1_pp": float(np.mean(d_f1) * 100), "dF1_ci": [c * 100 for c in ci(d_f1)],
            "dAcc_pp": float(np.mean(d_acc) * 100), "dAcc_ci": [c * 100 for c in ci(d_acc)],
            "dAUC_pp": float(np.mean(d_auc) * 100), "dAUC_ci": [c * 100 for c in ci(d_auc)],
            "dWF1_pp": float(np.mean(d_wf1) * 100), "dWF1_ci": [c * 100 for c in ci(d_wf1)],
            "P(dF1>0)": float(np.mean(np.array(d_f1) > 0))}


def main():
    man = pd.read_csv(MANI)
    val = man[(man.split == "val") & (~man.exclude_from_clean_eval)]
    keep = set(val.filename)
    audio_root = ROOT / "data_raw" / "birdclef2024" / "train_audio"

    runs = find_runs()
    print("B runs:", {k: str(v[0].name) for k, v in runs.items()})
    a_npz = np.load(FA2 / "eval" / "predictions.npz", allow_pickle=True)
    a_files = a_npz["filenames"].astype(str)
    a_idx = [i for i, f in enumerate(a_files) if f in keep]
    names = [a_files[i] for i in a_idx]
    y = a_npz["labels"].astype(np.int64)[a_idx]
    pA = a_npz["probs_FA2"].astype(np.float32)[:, a_idx, :]
    print(f"清洁验证集 {len(names)} 条；A 组概率已载入")

    rows, boot, per_win_rows = [], {}, []
    for seed, (run_dir, ck) in runs.items():
        print(f"\n=== seed{seed}: {run_dir.name} ===")
        pB = eval_b(run_dir, ck, names, y, audio_root)
        np.savez_compressed(OUT / f"probs_B_seed{seed}.npz", probs=pB.astype(np.float16),
                            y=y, files=np.array(names))
        avgA, avgB = pA.mean(0), pB.mean(0)
        for tag, pi, yy in (("A", pA, y), ("B", pB, y)):
            rows.append({"seed": seed, "group": tag, **{k: round(float(v), 6) for k, v in metrics(pi.mean(0), yy).items()}})
        b = boot_delta(avgA, avgB, y, seed=seed)
        boot[seed] = b
        print(f"  A F1={metrics(avgA,y)['f1_macro_182']*100:.2f}%  B F1={metrics(avgB,y)['f1_macro_182']*100:.2f}%  "
              f"Δ={b['dF1_pp']:+.2f} pp CI[{b['dF1_ci'][0]:+.2f},{b['dF1_ci'][1]:+.2f}]")
        for k in range(NW):
            mA, mB = metrics(pA[k], y), metrics(pB[k], y)
            per_win_rows.append({"seed": seed, "window": k, "offset_pct": k * 25,
                                 "acc_A": round(mA["accuracy"], 6), "acc_B": round(mB["accuracy"], 6),
                                 "dAcc_pp": round((mB["accuracy"] - mA["accuracy"]) * 100, 3),
                                 "f1_A": round(mA["f1_macro_182"], 6), "f1_B": round(mB["f1_macro_182"], 6),
                                 "dF1_pp": round((mB["f1_macro_182"] - mA["f1_macro_182"]) * 100, 3)})
        # 逐类
        prA, rcA, f1A, sup = precision_recall_fscore_support(y, avgA.argmax(1), labels=LABELS, zero_division=0)
        prB, rcB, f1B, _ = precision_recall_fscore_support(y, avgB.argmax(1), labels=LABELS, zero_division=0)
        pd.DataFrame({"seed": seed, "class_idx": LABELS, "support": sup,
                      "f1_A": f1A, "f1_B": f1B, "dF1_pp": (f1B - f1A) * 100,
                      "recall_A": rcA, "recall_B": rcB}).to_csv(
            OUT / f"per_class_seed{seed}.csv", index=False, encoding="utf-8-sig")

    pd.DataFrame(rows).to_csv(OUT / "multiseed_metrics.csv", index=False, encoding="utf-8-sig")
    pw = pd.DataFrame(per_win_rows)
    pw.to_csv(OUT / "per_window_metrics.csv", index=False, encoding="utf-8-sig")
    pd.concat([pd.read_csv(OUT / f"per_class_seed{s}.csv") for s in runs]).to_csv(
        OUT / "per_class_metrics.csv", index=False, encoding="utf-8-sig")

    # 跨种子
    d = np.array([boot[s]["dF1_pp"] for s in runs])
    da = np.array([boot[s]["dAcc_pp"] for s in runs])
    du = np.array([boot[s]["dAUC_pp"] for s in runs])
    summary = {"seeds": sorted(runs), "per_seed": {str(k): v for k, v in boot.items()},
               "cross_seed": {"dF1_mean_pp": float(d.mean()), "dF1_std_pp": float(d.std(ddof=1)),
                              "dF1_n_positive": int((d > 0).sum()),
                              "dAcc_mean_pp": float(da.mean()), "dAcc_std_pp": float(da.std(ddof=1)),
                              "dAUC_mean_pp": float(du.mean()), "dAUC_std_pp": float(du.std(ddof=1))},
               "per_window_means": pw.groupby("window")[["dAcc_pp", "dF1_pp"]].mean().round(3).to_dict()}
    (OUT / "paired_bootstrap.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== 跨种子 ===")
    print(f"  ΔF1 {d.mean():+.2f} ± {d.std(ddof=1):.2f} pp, 正向 {(d>0).sum()}/{len(d)}")
    print(f"  ΔAcc {da.mean():+.2f} ± {da.std(ddof=1):.2f} pp | ΔAUC {du.mean():+.3f} ± {du.std(ddof=1):.3f} pp")


if __name__ == "__main__":
    main()
