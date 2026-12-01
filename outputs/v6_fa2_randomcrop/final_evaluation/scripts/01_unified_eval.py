# -*- coding: utf-8 -*-
"""V6-FA2-RandomCrop 正式统一评估：6 模型（A/B × 3 seeds）在 2,444 条清洁验证集上。

不训练、不重新推理：A 组概率复用 outputs/v5_fa2/eval*/predictions.npz，
B 组概率复用 outputs/v6_fa2_randomcrop/probs_B_seed*.npz。
"""
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(r"D:\Projects\MambaBird")
RC = ROOT / "outputs" / "v6_fa2_randomcrop"
OUT = RC / "final_evaluation"
FA2 = ROOT / "outputs" / "v5_fa2"
MANI = ROOT / "outputs" / "v6_perch_fusion" / "provenance" / "clean_split_manifest.csv"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "v5"))
import run_raw_pipeline_eval as R  # noqa: E402
from sklearn.metrics import precision_recall_fscore_support  # noqa: E402

LABELS = np.arange(182)
NW, NBOOT, NBOOT_AUC = 5, 2000, 500
A_DIRS = {42: "eval", 43: "eval_seed43", 44: "eval_seed44"}


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def find_b(seed: int) -> Path:
    c = sorted((RC / "runs").glob(f"V5_FA2_RANDCROP_m0lnrf_s{seed}_*/checkpoints/best.pt"))
    assert c, f"B seed{seed} checkpoint 未找到"
    return c[-1]


def find_a(seed: int) -> Path:
    if seed == 42:
        return FA2 / "runs" / "V5_FA2_LNRF_seed42_m0lnrf_s42_20261123_163105" / "checkpoints" / "best.pt"
    return RC.parent / "v5_fa2" / "runs" / f"seed{seed}" / "checkpoints" / "best.pt"


def model_meta(ck: Path, group: str, seed: int) -> dict:
    from mambabird.v5.freq_nonlinear import M0LNRFModel

    run_dir = ck.parent.parent
    cfg_path = run_dir / "config_snapshot.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else None
    st = torch.load(ck, map_location="cpu", weights_only=False)
    sd = st["model_state_dict"]
    n_par = sum(v.numel() for v in sd.values() if hasattr(v, "numel"))
    if cfg is not None:
        m = M0LNRFModel(cfg, num_classes=182)
        strict = True
        try:
            m.load_state_dict(sd, strict=True)
            load_ok, err = True, ""
        except Exception as e:  # noqa: BLE001
            load_ok, err = False, f"{type(e).__name__}: {e}"
        n_train = sum(p.numel() for p in m.parameters())
        keys_hash = hashlib.sha256("\n".join(sorted(sd.keys())).encode()).hexdigest()[:16]
        del m
    else:
        load_ok, err, n_train, keys_hash = None, "无 config_snapshot.yaml", None, None
    vm = st.get("val_metrics") or {}
    return {
        "group": group, "seed": seed, "path": str(ck), "sha256": sha(ck),
        "size_mb": round(ck.stat().st_size / 1024 / 1024, 2),
        "epoch": st.get("epoch"), "val_f1_macro": vm.get("f1_macro"),
        "val_acc": vm.get("accuracy"), "model_type": st.get("model_type"),
        "selection_metric": st.get("selection_metric"),
        "n_label_names": len(st.get("label_names") or []),
        "state_dict_numel": n_par, "model_numel": n_train,
        "state_dict_keys_sha": keys_hash, "strict_load_ok": load_ok, "load_error": err,
        "config_path": str(cfg_path) if cfg_path.is_file() else "",
        "specaugment": json.dumps(cfg.get("specaugment"), ensure_ascii=False) if cfg else "",
        "frontend": json.dumps(cfg.get("frontend"), ensure_ascii=False) if cfg else "",
        "fa2_cfg": json.dumps(cfg.get("model", {}).get("fa2"), ensure_ascii=False) if cfg else "",
    }


def load_probs():
    """返回 {group: {seed: (probs(5,n,182), names, y)}}，均对齐到清洁验证集。"""
    man = pd.read_csv(MANI)
    val = man[(man.split == "val") & (~man.exclude_from_clean_eval)]
    keep = set(val.filename)
    out = {"A": {}, "B": {}}
    ref_names, ref_y = None, None
    for seed, d in A_DIRS.items():
        z = np.load(FA2 / d / "predictions.npz", allow_pickle=True)
        files = z["filenames"].astype(str)
        idx = [i for i, f in enumerate(files) if f in keep]
        names = [files[i] for i in idx]
        y = z["labels"].astype(np.int64)[idx]
        out["A"][seed] = (z["probs_FA2"].astype(np.float32)[:, idx, :], names, y)
        ref_names, ref_y = names, y
    for seed in (42, 43, 44):
        z = np.load(RC / f"probs_B_seed{seed}.npz", allow_pickle=True)
        files = z["files"].astype(str)
        pos = {f: i for i, f in enumerate(files)}
        idx = [pos[f] for f in ref_names]
        out["B"][seed] = (z["probs"].astype(np.float32)[:, idx], ref_names, z["y"][idx])
        assert (out["B"][seed][2] == ref_y).all(), f"B seed{seed} 标签顺序不一致"
    return out, ref_names, ref_y


from importlib import import_module
_fm = None


def metrics(p, y, with_auc=True):
    global _fm
    if _fm is None:
        import sys as _s
        _s.path.insert(0, str(Path(__file__).resolve().parent))
        _fm = import_module("00_fast_metrics")
    return _fm.fast_metrics(p, y, with_auc=with_auc)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print("=== 1. 六权重清点 ===")
    inv = []
    for seed in (42, 43, 44):
        for g, ck in (("A", find_a(seed)), ("B", find_b(seed))):
            m = model_meta(ck, g, seed)
            inv.append(m)
            print(f"  {g}{seed}: epoch={m['epoch']} valF1={m['val_f1_macro']:.4f} "
                  f"params={m['model_numel']} strict={m['strict_load_ok']} sha={m['sha256'][:12]}")
    dfi = pd.DataFrame(inv)
    dfi.to_csv(OUT / "checkpoint_inventory.csv", index=False, encoding="utf-8-sig")

    # 一致性检查
    keys = set(dfi.state_dict_keys_sha)
    nums = set(dfi.model_numel)
    if len(keys) != 1 or len(nums) != 1:
        raise SystemExit(f"state_dict 结构不一致: keys={keys} numel={nums}")
    print(f"  六个模型 state_dict 键哈希一致: {list(keys)[0]} | 参数量一致: {list(nums)[0]}")

    print("\n=== 2. 载入概率并保存四种预测 ===")
    probs, names, y = load_probs()
    n = len(names)
    print(f"  清洁验证集 {n} 条（A/B 完全相同的录音 ID）")
    preds_dir = OUT / "predictions"
    preds_dir.mkdir(exist_ok=True)
    for g in ("A", "B"):
        for seed in (42, 43, 44):
            p, _, yy = probs[g][seed]
            avg = p.mean(0)
            np.savez_compressed(preds_dir / f"{g}{seed}.npz",
                                probs_per_window=p.astype(np.float16), probs_avg=avg.astype(np.float16),
                                pred_head=avg.argmax(1).astype(np.int16),
                                pred_avg=avg.argmax(1).astype(np.int16),
                                pred_per_window=p.argmax(2).astype(np.int16),
                                y=yy, files=np.array(names))

    print("\n=== 3. 指标（head / 五窗平均 / 逐窗口）===")
    rows, wrows = [], []
    for g in ("A", "B"):
        for seed in (42, 43, 44):
            p, _, yy = probs[g][seed]
            head, avg = metrics(p[0], yy), metrics(p.mean(0), yy)
            rows.append({"group": g, "seed": seed,
                         **{f"head_{k}": round(float(v), 6) for k, v in head.items()},
                         **{f"avg_{k}": round(float(v), 6) for k, v in avg.items()},
                         "n": int(len(yy)), "n_classes": int(len(np.unique(yy)))})
            for k in range(NW):
                mk = metrics(p[k], yy)
                wrows.append({"group": g, "seed": seed, "window": k, "offset_pct": k * 25,
                              "accuracy": round(float(mk["accuracy"]), 6),
                              "f1_macro_182": round(float(mk["f1_macro_182"]), 6),
                              "f1_macro_174": round(float(mk["f1_macro_174"]), 6),
                              "roc_auc_174": round(float(mk["roc_auc_174"]), 6)})
    mdf = pd.DataFrame(rows)
    mdf.to_csv(OUT / "metrics_per_seed.csv", index=False, encoding="utf-8-sig")
    wdf = pd.DataFrame(wrows)
    wdf.to_csv(OUT / "metrics_per_window.csv", index=False, encoding="utf-8-sig")
    hw = []
    for seed in (42, 43, 44):
        a, b = mdf[(mdf.group == "A") & (mdf.seed == seed)].iloc[0], mdf[(mdf.group == "B") & (mdf.seed == seed)].iloc[0]
        hw.append({"seed": seed,
                   "A_head_f1": a.head_f1_macro_182, "A_avg_f1": a.avg_f1_macro_182,
                   "B_head_f1": b.head_f1_macro_182, "B_avg_f1": b.avg_f1_macro_182,
                   "A_avg_minus_head_pp": (a.avg_f1_macro_182 - a.head_f1_macro_182) * 100,
                   "B_avg_minus_head_pp": (b.avg_f1_macro_182 - b.head_f1_macro_182) * 100,
                   "A_head_acc": a.head_accuracy, "B_head_acc": b.head_accuracy,
                   "A_avg_acc": a.avg_accuracy, "B_avg_acc": b.avg_accuracy})
    pd.DataFrame(hw).to_csv(OUT / "metrics_head_vs_five_window.csv", index=False, encoding="utf-8-sig")
    for r in rows:
        print(f"  {r['group']}{r['seed']}: head F1={r['head_f1_macro_182']*100:.2f}% "
              f"| avg F1={r['avg_f1_macro_182']*100:.2f}% acc={r['avg_accuracy']*100:.2f}% "
              f"auc={r['avg_roc_auc_174']*100:.2f}%")

    print("\n=== 4. 同 seed 配对 Bootstrap（2000，录音级，共用索引）===")
    from scipy import stats as sstats

    def boot(pA, pB, yy, seed):
        rng = np.random.default_rng(1000 + seed)
        dF, dA, dU, dW, dC = [], [], [], [], []
        for it in range(NBOOT):
            idx = rng.integers(0, len(yy), len(yy))
            yb = yy[idx]
            need_auc = it < NBOOT_AUC
            mA = metrics(pA[idx], yb, with_auc=need_auc)
            mB = metrics(pB[idx], yb, with_auc=need_auc)
            dF.append(mB["f1_macro_182"] - mA["f1_macro_182"])
            dA.append(mB["accuracy"] - mA["accuracy"])
            dW.append(mB["f1_weighted"] - mA["f1_weighted"])
            dC.append(mA["ce_on_probs"] - mB["ce_on_probs"])
            if need_auc:   # AUC 只在前 NBOOT_AUC 次重采样上计算（成本高，见报告说明）
                dU.append(mB["roc_auc_174"] - mA["roc_auc_174"])
        ci = lambda v: [float(np.percentile(v, 2.5) * 100), float(np.percentile(v, 97.5) * 100)]  # noqa: E731
        return {"dF1_pp": float(np.mean(dF) * 100), "dF1_ci_lo": ci(dF)[0], "dF1_ci_hi": ci(dF)[1],
                "dAcc_pp": float(np.mean(dA) * 100), "dAcc_ci_lo": ci(dA)[0], "dAcc_ci_hi": ci(dA)[1],
                "dAUC_pp": float(np.mean(dU) * 100), "dAUC_ci_lo": ci(dU)[0], "dAUC_ci_hi": ci(dU)[1],
                "dWF1_pp": float(np.mean(dW) * 100), "dCE_drop": float(np.mean(dC)),
                "p_B_better_f1": float(np.mean(np.array(dF) > 0)),
                "p_B_better_acc": float(np.mean(np.array(dA) > 0)),
                "p_B_better_auc": float(np.mean(np.array(dU) > 0))}

    brows = []
    for seed in (42, 43, 44):
        pA = probs["A"][seed][0].mean(0)
        pB = probs["B"][seed][0].mean(0)
        b = boot(pA, pB, y, seed)
        brows.append({"seed": seed, **{k: round(v, 4) for k, v in b.items()}})
        print(f"  seed{seed}: ΔF1 {b['dF1_pp']:+.2f} [{b['dF1_ci_lo']:+.2f},{b['dF1_ci_hi']:+.2f}] "
              f"P(B>A)={b['p_B_better_f1']:.3f} | ΔAcc {b['dAcc_pp']:+.2f} | ΔAUC {b['dAUC_pp']:+.3f}")
    bdf = pd.DataFrame(brows)
    bdf.to_csv(OUT / "paired_bootstrap_per_seed.csv", index=False, encoding="utf-8-sig")

    print("\n=== 5. 跨 seed 统计 ===")
    dF = bdf.dF1_pp.values
    dA = bdf.dAcc_pp.values
    dU = bdf.dAUC_pp.values
    t, p = sstats.ttest_rel([0, 0, 0], dF)  # 单样本 t（H0: Δ=0）
    t = float(np.mean(dF) / (np.std(dF, ddof=1) / math.sqrt(3)))
    p = float(2 * sstats.t.sf(abs(t), df=2))
    crows = []
    for name, arr in (("Macro-F1(182)", dF), ("Accuracy", dA), ("Macro-AUC(174)", dU)):
        crows.append({"metric": name, "mean_pp": round(float(np.mean(arr)), 3),
                      "std_pp": round(float(np.std(arr, ddof=1)), 3),
                      "min_pp": round(float(np.min(arr)), 3), "max_pp": round(float(np.max(arr)), 3),
                      "n_positive": int(np.sum(arr > 0)), "n_seeds": 3,
                      "paired_t": round(t if name.startswith("Macro-F1") else float(np.mean(arr) / (np.std(arr, ddof=1) / math.sqrt(3))), 3),
                      "p_value": round(p if name.startswith("Macro-F1") else
                                       float(2 * sstats.t.sf(abs(np.mean(arr) / (np.std(arr, ddof=1) / math.sqrt(3))), df=2)), 4),
                      "note": "n=3，检验效力有限；p 值为配对 t 检验（df=2）"})
    cdf = pd.DataFrame(crows)
    cdf.to_csv(OUT / "cross_seed_statistics.csv", index=False, encoding="utf-8-sig")
    print(cdf.to_string(index=False))

    print("\n=== 6. 位置鲁棒性 ===")
    pr = []
    for g in ("A", "B"):
        for seed in (42, 43, 44):
            w = wdf[(wdf.group == g) & (wdf.seed == seed)].sort_values("window")
            pr.append({"group": g, "seed": seed,
                       "w0_f1": w.f1_macro_182.iloc[0],
                       "w1_4_mean_f1": w.f1_macro_182.iloc[1:].mean(),
                       "head_tail_gap_pp": (w.f1_macro_182.iloc[0] - w.f1_macro_182.iloc[1:].mean()) * 100,
                       "avg5_minus_head_pp": (w.f1_macro_182.mean() - w.f1_macro_182.iloc[0]) * 100,
                       "w0_acc": w.accuracy.iloc[0], "w1_4_mean_acc": w.accuracy.iloc[1:].mean()})
    prdf = pd.DataFrame(pr)
    # A/B 差
    extra = []
    for seed in (42, 43, 44):
        ra = prdf[(prdf.group == "A") & (prdf.seed == seed)].iloc[0]
        rb = prdf[(prdf.group == "B") & (prdf.seed == seed)].iloc[0]
        extra.append({"group": "B-A", "seed": seed,
                      "w0_f1": rb.w0_f1 - ra.w0_f1, "w1_4_mean_f1": rb.w1_4_mean_f1 - ra.w1_4_mean_f1,
                      "head_tail_gap_pp": rb.head_tail_gap_pp - ra.head_tail_gap_pp,
                      "avg5_minus_head_pp": rb.avg5_minus_head_pp - ra.avg5_minus_head_pp,
                      "w0_acc": rb.w0_acc - ra.w0_acc, "w1_4_mean_acc": rb.w1_4_mean_acc - ra.w1_4_mean_acc})
    prdf = pd.concat([prdf, pd.DataFrame(extra)], ignore_index=True)
    prdf.to_csv(OUT / "position_robustness_analysis.csv", index=False, encoding="utf-8-sig")
    print(prdf.round(4).to_string(index=False))

    # 保存汇总
    summ = {
        "n_val": n, "n_classes_present": int(len(np.unique(y))), "n_boot": NBOOT, "n_boot_auc": NBOOT_AUC,
        "protocol": {"sr": 32000, "clip_s": 5.0, "n_mels": 128, "n_fft": 1024,
                     "hop": 320, "win": 1024, "windows": [0, 25, 50, 75, 100],
                     "agg": "softmax 概率算术平均", "specaug": "off (eval)", "decode": "原始 OGG 在线解码"},
        "per_seed": brows, "cross_seed": crows,
        "criteria": {
            "mean_dF1_pp": float(np.mean(dF)), "n_positive": int(np.sum(dF > 0)),
            "w1_4_improved": bool(np.mean([r["w1_4_mean_f1"] for r in extra]) > 0),
            "head_delta_pp": float(np.mean([r["w0_f1"] for r in extra]) * 100),
            "verdict": "A" if (np.mean(dF) >= 1.0 and np.sum(dF > 0) >= 2) else "B/C",
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT / "randomcrop_ablation_summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=2),
                                                         encoding="utf-8")
    (OUT / "evaluation_config.json").write_text(json.dumps(summ["protocol"], ensure_ascii=False, indent=2),
                                               encoding="utf-8")
    print(f"\n完成 {summ['elapsed_s']}s | 判据: mean={np.mean(dF):+.2f} pp, positive={int(np.sum(dF>0))}/3, "
          f"w1_4={np.mean([r['w1_4_mean_f1'] for r in extra])*100:+.2f} pp, head={np.mean([r['w0_f1'] for r in extra])*100:+.2f} pp")


if __name__ == "__main__":
    main()
