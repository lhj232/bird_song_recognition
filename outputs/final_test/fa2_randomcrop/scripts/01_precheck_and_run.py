# -*- coding: utf-8 -*-
"""最终测试执行前检查（8 项，不推理）+ 正式评估入口（--confirm-run 才跑）。

输出目录：outputs/final_test/fa2_randomcrop/
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"D:\Projects\MambaBird")
OUT = ROOT / "outputs" / "final_test" / "fa2_randomcrop"
FREEZE = ROOT / "outputs" / "v6_model_freeze"
MANI = ROOT / "outputs" / "v6_perch_fusion" / "provenance" / "clean_split_manifest.csv"
LABEL_MAP = ROOT / "outputs" / "v6_perch_fusion" / "features" / "label_map.json"
N, SR, NW = 160000, 32000, 5
MODELS = {
    "A42": ROOT / "outputs/v5_fa2/runs/V5_FA2_LNRF_seed42_m0lnrf_s42_20261123_163105",
    "B42": ROOT / "outputs/v6_fa2_randomcrop/runs/V5_FA2_RANDCROP_m0lnrf_s42_20261124_204936",
    "B43": ROOT / "outputs/v6_fa2_randomcrop/runs/V5_FA2_RANDCROP_m0lnrf_s43_20261124_210631",
    "B44": ROOT / "outputs/v6_fa2_randomcrop/runs/V5_FA2_RANDCROP_m0lnrf_s44_20261124_212456",
}


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def precheck() -> dict:
    res = {}
    inv = pd.read_csv(FREEZE / "model_freeze_manifest.csv")
    # 1/2 检查点存在 + SHA 匹配
    ck = []
    for name, run in MODELS.items():
        p = run / "checkpoints" / "best.pt"
        row = inv[(inv.group == name[0]) & (inv.seed == int(name[1:]))].iloc[0]
        item = {"model": name, "path": str(p), "exists": p.is_file()}
        if p.is_file():
            item["sha256"] = sha(p)
            item["freeze_sha256"] = row.sha256
            item["sha_match"] = item["sha256"] == row.sha256
        ck.append(item)
    res["checkpoints"] = ck

    # 3 测试清单
    tm = pd.read_csv(FREEZE / "final_test_manifest.csv")
    q = pd.read_csv(FREEZE / "test_quarantine_manifest.csv")
    res["test_manifest"] = {
        "rows": len(tm), "expected": 2444,
        "quarantined": len(q), "quarantined_files": q.filename.tolist(),
        "quarantined_not_in_manifest": bool(not set(q.filename) & set(tm.filename)),
        "classes_present": int(tm.label.nunique()),
        "dup_xc_ids_within_test": int(tm.xc_id.duplicated().sum()),
    }

    # 4 标签映射
    lm = json.loads(LABEL_MAP.read_text(encoding="utf-8"))
    res["label_map"] = {"n": len(lm), "first3": lm[:3], "unique": len(set(lm)) == len(lm),
                        "covers_test_labels": bool(set(tm.label) <= set(lm))}

    # 5/6 代码检查
    code = (ROOT / "outputs/v6_model_freeze/scripts/04_test_eval_ready.py").read_text(encoding="utf-8")
    fm = (ROOT / "outputs/v6_fa2_randomcrop/final_evaluation/scripts/00_fast_metrics.py").read_text(encoding="utf-8")
    res["code"] = {
        "five_window_formula": "round(k * ms / (NW - 1))" in code or "round(k * ms / (NW - 1)" in code,
        "prob_mean": "probs.mean(0)" in code,
        "f1_182_labels_all": "labels=LABELS" in fm and "average=\"macro\"" in fm,
        "f1_present_via_present_labels": "labels=present" in fm,
        "auc_present_only": "probs[:, present]" in fm,
    }

    # 7 测试集是否已被使用（查找历史产物）
    # 仅认定"测试集评估结果"文件的精确名称；排除依赖包/源码快照/审计文件
    RESULT_NAMES = {"test_metrics.json", "test_predictions.csv", "test_probs.npz",
                    "final_test_report.md", "bootstrap_results.json"}
    prior = []
    for q in (ROOT / "outputs").rglob("*"):
        if not q.is_file() or q.name not in RESULT_NAMES:
            continue
        s = str(q).replace("\\", "/")
        if "/env/" in s or "site-packages" in s or "/tests/" in s or "__pycache__" in s:
            continue
        if str(OUT) in str(q):
            continue
        prior.append(str(q.relative_to(ROOT)))
    res["prior_test_artifacts"] = sorted(set(prior))
    res["val_artifacts_note"] = "outputs/v5_random_crop 与 v6_fa2_randomcrop 的 per_class 文件均为验证集产物（含 n_val 字段），不计入测试集使用"

    # 8 是否覆盖已有结果
    RESULT_FILES = ("test_metrics.json", "test_predictions.csv", "bootstrap_results.json",
                    "per_class_metrics.csv", "confusion_matrix.csv")
    existing_results = [q.name for q in OUT.rglob("*") if q.is_file() and q.name in RESULT_FILES] if OUT.exists() else []
    res["output_dir"] = {"path": str(OUT), "exists": OUT.exists(),
                         "result_files_present": existing_results,
                         "non_empty": bool(existing_results)}

    ok = (all(c["exists"] and c.get("sha_match") for c in ck)
          and res["test_manifest"]["rows"] == 2444
          and res["test_manifest"]["quarantined_not_in_manifest"]
          and res["label_map"]["n"] == 182 and res["label_map"]["covers_test_labels"]
          and all(res["code"].values())
          and not res["prior_test_artifacts"]
          and not res["output_dir"]["non_empty"])
    res["all_passed"] = bool(ok)
    return res


def write_precheck(res: dict):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "precheck.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    L = ["# 最终测试执行前检查报告", "",
         f"生成时间：{time.strftime('%Y-%m-%d %H:%M')} ｜ **本步骤未推理**", "",
         "| # | 检查项 | 结果 |", "|---|---|---|",
         f"| 1 | 四个检查点存在 | {'✅' if all(c['exists'] for c in res['checkpoints']) else '❌'} |",
         f"| 2 | SHA256 与冻结清单一致 | {'✅ 4/4' if all(c.get('sha_match') for c in res['checkpoints']) else '❌'} |",
         f"| 3 | 测试清单 = 2,444 条、3 条已隔离且不在清单内 | {'✅' if res['test_manifest']['rows']==2444 and res['test_manifest']['quarantined_not_in_manifest'] else '❌'} |",
         f"| 4 | 标签映射为 182 类且覆盖测试标签 | {'✅' if res['label_map']['n']==182 and res['label_map']['covers_test_labels'] else '❌'} |",
         f"| 5 | 五窗口推理逻辑 | {'✅' if res['code']['five_window_formula'] and res['code']['prob_mean'] else '❌'} |",
         f"| 6 | F1(182) / F1(169) 实现 | {'✅' if res['code']['f1_182_labels_all'] and res['code']['f1_present_via_present_labels'] else '❌'} |",
         f"| 7 | 测试集此前未被使用 | {'✅ 无历史测试产物' if not res['prior_test_artifacts'] else '❌ 发现产物: '+str(res['prior_test_artifacts'])} |",
         f"| 8 | 不会覆盖已有结果 | {'✅ 输出目录为空/不存在' if not res['output_dir']['non_empty'] else '❌ 目录非空'} |",
         "", "## 检查点哈希", "",
         "| 模型 | 路径 | SHA256 | 匹配冻结清单 |", "|---|---|---|---|"]
    for c in res["checkpoints"]:
        L.append(f"| {c['model']} | `{Path(c['path']).parent.parent.name}` | `{str(c.get('sha256'))[:24]}…` | "
                 f"{'✅' if c.get('sha_match') else '❌'} |")
    L += ["", "## 测试清单", "",
          f"- 记录数：**{res['test_manifest']['rows']}**（期望 2,444）",
          f"- 类别数：**{res['test_manifest']['classes_present']}**",
          f"- 已隔离 3 条：`{', '.join(res['test_manifest']['quarantined_files'])}`，均**不在**清单中："
          f"{'✅' if res['test_manifest']['quarantined_not_in_manifest'] else '❌'}",
          f"- 测试集内同 XC ID 重复：{res['test_manifest']['dup_xc_ids_within_test']}",
          "", f"**总结论：{'全部通过，可以执行正式测试' if res['all_passed'] else '存在未通过项，停止执行'}**", ""]
    (OUT / "precheck_report.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


def run_eval():
    import torch
    import torchaudio
    import yaml
    from importlib import import_module

    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "outputs/v6_fa2_randomcrop/final_evaluation/scripts"))
    fm = import_module("00_fast_metrics")
    from mambabird.v5.freq_nonlinear import M0LNRFModel

    tm = pd.read_csv(FREEZE / "final_test_manifest.csv")
    lm = json.loads(LABEL_MAP.read_text(encoding="utf-8"))
    l2i = {c: i for i, c in enumerate(lm)}
    names = tm.filename.tolist()
    y = tm.label.map(l2i).values.astype(np.int64)
    audio_root = ROOT / "data_raw/birdclef2024/train_audio"
    print(f"  测试集 {len(names)} 条 | 类别 {len(np.unique(y))}")

    # 依次装载四个模型（同时驻留显存）
    models, cfgs = {}, {}
    t_load = time.time()
    for name, run in MODELS.items():
        cfg = yaml.safe_load((run / "config_snapshot.yaml").read_text(encoding="utf-8"))
        assert int(cfg["data"]["sample_rate"]) == SR and int(cfg["data"]["clip_duration"]) == 5
        fe = cfg["frontend"]
        assert (fe["n_mels"], fe["n_fft"], fe["hop_length"], fe["win_length"]) == (128, 1024, 320, 1024)
        m = M0LNRFModel(cfg, num_classes=182).cuda().eval()
        st = torch.load(run / "checkpoints/best.pt", map_location="cpu", weights_only=False)
        m.load_state_dict(st["model_state_dict"], strict=True)
        models[name], cfgs[name] = m, cfg
    load_s = time.time() - t_load
    torch.cuda.reset_peak_memory_stats()

    probs = {k: np.zeros((NW, len(names), 182), dtype=np.float32) for k in MODELS}
    BATCH = 32
    t0 = time.time()
    with torch.inference_mode():
        for k in range(NW):
            buf, bidx = [], []
            for i, name in enumerate(names):
                p = audio_root / name
                L = torchaudio.info(str(p)).num_frames
                ms = max(0, L - N)
                st = int(round(k * ms / (NW - 1)))
                w, _ = torchaudio.load(str(p), frame_offset=st, num_frames=N)
                w = w.mean(dim=0) if w.shape[0] > 1 else w.squeeze(0)
                if w.shape[0] < N:
                    w = torch.nn.functional.pad(w, (0, N - w.shape[0]))
                buf.append(w[:N]); bidx.append(i)
                if len(buf) == BATCH:
                    xb = torch.stack(buf).cuda()
                    for mname, m in models.items():
                        probs[mname][k, bidx] = torch.softmax(m(xb, None).float(), 1).cpu().numpy()
                    buf, bidx = [], []
            if buf:
                xb = torch.stack(buf).cuda()
                for mname, m in models.items():
                    probs[mname][k, bidx] = torch.softmax(m(xb, None).float(), 1).cpu().numpy()
            print(f"    window {k} done ({time.time()-t0:.0f}s)", flush=True)
    infer_s = time.time() - t0
    peak_mb = torch.cuda.max_memory_allocated() / 1024 / 1024

    present = np.unique(y)
    results, per_class_rows, cm_rows, boot = {}, [], [], {}
    for name in MODELS:
        p5 = probs[name]
        avg = p5.mean(0)
        hm = fm.fast_metrics(p5[0], y)
        am = fm.fast_metrics(avg, y)
        results[name] = {"head": {k: round(float(v), 6) for k, v in hm.items()},
                         "five_window": {k: round(float(v), 6) for k, v in am.items()},
                         "n_classes_present": int(len(present))}
        from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
        pr, rc, f1, sup = precision_recall_fscore_support(y, avg.argmax(1), labels=np.arange(182), zero_division=0)
        for c in range(182):
            per_class_rows.append({"model": name, "class_idx": c, "class_label": lm[c] if c < len(lm) else "",
                                   "support": int(sup[c]), "precision": float(pr[c]),
                                   "recall": float(rc[c]), "f1": float(f1[c])})
        cm = confusion_matrix(y, avg.argmax(1), labels=np.arange(182))
        for i in range(182):
            for j in range(182):
                if cm[i, j]:
                    cm_rows.append({"model": name, "true_idx": i, "pred_idx": j, "count": int(cm[i, j])})
        np.save(OUT / f"cm_{name}.npy", cm)
        # bootstrap（AUC 用前 500 次）
        rng = np.random.default_rng(20261125)
        d = []
        for it in range(2000):
            idx = rng.integers(0, len(y), len(y))
            d.append(fm.fast_metrics(avg[idx], y[idx], with_auc=(it < 500)))
        rec = {"f1_182": [], "f1_169": [], "acc": [], "wf1": [], "auc169": []}
        for v in d:
            rec["f1_182"].append(v["f1_macro_182"]); rec["f1_169"].append(v["f1_macro_174"])
            rec["acc"].append(v["accuracy"]); rec["wf1"].append(v["f1_weighted"])
            if np.isfinite(v["roc_auc_174"]):
                rec["auc169"].append(v["roc_auc_174"])
        boot[name] = {k: {"mean": float(np.mean(v)), "ci_lo": float(np.percentile(v, 2.5)),
                          "ci_hi": float(np.percentile(v, 97.5)), "n": len(v)} for k, v in rec.items()}
        np.savez_compressed(OUT / f"probs_{name}.npz", probs=p5.astype(np.float16), y=y,
                            files=np.array(names))
        print(f"  {name}: F1(182)={am['f1_macro_182']*100:.2f}% F1(169)={am['f1_macro_174']*100:.2f}% "
              f"Acc={am['accuracy']*100:.2f}%")

    pd.DataFrame(per_class_rows).to_csv(OUT / "per_class_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(cm_rows).to_csv(OUT / "confusion_matrix.csv", index=False, encoding="utf-8-sig")
    (OUT / "bootstrap_results.json").write_text(json.dumps(boot, ensure_ascii=False, indent=2), encoding="utf-8")

    # test_predictions.csv
    rows = []
    for i, name in enumerate(names):
        r = {"filename": name, "true_label": tm.label.iloc[i], "true_idx": int(y[i])}
        for mname in MODELS:
            avg = probs[mname][:, i, :].mean(0)
            r[f"{mname}_pred_idx"] = int(avg.argmax())
            r[f"{mname}_pred_label"] = lm[int(avg.argmax())]
            r[f"{mname}_conf"] = round(float(avg.max()), 6)
            r[f"{mname}_correct"] = bool(avg.argmax() == y[i])
        rows.append(r)
    pd.DataFrame(rows).to_csv(OUT / "test_predictions.csv", index=False, encoding="utf-8-sig")

    env = {
        "generated": time.strftime("%Y-%m-%d %H:%M"), "python": sys.version.split()[0],
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "n_test": len(names), "n_classes_present": int(len(present)), "n_classes_target": 182,
        "windows": NW, "window_offsets_pct": [0, 25, 50, 75, 100], "sr": SR, "clip_samples": N,
        "decode": "torchaudio.load(seek) 原始 OGG", "specaug": "off (eval)",
        "aggregation": "5 窗口 softmax 算术平均", "bootstrap": 2000, "bootstrap_auc": 500,
        "load_seconds": round(load_s, 2), "inference_seconds": round(infer_s, 1),
        "per_window_ms": round(infer_s / (len(names) * NW) * 1000, 1),
        "peak_gpu_mb": round(peak_mb, 1),
        "models": list(MODELS), "checkpoint_sha256": {k: sha(MODELS[k] / "checkpoints/best.pt") for k in MODELS},
    }
    (OUT / "test_environment.json").write_text(json.dumps(env, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "test_metrics.json").write_text(json.dumps(
        {"n_test": len(names), "n_classes_present": int(len(present)), "models": results},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n  完成：加载 {load_s:.1f}s | 推理 {infer_s:.0f}s | 峰值 {peak_mb:.0f} MB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm-run", action="store_true")
    a = ap.parse_args()
    res = precheck()
    write_precheck(res)
    if not a.confirm_run:
        print("\n[干跑] 未推理。确认后加 --confirm-run 执行。")
        return
    if not res["all_passed"]:
        raise SystemExit("检查未通过，拒绝执行正式测试")
    run_eval()


if __name__ == "__main__":
    main()
