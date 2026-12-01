# -*- coding: utf-8 -*-
"""FA2 vs M0 识别诊断（只读，复用既有预测）。

产出：per_class / confusion_pairs / sample_error / window_position / showcase_candidates
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"D:\Projects\MambaBird")
OUT = ROOT / "outputs" / "v6_fa2_diagnostics"
FA2 = ROOT / "outputs" / "v5_fa2"
MANIFEST = ROOT / "outputs" / "v6_perch_fusion" / "provenance" / "clean_split_manifest.csv"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "v5"))
import run_raw_pipeline_eval as R  # noqa: E402
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support  # noqa: E402

LABELS = np.arange(182)
SEED_DIRS = {42: "eval", 43: "eval_seed43", 44: "eval_seed44"}


def load_seed(seed):
    z = np.load(FA2 / SEED_DIRS[seed] / "predictions.npz", allow_pickle=True)
    return {k: z[k] for k in z.files}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    man = pd.read_csv(MANIFEST)
    val = man[(man.split == "val") & (~man.exclude_from_clean_eval)]
    keep = set(val.filename)
    label_of = dict(zip(val.filename, val.label))
    sci_of = dict(zip(val.filename, val.scientific_name))
    dur_of = dict(zip(val.filename, val.duration_s))
    print(f"清洁验证集: {len(val)} 条（已排除 {int(((man.split=='val') & man.exclude_from_clean_eval).sum())} 条）")

    s42 = load_seed(42)
    files = s42["filenames"].astype(str)
    idx = [i for i, f in enumerate(files) if f in keep]
    files = files[idx]
    y = s42["labels"].astype(np.int64)[idx]
    P = {"M0": s42["probs_Aprime"].astype(np.float32)[:, idx, :],
         "FA2": s42["probs_FA2"].astype(np.float32)[:, idx, :]}
    print(f"对齐后: {len(files)} 条, 类别 {len(np.unique(y))}")

    avg = {k: v.mean(0) for k, v in P.items()}
    top1 = {k: a.argmax(1) for k, a in avg.items()}
    top5 = {k: np.argsort(-a, axis=1)[:, :5] for k, a in avg.items()}
    conf = {k: a.max(1) for k, a in avg.items()}
    correct = {k: (top1[k] == y) for k in avg}
    cat = np.where(~correct["FA2"], "D", np.where(~correct["M0"], "A", "C"))
    # B: M0 正确、FA2 错误
    cat = np.where(correct["M0"] & ~correct["FA2"], "B", cat)
    print(f"四类: A={int((cat=='A').sum())} B={int((cat=='B').sum())} C={int((cat=='C').sum())} D={int((cat=='D').sum())}")

    # ---------- 1. 逐类指标 ----------
    rows = []
    for k in ("M0", "FA2"):
        pr, rc, f1, sup = precision_recall_fscore_support(y, top1[k], labels=LABELS, zero_division=0)
        for c in LABELS:
            n_c = int((y == c).sum())
            top5_hit = float(np.mean([y[i] in top5[k][i] for i in np.where(y == c)[0]])) if n_c else np.nan
            rows.append({"model": k, "class_idx": int(c), "support": n_c,
                         "precision": round(float(pr[c]), 5), "recall": round(float(rc[c]), 5),
                         "f1": round(float(f1[c]), 5),
                         "correct": int(((y == c) & correct[k]).sum()),
                         "wrong": int(n_c - ((y == c) & correct[k]).sum()),
                         "top5_hit_rate": None if np.isnan(top5_hit) else round(top5_hit, 5)})
    pc = pd.DataFrame(rows)
    wide = pc.pivot(index="class_idx", columns="model")
    comp = pd.DataFrame({
        "class_idx": wide.index,
        "support": wide[("support", "M0")].values,
        "precision_M0": wide[("precision", "M0")].values, "precision_FA2": wide[("precision", "FA2")].values,
        "recall_M0": wide[("recall", "M0")].values, "recall_FA2": wide[("recall", "FA2")].values,
        "f1_M0": wide[("f1", "M0")].values, "f1_FA2": wide[("f1", "FA2")].values,
        "top5_M0": wide[("top5_hit_rate", "M0")].values, "top5_FA2": wide[("top5_hit_rate", "FA2")].values,
        "correct_M0": wide[("correct", "M0")].values, "correct_FA2": wide[("correct", "FA2")].values,
    })
    comp["delta_f1_pp"] = ((comp.f1_FA2 - comp.f1_M0) * 100).round(3)
    comp["delta_recall_pp"] = ((comp.recall_FA2 - comp.recall_M0) * 100).round(3)
    comp["scientific_name"] = comp.class_idx.map(lambda c: sci_of.get(files[np.where(y == c)[0][0]]) if (y == c).any() else None)
    comp.to_csv(OUT / "per_class_comparison.csv", index=False, encoding="utf-8-sig")

    # 三个 seed 的逐类 delta（一致性）
    seed_delta = {}
    for s in (43, 44):
        z = load_seed(s)
        f2 = z["filenames"].astype(str)
        i2 = [i for i, f in enumerate(f2) if f in keep]
        # 按 keep 的顺序对齐
        pos = {f: j for j, f in enumerate(f2)}
        order = [pos[f] for f in files]
        y2 = z["labels"].astype(np.int64)[order]
        assert (y2 == y).all(), f"seed{s} 标签顺序不一致"
        a0 = z["probs_Aprime"].astype(np.float32)[:, order, :].mean(0)
        a2 = z["probs_FA2"].astype(np.float32)[:, order, :].mean(0)
        f1_0 = precision_recall_fscore_support(y, a0.argmax(1), labels=LABELS, zero_division=0)[2]
        f1_2 = precision_recall_fscore_support(y, a2.argmax(1), labels=LABELS, zero_division=0)[2]
        seed_delta[s] = (f1_2 - f1_0) * 100
    comp["delta_f1_seed43_pp"] = np.round(seed_delta[43], 3)
    comp["delta_f1_seed44_pp"] = np.round(seed_delta[44], 3)
    comp["n_seeds_positive"] = ((comp[["delta_f1_pp", "delta_f1_seed43_pp", "delta_f1_seed44_pp"]] > 0).sum(1))
    comp.to_csv(OUT / "per_class_comparison.csv", index=False, encoding="utf-8-sig")

    # ---------- 2. 混淆对 ----------
    cm = {k: confusion_matrix(y, top1[k], labels=LABELS) for k in ("M0", "FA2")}
    pairs = []
    for i in range(182):
        for j in range(182):
            if i == j:
                continue
            c0, c2 = int(cm["M0"][i, j]), int(cm["FA2"][i, j])
            if c0 + c2 == 0:
                continue
            pairs.append({"true_idx": i, "pred_idx": j, "count_M0": c0, "count_FA2": c2,
                          "delta": c2 - c0, "support_true": int((y == i).sum()),
                          "true_sci": sci_of.get(files[np.where(y == i)[0][0]], None) if (y == i).any() else None,
                          "pred_sci": sci_of.get(files[np.where(y == j)[0][0]], None) if (y == j).any() else None})
    cp = pd.DataFrame(pairs).sort_values(["count_M0", "count_FA2"], ascending=False)
    cp.to_csv(OUT / "confusion_pairs.csv", index=False, encoding="utf-8-sig")

    # ---------- 3. 样本级 ----------
    samp = pd.DataFrame({
        "filename": files, "label_idx": y,
        "scientific_name": [sci_of.get(f) for f in files],
        "duration_s": [dur_of.get(f) for f in files],
        "m0_top1": top1["M0"], "fa2_top1": top1["FA2"],
        "m0_conf": conf["M0"].round(5), "fa2_conf": conf["FA2"].round(5),
        "m0_correct": correct["M0"], "fa2_correct": correct["FA2"],
        "group": cat,
        "m0_top5": ["|".join(map(str, t)) for t in top5["M0"]],
        "fa2_top5": ["|".join(map(str, t)) for t in top5["FA2"]],
        "windows_agree_m0": [len(set(P["M0"][:, i, :].argmax(1))) == 1 for i in range(len(y))],
        "windows_agree_fa2": [len(set(P["FA2"][:, i, :].argmax(1))) == 1 for i in range(len(y))],
    })
    samp["avg_gain_vs_win0_m0"] = (correct["M0"] & (P["M0"][0].argmax(1) != y))
    samp["avg_gain_vs_win0_fa2"] = (correct["FA2"] & (P["FA2"][0].argmax(1) != y))
    samp.to_csv(OUT / "sample_error_analysis.csv", index=False, encoding="utf-8-sig")

    # ---------- 4. 窗口位置 ----------
    wrows = []
    for k in range(5):
        r = {"window": k, "offset_pct": k * 25}
        for name, key in (("M0", "M0"), ("FA2", "FA2")):
            pk = P[key][k]
            met = R.evaluate(pk, y, np.unique(y), LABELS)[0]
            r[f"acc_{name}"] = round(met["accuracy"], 5)
            r[f"f1_{name}"] = round(met["f1_macro_182"], 5)
            r[f"correct_n_{name}"] = int((pk.argmax(1) == y).sum())
        wrows.append(r)
    for name in ("M0", "FA2"):
        met = R.evaluate(avg[name], y, np.unique(y), LABELS)[0]
        wrows.append({"window": "avg5", "offset_pct": None,
                      f"acc_{name}": round(met["accuracy"], 5),
                      f"f1_{name}": round(met["f1_macro_182"], 5),
                      f"correct_n_{name}": int(correct[name].sum())})
    wp = pd.DataFrame(wrows)
    wp.to_csv(OUT / "window_position_analysis.csv", index=False, encoding="utf-8-sig")

    # ---------- 5. 展示候选 ----------
    def pick(mask, n, tag):
        sub = samp[mask].copy()
        if sub.empty:
            return []
        sub = sub.sort_values("fa2_conf", ascending=False).head(n)
        return [{"filename": r.filename, "group": tag, "label": r.scientific_name,
                 "fa2_top1": r.fa2_top1, "m0_top1": r.m0_top1,
                 "fa2_conf": r.fa2_conf, "m0_conf": r.m0_conf, "duration_s": r.duration_s} for r in sub.itertuples()]

    show = (pick(samp.group == "C", 6, "both_correct") +
            pick(samp.group == "A", 6, "fa2_fixes_m0") +
            pick(samp.group == "B", 6, "fa2_regression") +
            pick(samp.group == "D", 6, "both_wrong") +
            pick((~samp.windows_agree_fa2) & samp.fa2_correct, 3, "fa2_windows_disagree_but_avg_ok"))
    sc = pd.DataFrame(show)
    sc["note"] = sc.group.map({"both_correct": "可用于演示正确识别", "fa2_fixes_m0": "用于说明 FA2 的改进",
                               "fa2_regression": "如实展示 FA2 的退步案例", "both_wrong": "如实展示失败案例",
                               "fa2_windows_disagree_but_avg_ok": "展示多窗口平均的作用"})
    sc.to_csv(OUT / "showcase_candidates.csv", index=False, encoding="utf-8-sig")

    # ---------- 汇总 JSON ----------
    def mets(p):
        return R.evaluate(p, y, np.unique(y), LABELS)[0]
    summary = {
        "n_clean_val": int(len(y)), "n_classes_present": int(len(np.unique(y))),
        "groups": {g: int((cat == g).sum()) for g in "ABCD"},
        "metrics": {k: {kk: round(float(vv), 6) for kk, vv in mets(avg[k]).items()} for k in ("M0", "FA2")},
        "window_metrics": wrows,
        "consistency": {
            "m0_all_windows_agree": float(np.mean([len(set(P["M0"][:, i, :].argmax(1))) == 1 for i in range(len(y))])),
            "fa2_all_windows_agree": float(np.mean([len(set(P["FA2"][:, i, :].argmax(1))) == 1 for i in range(len(y))])),
            "m0_avg_rescues_window0_errors": int(samp.avg_gain_vs_win0_m0.sum()),
            "fa2_avg_rescues_window0_errors": int(samp.avg_gain_vs_win0_fa2.sum()),
        },
        "top_confusions": cp.head(20).to_dict("records"),
        "worst_f1": comp.nsmallest(20, "f1_M0").merge(comp.nsmallest(20, "f1_FA2"), how="outer"),
        "class_stats": {
            "support_median": float(np.median([int((y == c).sum()) for c in np.unique(y)])),
            "support_min": int(min((y == c).sum() for c in np.unique(y))),
            "support_max": int(max((y == c).sum() for c in np.unique(y))),
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT / "diagnosis_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str),
                                                encoding="utf-8")
    print(f"\n完成 {summary['elapsed_s']}s")
    print(f"  M0  F1 {summary['metrics']['M0']['f1_macro_182']*100:.2f}% | FA2 {summary['metrics']['FA2']['f1_macro_182']*100:.2f}%")
    print(f"  全部窗口一致率: M0 {summary['consistency']['m0_all_windows_agree']*100:.1f}% "
          f"FA2 {summary['consistency']['fa2_all_windows_agree']*100:.1f}%")
    print(f"  平均挽回窗口0错误: M0 {summary['consistency']['m0_avg_rescues_window0_errors']} "
          f"FA2 {summary['consistency']['fa2_avg_rescues_window0_errors']}")


if __name__ == "__main__":
    main()
