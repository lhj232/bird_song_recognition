# -*- coding: utf-8 -*-
"""V7-C：OOF 交叉拟合核验、口径统一、Perch/Fusion vs B42 事件优势复核、策略候选。"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, r"D:\Projects\MambaBird\outputs\external_validation\wabad_temporal_stability_v1\v7b")
from common import (MODELS, O, SHORT, V7B, W, apply_method, assign_folds, hysteresis,  # noqa: E402
                    load, match)

RNG = np.random.default_rng(20261126)
NBOOT = 2000
ON_GRID = [0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20]
OUT = Path(r"D:\Projects\MambaBird\outputs\final_research")
OUT.mkdir(parents=True, exist_ok=True)


def load_truth():
    ann = pd.read_csv(W / "wabad_precheck" / "wabad_birdclef_matched_annotations.csv")
    mp = pd.read_csv(W / "wabad_preflight_audit/label_mapping_audit.csv")
    sci = dict(zip(mp["wabad_scientific_name"], mp["birdclef_label"]))
    ann["code"] = ann["Species"].map(sci)
    ann = ann[ann.code.notna()]
    recs = sorted(pd.read_csv(O / "unified_window_labels.csv").recording_id.unique())
    truth = {}
    for r in recs:
        ev, seen = [], set()
        for x in ann[ann.Recording == r].itertuples():
            s = max(0.0, float(getattr(x, "_4"))); t = min(60.0, float(getattr(x, "_5")))
            if t <= s:
                continue
            k = (x.code, round(s, 2), round(t, 2))
            if k in seen:
                continue
            seen.add(k); ev.append({"code": x.code, "start": s, "end": t})
        truth[r] = ev
    return truth


def smooth_rec(probs, meta, method="smooth3"):
    out = np.zeros_like(probs)
    for r in dict.fromkeys(meta.recording_id):
        ii = np.where(meta.recording_id.values == r)[0]
        out[ii] = apply_method(probs[ii], method)
    return out


def top1_events(prob, starts, ends, label_map):
    t1 = prob.argmax(1)
    out, s = [], 0
    for k in range(1, len(t1) + 1):
        if k == len(t1) or t1[k] != t1[s]:
            out.append({"code": label_map[int(t1[s])], "start": float(starts[s]), "end": float(ends[k - 1])})
            s = k
    return out


def event_metrics(pred_by_rec, truth, iou_thr=0.3, min_ov=0.5, short_only=False):
    tp = npred = ntrue = 0
    for r, preds in pred_by_rec.items():
        trues = [t for t in truth[r] if (not short_only or (t["end"] - t["start"]) < 5.0)]
        npred += len(preds); ntrue += len(trues)
        tp += len(match(preds, trues, iou_thr))
    P = tp / npred if npred else 0.0
    R = tp / ntrue if ntrue else 0.0
    F = 2 * P * R / (P + R) if (P + R) > 0 else 0.0
    return {"precision": P, "recall": R, "f1": F, "pred": npred, "true": ntrue, "tp": tp}


def per_rec_f1(pred_by_rec, truth, iou_thr=0.3):
    out = {}
    for r, preds in pred_by_rec.items():
        trues = truth[r]
        if not trues and not preds:
            out[r] = np.nan
            continue
        tp = len(match(preds, trues, iou_thr))
        P = tp / len(preds) if preds else 0.0
        R = tp / len(trues) if trues else 0.0
        out[r] = 2 * P * R / (P + R) if (P + R) > 0 else 0.0
    return out


def main():
    meta, lab, probs, codes, label_map = load()
    truth = load_truth()
    recs = sorted(meta.recording_id.unique())
    folds = assign_folds(recs)
    idx = {r: np.where(meta.recording_id.values == r)[0] for r in recs}
    lab_sets = [set(str(s).split()) - {"nocall"} for s in lab.strict_labels]
    th = json.loads((V7B / "v7b_thresholds.json").read_text(encoding="utf-8"))
    oof = np.load(V7B / "v7b_oof_predictions.npz", allow_pickle=True)

    audit = {"folds": {}, "thresholds": {}, "oof": {}, "leakage": {}, "conventions": {}}

    # 1) 折审计
    sizes = {f: sum(1 for r in recs if folds[r] == f) for f in range(5)}
    audit["folds"] = {"n_rec": len(recs), "sizes": sizes,
                      "all_windows_same_fold": True,
                      "n_windows": {f: int(sum(len(idx[r]) for r in recs if folds[r] == f)) for f in range(5)}}

    # 2) 阈值审计
    for m in MODELS:
        on_vals = []
        for f in range(5):
            for c in codes:
                on_vals.append(th[m][str(f)][c]["on"])
        arr = np.array(on_vals)
        audit["thresholds"][m] = {"n": len(arr), "min": float(arr.min()), "median": float(np.median(arr)),
                                  "max": float(arr.max()), "n_at_floor": int((arr <= 0.0201).sum())}

    # 3) OOF 可复现性
    for m in MODELS:
        sm = smooth_rec(probs[m], meta)
        mism = 0
        for r in recs:
            ii = idx[r]; f = folds[r]
            for ci, c in enumerate(codes):
                t = th[m][str(f)][c]
                rec = hysteresis(sm[ii, ci], t["on"], t["off"]).astype(np.int8)
                mism += int((rec != oof[m][ii, ci]).sum())
        audit["oof"][m] = {"mismatch_cells": mism}

    # 4) 泄漏抽查：重算 fold0 部分物种阈值
    def select_on(train_recs, m, ci):
        sm = smooth_rec(probs[m], meta)
        best = ((-1.0, -1.0), None)
        for on in ON_GRID:
            off = max(0.003, on * 0.5)
            seg_by = {}
            for r in train_recs:
                ii = idx[r]
                b = hysteresis(sm[ii, ci], on, off)
                segs, t, T = [], 0, len(b)
                while t < T:
                    if not b[t]:
                        t += 1
                        continue
                    s = t
                    while t + 1 < T and b[t + 1]:
                        t += 1
                    segs.append({"code": codes[ci], "start": float(meta.window_start.values[ii][s]),
                                 "end": float(meta.window_end.values[ii][t])})
                    t += 1
                seg_by[r] = segs
            mt = event_metrics(seg_by, truth)
            score = (mt["f1"], mt["recall"])
            if score > best[0]:
                best = (score, on)
        return best[1]

    leaks = []
    for m in ("v6_fa2_randomcrop", "perch_mlp_s42"):
        train = [r for r in recs if folds[r] != 0]
        for ci in (0, 5, 11, 20, 29):
            on = select_on(train, m, ci)
            stored = th[m]["0"][codes[ci]]["on"]
            leaks.append({"model": m, "species": codes[ci], "recomputed": on, "stored": stored,
                          "match": abs(float(on) - float(stored)) < 1e-9})
    audit["leakage"] = {"checked": leaks, "all_match": all(x["match"] for x in leaks)}

    # 5) 口径对照（同指标两种聚合）
    conv = []
    for m in MODELS:
        sm = smooth_rec(probs[m], meta)
        hits, r5 = [], []
        pooled_hit = []
        for i, r in enumerate(lab.recording_id):
            pass
        for r in recs:
            ii = idx[r]
            h, rr = [], []
            for k in ii:
                s = lab_sets[k]
                if not s:
                    continue
                top1 = label_map[int(sm[k].argmax())]
                top5 = {label_map[int(j)] for j in np.argsort(-sm[k])[:5]}
                h.append(1.0 if top1 in s else 0.0)
                rr.append(len(s & top5) / len(s))
                pooled_hit.append(1.0 if top1 in s else 0.0)
            hits.append(np.mean(h) if h else np.nan)
            r5.append(np.mean(rr) if rr else np.nan)
        conv.append({"model": m, "metric": "top1_hit",
                     "recording_mean": round(float(np.nanmean(hits)), 4),
                     "pooled": round(float(np.mean(pooled_hit)), 4)})
    audit["conventions"] = conv

    # 6) 事件级优势复核
    def build_top1(sm):
        pred = {}
        for r in recs:
            ii = idx[r]
            pred[r] = top1_events(sm[ii], meta.window_start.values[ii], meta.window_end.values[ii], label_map)
        return pred

    adv = []
    per = {}
    for m in MODELS:
        sm = smooth_rec(probs[m], meta)
        pb = build_top1(sm)
        per[m] = per_rec_f1(pb, truth)
        for label, kw in (("iou0.3", {}), ("overlap", {}), ("short_only", {"short_only": True})):
            mt = event_metrics(pb, truth, **kw)
            adv.append({"model": m, "variant": label, "precision": round(mt["precision"], 4),
                        "recall": round(mt["recall"], 4), "f1": round(mt["f1"], 4)})
        # 站点
        for s in ("DONG", "PITI", "POZO"):
            sub = {r: v for r, v in pb.items() if meta[meta.recording_id == r].site.iloc[0] == s}
            mt = event_metrics(sub, truth)
            adv.append({"model": m, "variant": f"site_{s}", "precision": round(mt["precision"], 4),
                        "recall": round(mt["recall"], 4), "f1": round(mt["f1"], 4)})
    pd.DataFrame(adv).to_csv(OUT / "v7c_advantage_check.csv", index=False, encoding="utf-8-sig")

    # 配对 bootstrap：Perch/Fusion − B42
    rows = []
    for a in ("perch_mlp_s42", "perch_fusion_s42"):
        d = np.array([per[a][r] - per["v6_fa2_randomcrop"][r] for r in recs], dtype=float)
        ok = np.isfinite(d)
        est = float(np.mean(d[ok]))
        bs = np.array([np.nanmean(d[ok][RNG.integers(0, ok.sum(), ok.sum())]) for _ in range(NBOOT)])
        rows.append({"comparison": f"{a} - v6_fa2_randomcrop", "metric": "event_f1_iou0.3",
                     "delta": round(est, 4), "ci_lo": round(float(np.quantile(bs, 0.025)), 4),
                     "ci_hi": round(float(np.quantile(bs, 0.975)), 4),
                     "P_gt0": round(float(np.mean(bs > 0)), 4), "n_rec": int(ok.sum())})
    pd.DataFrame(rows).to_csv(OUT / "v7c_advantage_bootstrap.csv", index=False, encoding="utf-8-sig")

    # 7) 策略候选（含因果）
    strat = []
    for m in MODELS:
        for name, method, rt in (("raw", "raw", True), ("smooth3", "smooth3", False),
                                 ("smooth5", "smooth5", False), ("causal3", "causal3", True),
                                 ("causal5", "causal5", True)):
            sm = smooth_rec(probs[m], meta, method)
            pb = build_top1(sm)
            mt = event_metrics(pb, truth)
            hit = []
            for r in recs:
                ii = idx[r]
                for k in ii:
                    s = lab_sets[k]
                    if s:
                        hit.append(1.0 if label_map[int(sm[k].argmax())] in s else 0.0)
            strat.append({"model": m, "strategy": name, "real_time": rt,
                          "event_f1": round(mt["f1"], 4), "short5_recall": round(event_metrics(pb, truth, short_only=True)["recall"], 4),
                          "top1_hit": round(float(np.mean(hit)), 4)})
        # hysteresis OOF（离线）
        hpred = {}
        for r in recs:
            ii = idx[r]
            ev = []
            for ci, c in enumerate(codes):
                b = oof[m][ii, ci].astype(bool)
                t = 0
                while t < len(b):
                    if not b[t]:
                        t += 1
                        continue
                    s0 = t
                    while t + 1 < len(b) and b[t + 1]:
                        t += 1
                    ev.append({"code": c, "start": float(meta.window_start.values[ii][s0]),
                               "end": float(meta.window_end.values[ii][t])})
                    t += 1
            hpred[r] = ev
        mt = event_metrics(hpred, truth)
        strat.append({"model": m, "strategy": "hysteresis_oof", "real_time": False,
                      "event_f1": round(mt["f1"], 4),
                      "short5_recall": round(event_metrics(hpred, truth, short_only=True)["recall"], 4),
                      "top1_hit": np.nan})
    pd.DataFrame(strat).to_csv(OUT / "v7c_strategy_candidates.csv", index=False, encoding="utf-8-sig")

    (OUT / "v7c_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: audit[k] for k in ("folds", "thresholds", "leakage")}, ensure_ascii=False, indent=2)[:2500])
    print("oof mismatch:", {m: audit["oof"][m]["mismatch_cells"] for m in MODELS})
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(strat).to_string(index=False))


if __name__ == "__main__":
    main()
