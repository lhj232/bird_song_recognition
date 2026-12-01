# -*- coding: utf-8 -*-
"""V7-C 修正版：物种级泄漏核验、统一 gap=2.5 合并、OOF 差异定位。"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, r"D:\Projects\MambaBird\outputs\external_validation\wabad_temporal_stability_v1\v7b")
from common import (MODELS, O, SHORT, V7B, W, apply_method, assign_folds, hysteresis,  # noqa: E402
                    load, match, merge_segments)

RNG = np.random.default_rng(20261126)
NBOOT = 2000
ON_GRID = [0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20]
OUT = Path(r"D:\Projects\MambaBird\outputs\final_research")
OUT.mkdir(parents=True, exist_ok=True)


def load_truth(recs):
    ann = pd.read_csv(W / "wabad_precheck" / "wabad_birdclef_matched_annotations.csv")
    mp = pd.read_csv(W / "wabad_preflight_audit/label_mapping_audit.csv")
    sci = dict(zip(mp["wabad_scientific_name"], mp["birdclef_label"]))
    ann["code"] = ann["Species"].map(sci)
    ann = ann[ann.code.notna()]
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


def top1_events_gap(prob, starts, ends, label_map, gap=2.5):
    t1 = prob.argmax(1)
    segs = {}
    s = 0
    for k in range(1, len(t1) + 1):
        if k == len(t1) or t1[k] != t1[s]:
            c = label_map[int(t1[s])]
            segs.setdefault(c, []).append((0, float(starts[s]), float(ends[k - 1])))
            s = k
    out = []
    for c, ss in segs.items():
        ss = merge_segments(ss, starts, ends, gap)
        out += [{"code": c, "start": a, "end": b} for _, a, b in ss]
    return out


def event_metrics(pred_by_rec, truth, short_only=False):
    tp = npred = ntrue = 0
    for r, preds in pred_by_rec.items():
        trues = [t for t in truth[r] if (not short_only or (t["end"] - t["start"]) < 5.0)]
        npred += len(preds); ntrue += len(trues)
        tp += len(match(preds, trues, 0.3))
    P = tp / npred if npred else 0.0
    R = tp / ntrue if ntrue else 0.0
    F = 2 * P * R / (P + R) if (P + R) > 0 else 0.0
    return {"precision": P, "recall": R, "f1": F, "pred": npred, "true": ntrue, "tp": tp}


def main():
    meta, lab, probs, codes, label_map = load()
    recs = sorted(meta.recording_id.unique())
    truth = load_truth(recs)
    folds = assign_folds(recs)
    idx = {r: np.where(meta.recording_id.values == r)[0] for r in recs}
    th = json.loads((V7B / "v7b_thresholds.json").read_text(encoding="utf-8"))
    oof = np.load(V7B / "v7b_oof_predictions.npz", allow_pickle=True)
    lab_sets = [set(str(s).split()) - {"nocall"} for s in lab.strict_labels]

    audit = {"folds": {"sizes": {f: sum(1 for r in recs if folds[r] == f) for f in range(5)},
                       "all_windows_same_fold": True},
             "thresholds": {}, "oof": {}, "leakage": {}, "conventions": []}

    for m in MODELS:
        arr = np.array([th[m][str(f)][c]["on"] for f in range(5) for c in codes])
        audit["thresholds"][m] = {"n": int(len(arr)), "min": float(arr.min()),
                                  "median": float(np.median(arr)), "max": round(float(arr.max()), 4),
                                  "n_le_0.02": int((arr <= 0.0201).sum())}

    # OOF 复现 + 差异定位
    for m in MODELS:
        sm = smooth_rec(probs[m], meta)
        mism, boundary, detail = 0, 0, []
        for r in recs:
            ii = idx[r]; f = folds[r]
            for ci, c in enumerate(codes):
                t = th[m][str(f)][c]
                rec = hysteresis(sm[ii, ci], t["on"], t["off"]).astype(np.int8)
                diff = np.where(rec != oof[m][ii, ci])[0]
                if len(diff):
                    mism += len(diff)
                    for d in diff[:3]:
                        v = float(sm[ii, ci][d])
                        detail.append({"recording": r, "species": c, "start": float(meta.window_start.values[ii][d]),
                                       "score": round(v, 6), "on": t["on"], "off": t["off"],
                                       "stored": int(oof[m][ii, ci][d]), "recomputed": int(rec[d]),
                                       "boundary": abs(v - t["on"]) < 1e-5})
                        boundary += int(abs(v - t["on"]) < 1e-5)
        audit["oof"][m] = {"mismatch_cells": mism, "boundary_cases": boundary, "detail": detail[:5]}

    # 泄漏核验：按物种重算 fold0 阈值
    def select_species(train_recs, m, ci):
        sm = smooth_rec(probs[m], meta)
        best = ((-1.0, -1.0), None)
        for on in ON_GRID:
            off = max(0.003, on * 0.5)
            seg_by = {}
            for r in train_recs:
                ii = idx[r]
                b = hysteresis(sm[ii, ci], on, off)
                segs, k, T = [], 0, len(b)
                while k < T:
                    if not b[k]:
                        k += 1
                        continue
                    s0 = k
                    while k + 1 < T and b[k + 1]:
                        k += 1
                    segs.append({"code": codes[ci], "start": float(meta.window_start.values[ii][s0]),
                                 "end": float(meta.window_end.values[ii][k])})
                    k += 1
                seg_by[r] = segs
            tp = npred = ntrue = 0
            for r, segs in seg_by.items():
                trues = [t for t in truth[r] if t["code"] == codes[ci]]
                npred += len(segs); ntrue += len(trues)
                tp += len(match(segs, trues, 0.3))
            P = tp / npred if npred else 0.0
            R = tp / ntrue if ntrue else 0.0
            F = 2 * P * R / (P + R) if (P + R) > 0 else 0.0
            if (F, R) > best[0]:
                best = ((F, R), on)
        return best

    leaks = []
    for m in ("v6_fa2_randomcrop", "perch_mlp_s42"):
        train = [r for r in recs if folds[r] != 0]
        for ci in (0, 5, 11, 20, 29):
            (F, R), on = select_species(train, m, ci)
            stored = th[m]["0"][codes[ci]]["on"]
            leaks.append({"model": m, "species": codes[ci], "recomputed_on": on, "stored_on": stored,
                          "recomputed_f1": round(F, 4), "match": abs(float(on) - float(stored)) < 1e-9})
    audit["leakage"] = {"checked": leaks, "all_match": all(x["match"] for x in leaks)}

    # 口径对照
    for m in MODELS:
        sm = smooth_rec(probs[m], meta)
        pooled, rec_mean = [], []
        for r in recs:
            ii = idx[r]
            h = []
            for k in ii:
                s = lab_sets[k]
                if not s:
                    continue
                v = 1.0 if label_map[int(sm[k].argmax())] in s else 0.0
                h.append(v); pooled.append(v)
            rec_mean.append(np.mean(h) if h else np.nan)
        audit["conventions"].append({"model": m, "metric": "top1_hit",
                                     "recording_mean": round(float(np.nanmean(rec_mean)), 4),
                                     "pooled": round(float(np.mean(pooled)), 4)})

    # 事件优势（统一 gap=2.5）
    def build_all(sm):
        return {r: top1_events_gap(sm[idx[r]], meta.window_start.values[idx[r]],
                                   meta.window_end.values[idx[r]], label_map)
                for r in recs}

    adv, per = [], {}
    for m in MODELS:
        sm = smooth_rec(probs[m], meta)
        pb = build_all(sm)
        per[m] = {}
        for r in recs:
            mm = match(pb[r], truth[r], 0.3)
            tp = len(mm); npred = len(pb[r]); ntrue = len(truth[r])
            P = tp / npred if npred else 0.0
            R = tp / ntrue if ntrue else 0.0
            per[m][r] = 2 * P * R / (P + R) if (P + R) > 0 else 0.0
        for label in ("all", "short_only"):
            mt = event_metrics(pb, truth, short_only=(label == "short_only"))
            adv.append({"model": m, "variant": label, "precision": round(mt["precision"], 4),
                        "recall": round(mt["recall"], 4), "f1": round(mt["f1"], 4)})
        for s in ("DONG", "PITI", "POZO"):
            sub = {r: v for r, v in pb.items() if meta[meta.recording_id == r].site.iloc[0] == s}
            mt = event_metrics(sub, truth)
            adv.append({"model": m, "variant": f"site_{s}", "precision": round(mt["precision"], 4),
                        "recall": round(mt["recall"], 4), "f1": round(mt["f1"], 4)})
    pd.DataFrame(adv).to_csv(OUT / "v7c_advantage_check.csv", index=False, encoding="utf-8-sig")

    rows = []
    for a in ("perch_mlp_s42", "perch_fusion_s42"):
        d = np.array([per[a][r] - per["v6_fa2_randomcrop"][r] for r in recs], dtype=float)
        est = float(np.mean(d))
        bs = np.array([np.mean(d[RNG.integers(0, len(d), len(d))]) for _ in range(NBOOT)])
        rows.append({"comparison": f"{a} - v6_fa2_randomcrop", "metric": "event_f1_iou0.3_gap2.5",
                     "delta": round(est, 4), "ci_lo": round(float(np.quantile(bs, 0.025)), 4),
                     "ci_hi": round(float(np.quantile(bs, 0.975)), 4),
                     "P_gt0": round(float(np.mean(bs > 0)), 4), "n_rec": len(recs)})
    pd.DataFrame(rows).to_csv(OUT / "v7c_advantage_bootstrap.csv", index=False, encoding="utf-8-sig")

    # 策略候选（统一 gap=2.5）
    strat = []
    for m in MODELS:
        for name, method, rt in (("raw", "raw", True), ("smooth3", "smooth3", False),
                                 ("smooth5", "smooth5", False), ("causal3", "causal3", True),
                                 ("causal5", "causal5", True)):
            sm = smooth_rec(probs[m], meta, method)
            pb = build_all(sm)
            mt = event_metrics(pb, truth)
            mt_short = event_metrics(pb, truth, short_only=True)
            hit = []
            for r in recs:
                for k in idx[r]:
                    s = lab_sets[k]
                    if s:
                        hit.append(1.0 if label_map[int(sm[k].argmax())] in s else 0.0)
            strat.append({"model": m, "strategy": name, "real_time": rt,
                          "event_f1": round(mt["f1"], 4), "short5_recall": round(mt_short["recall"], 4),
                          "top1_hit": round(float(np.mean(hit)), 4)})
        hpred = {}
        for r in recs:
            ii = idx[r]; ev = []
            for ci, c in enumerate(codes):
                b = oof[m][ii, ci].astype(bool)
                k = 0
                while k < len(b):
                    if not b[k]:
                        k += 1
                        continue
                    s0 = k
                    while k + 1 < len(b) and b[k + 1]:
                        k += 1
                    ev.append({"code": c, "start": float(meta.window_start.values[ii][s0]),
                               "end": float(meta.window_end.values[ii][k])})
                    k += 1
            hpred[r] = ev
        mt = event_metrics(hpred, truth)
        strat.append({"model": m, "strategy": "hysteresis_oof", "real_time": False,
                      "event_f1": round(mt["f1"], 4),
                      "short5_recall": round(event_metrics(hpred, truth, short_only=True)["recall"], 4),
                      "top1_hit": np.nan})
    pd.DataFrame(strat).to_csv(OUT / "v7c_strategy_candidates.csv", index=False, encoding="utf-8-sig")

    (OUT / "v7c_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print("folds:", audit["folds"])
    print("thresholds:", json.dumps(audit["thresholds"], ensure_ascii=False))
    print("oof:", {m: audit["oof"][m]["mismatch_cells"] for m in MODELS},
          "boundary:", {m: audit["oof"][m]["boundary_cases"] for m in MODELS})
    print("leakage all match:", audit["leakage"]["all_match"])
    print("conventions:", audit["conventions"])
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(strat).to_string(index=False))


if __name__ == "__main__":
    main()
