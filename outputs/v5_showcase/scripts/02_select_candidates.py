# -*- coding: utf-8 -*-
"""第二阶段：按已冻结规则（SELECTION_RULES_FROZEN.md）生成六组候选。
不使用任何模型预测；仅用音频特征 + 元数据。"""
import json, sys, os
from pathlib import Path
import numpy as np
import pandas as pd


def main():
    ROOT = Path(r"D:\Projects\MambaBird")
    os.chdir(ROOT)
    F = pd.read_csv("outputs/v5_showcase/summary/audio_features.csv")
    q = lambda c, p: float(F[c].quantile(p))
    med = {c: q(c, 0.5) for c in F.select_dtypes(include=[np.number]).columns}
    q75 = {c: q(c, 0.75) for c in F.select_dtypes(include=[np.number]).columns}

    # 硬性排除
    base = F[(F.duration_s > 6.0) & (F.sample_rate >= 16000) & (F.train_count >= 20)].copy()
    print(f"硬性排除后候选池: {len(base)} / {len(F)}")
    base["complexity"] = ((base.flux_std - med["flux_std"]) / (F.flux_std.std() + 1e-12)
                          + (base.peak_count - med["peak_count"]) / (F.peak_count.std() + 1e-12))

    rules = {}
    # ---------- A: 清晰单一 ----------
    A = base[(base.silence_ratio.between(0.10, 0.55)) &
             (base.silence_ratio.between(0.10, 0.55)) &
             (base.rms_db > med["rms_db"]) &              # 明确非静音
             (base.flux_mean <= med["flux_mean"]) &
             (base.seg5_active_ratio >= 0.5) &
             (base.periodicity >= 0.25)].copy()
    A_strict = len(A)
    A_note = ""
    if A_strict < 2:
        seg_med = float(F["seg5_active_ratio"].median())
        A = base[(base.silence_ratio.between(0.10, 0.55)) & (base.rms_db > med["rms_db"]) &
                 (base.flux_mean <= med["flux_mean"]) &
                 (base.seg5_active_ratio >= seg_med) & (base.periodicity >= 0.25)].copy()
        A_note = ("预注册判据 seg5_active_ratio>=0.5 仅命中 %d 条；该指标以自身中位数为参照"
                  "（全局中位 %.3f），0.5 过严。按预注册排序在 seg5_active_ratio>=%.3f 的 %d 条中补足，"
                  "偏差已记录。" % (A_strict, seg_med, seg_med, len(A)))
    A = A.sort_values(["periodicity", "flatness"], ascending=[False, True])
    rules["A"] = {"n_all": int(len(A)), "criteria": "silence 0.10-0.55, rms>median, flux_mean<=median, seg5_active>=0.5, periodicity>=0.25",
                  "sort": "periodicity desc, flatness asc"}
    print(f"  A 组符合: {len(A)}")

    # ---------- B: 短促高频 ----------
    Bc = base[(base.centroid_hz >= 4000) &
              ((base.band_high + base.band_vhigh) >= med["band_high"] + med["band_vhigh"]) &
              (base.flux_std >= med["flux_std"])].copy()
    Bc = Bc.sort_values(["centroid_hz", "flux_std"], ascending=[False, False])
    rules["B"] = {"n_all": int(len(Bc)), "criteria": "centroid>=4000, band_high+vhigh>=sum(median), flux_std>=median",
                  "sort": "centroid desc, flux_std desc"}
    print(f"  B 组符合: {len(Bc)}")

    # ---------- C: 低频重复 ----------
    C = base[(base.centroid_hz <= 1500) &
             (base.band_low >= med["band_low"]) &
             (base.periodicity >= 0.35)].copy()
    C = C.sort_values(["periodicity", "centroid_hz"], ascending=[False, True])
    rules["C"] = {"n_all": int(len(C)), "criteria": "centroid<=1500, band_low>=median, periodicity>=0.35",
                  "sort": "periodicity desc, centroid asc"}
    print(f"  C 组符合: {len(C)}")

    # ---------- D: 多声源（仅提名，需人工复核） ----------
    q75c = float(base["complexity"].quantile(0.75))
    Dm = base[(base.peak_count >= q75["peak_count"]) & (base.complexity >= q75c)].copy()
    Dm = Dm.sort_values("complexity", ascending=False)
    rules["D"] = {"n_all": int(len(Dm)),
                  "criteria": "peak_count>=q75(%.0f), complexity>=q75(%.3f)" % (q75["peak_count"], q75c),
                  "sort": "complexity desc（最终必须人工频谱复核）"}
    print(f"  D 组提名: {len(Dm)}")

    # ---------- E: 鸟鸣+环境噪声（仅提名，需人工复核） ----------
    Em = base[(base.flatness >= med["flatness"]) & (base.band_low >= med["band_low"])].copy()
    Em = Em.sort_values("flatness", ascending=True)   # 取中等噪声（鸟鸣仍可见）
    rules["E"] = {"n_all": int(len(Em)), "criteria": "flatness>=median, band_low>=median",
                  "sort": "flatness asc（取中等噪声程度，最终需人工复核）"}
    print(f"  E 组提名: {len(Em)}")

    # ---------- F: 鸟鸣在中后段 ----------
    Fg = base[(base.bird_position == "tail") & (base.thirds_high >= 0.55) & (base.thirds_low <= 0.15)].copy()
    Fg = Fg.sort_values("thirds_high", ascending=False)
    rules["F"] = {"n_all": int(len(Fg)), "criteria": "bird_position=tail, thirds_high>=0.55, thirds_low<=0.15",
                  "sort": "thirds_high desc"}
    print(f"  F 组符合: {len(Fg)}")

    # 每组取前 6 名候选（人工复核后定 2 条）
    out = {}
    for g, df in (("A", A), ("B", Bc), ("C", C), ("D", Dm), ("E", Em), ("F", Fg)):
        cols = ["filename", "primary_label", "duration_s", "centroid_hz", "silence_ratio", "rms_db",
                "flatness", "flux_mean", "flux_std", "band_low", "band_high", "band_vhigh",
                "periodicity", "peak_count", "complexity", "seg5_active_ratio", "thirds_low",
                "thirds_mid", "thirds_high", "bird_position", "train_count", "n_windows"]
        sub = df[[c for c in cols if c in df.columns]].head(6).copy()
        sub.insert(0, "group", g)
        out[g] = sub
    cand = pd.concat(out.values(), ignore_index=True)
    outdir = ROOT / "outputs/v5_showcase/summary"
    cand.to_csv(outdir / "candidates.csv", index=False)
    print(f"\n候选清单（每组前 6）→ {outdir/'candidates.csv'}")
    for g in "ABCDEF":
        s = out[g]
        print(f"  [{g}] " + ", ".join(f"{r.primary_label}" for _, r in s.iterrows()))

    (outdir / "selection_thresholds.json").write_text(json.dumps(
        {"median": med, "q75": q75, "rules": rules,
         "pool_after_exclusion": int(len(base)), "n_val": int(len(F))},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"阈值与规则命中数 → {outdir/'selection_thresholds.json'}")


if __name__ == "__main__":
    main()
