# -*- coding: utf-8 -*-
"""从冻结的 v2 审计产物生成前端/API 使用的静态 WABAD 数据（只读，不重算）。"""
import json
from pathlib import Path

import pandas as pd

R = Path(r"D:\Projects\MambaBird")
AUD = R / "outputs/external_validation/wabad_statistical_audit"
V2 = R / "outputs/external_validation/wabad_final_report_v2"
OUT = R / "web_app/backend/data/wabad_v2.json"
OUT.parent.mkdir(parents=True, exist_ok=True)


def main():
    summ = pd.read_csv(AUD / "site_model_summary.csv")
    boot = pd.read_csv(V2 / "bootstrap_percentile_bca.csv")
    sup = pd.read_csv(AUD / "support_and_clusters.csv")
    st = summ[summ.rule == "strict"]

    def pick(model, site, col):
        d = st[(st.model == model) & (st.site == site)]
        return None if d.empty else round(float(d[col].iloc[0]), 4)

    sites = []
    for r in sup.itertuples():
        site = r.site
        models = {}
        for m in ("v6_fa2_randomcrop", "B42", "v5_fa2_lnrf", "A42", "v5_m0_specaug", "M0",
                  "perch_mlp_s42", "perch_fusion_s42"):
            cm, au = pick(m, site, "macro_cmAP"), pick(m, site, "macro_AUROC")
            if cm is not None:
                models[m] = {"cmAP": cm, "AUROC": au}
        sites.append({"site": site, "windows": int(r.windows), "recordings": int(r.recordings),
                      "windows_per_recording": int(r.windows_per_rec_min),
                      "species_valid": int(r.species_valid), "species_ge5_pos": int(r.species_ge5_pos),
                      "models": models})

    pairs = []
    for r in boot.itertuples():
        pairs.append({
            "site": r.site, "comparison": r.comparison.replace(" − ", " - "),
            "delta": None if pd.isna(r.delta_point) else round(float(r.delta_point), 4),
            "ci95_percentile": ([round(float(r.ci95_percentile_lo), 4), round(float(r.ci95_percentile_hi), 4)]
                                if pd.notna(r.ci95_percentile_lo) else None),
            "ci95_bca": ([round(float(r.ci95_bca_lo), 4), round(float(r.ci95_bca_hi), 4)]
                         if pd.notna(r.ci95_bca_lo) else None),
            "p_delta_gt0": None if pd.isna(r.bootstrap_P_gt0) else round(float(r.bootstrap_P_gt0), 4),
            "n_boot": int(r.n_boot),
        })

    payload = {
        "version": "v2",
        "frozen_at": "2026-11-25",
        "dataset": {"name": "WABAD", "zenodo": "15629388", "license": "CC BY 4.0",
                    "sites": ["DONG", "PITI", "POZO"]},
        "protocol": {
            "n_windows": 1548, "n_recordings": 129, "n_species": 30,
            "windows_by_site": {"DONG": 708, "PITI": 360, "POZO": 480},
            "label_rule_main": "strict: overlap_seconds >= 0.5",
            "label_rule_sensitivity": "OR: overlap>=0.5s or overlap_ratio>=0.5",
            "positive_windows": {"strict": 815, "or": 955},
            "multilabel_windows": {"strict": 195, "or": 254},
            "bootstrap": {"unit": "recording", "windows_per_cluster": 12,
                          "n_boot_key": 5000, "n_boot_extra": 1000,
                          "ci_methods": ["percentile", "BCa"]},
            "sampling_rates": {"DONG": 48000, "PITI": 16000, "POZO": 32000},
        },
        "sites": sites,
        "pairs": pairs,
        "caveats": [
            "cmAP/AUROC 是跨域排序指标，不能与 BirdCLEF Macro-F1 直接比较",
            "softmax 仅作 one-vs-rest 排序分数，不是多标签校准概率",
            "annotated_no_target_event 是条件性标注阴性，不等于无鸟声",
            "POZO 仅 1 个物种有 ≥5 正样本，结果为低支持度探索性结论",
            "Perch 与 Xeno-Canto 存在来源重叠风险，未证明无重叠",
            "PITI 为 16 kHz 上采样，不能恢复 8–16 kHz 信息",
        ],
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size} B) sites={len(sites)} pairs={len(pairs)}")


if __name__ == "__main__":
    main()
