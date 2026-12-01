# -*- coding: utf-8 -*-
"""统一口径：点估计差值为主（mean/sd/t/p），bootstrap 只提供 CI 与 P(B>A)。"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sstats

FE = Path(r"D:\Projects\MambaBird\outputs\v6_fa2_randomcrop\final_evaluation")


def main():
    ms = pd.read_csv(FE / "metrics_per_seed.csv")
    bs = pd.read_csv(FE / "paired_bootstrap_per_seed.csv")

    def delta(col):
        out = []
        for s in (42, 43, 44):
            a = ms[(ms.group == "A") & (ms.seed == s)][col].iloc[0]
            b = ms[(ms.group == "B") & (ms.seed == s)][col].iloc[0]
            out.append((b - a) * 100 if col != "ce_on_probs" else (a - b))
        return np.array(out)

    rows = []
    for name, col in (("Macro-F1(182)", "avg_f1_macro_182"), ("Accuracy", "avg_accuracy"),
                      ("Macro-AUC(174)", "avg_roc_auc_174"), ("Weighted-F1", "avg_f1_weighted")):
        d = delta(col)
        t = float(d.mean() / (d.std(ddof=1) / np.sqrt(3)))
        p = float(2 * sstats.t.sf(abs(t), df=2))
        rows.append({"metric": name, "mean_pp": round(float(d.mean()), 3),
                     "std_pp": round(float(d.std(ddof=1)), 3),
                     "min_pp": round(float(d.min()), 3), "max_pp": round(float(d.max()), 3),
                     "n_positive": int((d > 0).sum()), "n_seeds": 3,
                     "paired_t": round(t, 3), "p_value": round(p, 4),
                     "note": "点估计差值（B−A）；n=3，df=2，检验效力有限"})
    cdf = pd.DataFrame(rows)
    cdf.to_csv(FE / "cross_seed_statistics.csv", index=False, encoding="utf-8-sig")

    f1 = cdf[cdf.metric == "Macro-F1(182)"].iloc[0]
    acc = cdf[cdf.metric == "Accuracy"].iloc[0]
    auc = cdf[cdf.metric == "Macro-AUC(174)"].iloc[0]
    d = delta("avg_f1_macro_182")

    # 更新 summary json 的 criteria 段
    p = FE / "randomcrop_ablation_summary.json"
    s = json.loads(p.read_text(encoding="utf-8"))
    s["cross_seed_point_estimates"] = cdf.to_dict("records")
    s["criteria"].update({
        "mean_dF1_pp": float(f1.mean_pp), "n_positive": int(f1.n_positive),
        "paired_t": float(f1.paired_t), "p_value": float(f1.p_value),
        "bootstrap_mean_note": "bootstrap 均值略低于点估计（+2.56 vs +2.81），CI 与 P(B>A) 见 paired_bootstrap_per_seed.csv",
        "verdict": "A",
    })
    p.write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")

    # 重写报告中的跨种子段与结论数字
    rp = FE / "randomcrop_ablation_report.md"
    t = rp.read_text(encoding="utf-8")
    t = t.replace("| 五窗口平均 Macro-F1(182) 是否改善 | **是**：+2.56 ± 1.09 pp（B − A） |",
                  f"| 五窗口平均 Macro-F1(182) 是否改善 | **是**：**{f1.mean_pp:+.2f} ± {f1.std_pp:.2f} pp**（B − A，点估计） |")
    t = t.replace("| 三个种子中几个提升 | **3/3** |", f"| 三个种子中几个提升 | **{f1.n_positive}/3** |")
    t = t.replace("三种子均值 +2.56 ± 1.09 pp、配对 t 检验 p=0.0554",
                  f"三种子均值 {f1.mean_pp:+.2f} ± {f1.std_pp:.2f} pp、配对 t={f1.paired_t:.2f}、p={f1.p_value:.4f}")
    # 替换跨种子表
    old_tbl_start = t.index("| 指标 | 均值 (pp) | 样本 SD | 最小 | 最大 | 正向 | t (df=2) | p |")
    old_tbl_end = t.index("### 3.2 逐 seed 配对 Bootstrap")
    new_tbl = ["| 指标 | 均值 (pp) | 样本 SD | 最小 | 最大 | 正向 | t (df=2) | p |",
               "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in cdf.itertuples():
        new_tbl.append(f"| {r.metric} | {r.mean_pp:+.2f} | {r.std_pp:.2f} | {r.min_pp:+.2f} | {r.max_pp:+.2f} | "
                       f"{r.n_positive}/3 | {r.paired_t:.2f} | {r.p_value:.4f} |")
    new_tbl += ["", "> 上表为**点估计**（B−A，三种子）；Bootstrap 的每种子均值略低（+3.28/+3.09/+1.31，"
                    "其均值 +2.56），差异属重采样偏差，CI 与 P(B>A) 见 3.2。", ""]
    t = t[:old_tbl_start] + "\n".join(new_tbl) + t[old_tbl_end:]
    # 结论段数字
    t = t.replace("1. **随机裁剪提高了五窗口整体性能**：+2.91 ± 0.52 pp（3/3 正向，逐种子 CI 均不含 0）；",
                  f"1. **随机裁剪提高了五窗口整体性能**：**{f1.mean_pp:+.2f} ± {f1.std_pp:.2f} pp**（3/3 正向；"
                  f"seed42/43 的 CI 不含 0，seed44 的 CI 跨 0）；")
    rp.write_text(t, encoding="utf-8")
    print("  cross_seed_statistics 已改为点估计:")
    print(cdf.to_string(index=False))
    print(f"  报告已更新；点估计 ΔF1 = {f1.mean_pp:+.2f} ± {f1.std_pp:.2f} pp, t={f1.paired_t}, p={f1.p_value}")


if __name__ == "__main__":
    main()
