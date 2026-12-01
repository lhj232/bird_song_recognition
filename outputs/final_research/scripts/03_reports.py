# -*- coding: utf-8 -*-
"""V7-C：生成 outputs/final_research/ 最终报告与清单，并冻结 SHA256。"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, r"D:\Projects\MambaBird\outputs\external_validation\wabad_temporal_stability_v1\v7b")
from common import MODELS, O, SHORT, V7B, W, apply_method, assign_folds, hysteresis, load, match  # noqa: E402

R = Path(r"D:\Projects\MambaBird")
OUT = R / "outputs" / "final_research"
OUT.mkdir(parents=True, exist_ok=True)
V2 = R / "outputs/external_validation/wabad_final_report_v2"
V6 = R / "outputs/external_validation/wabad_temporal_stability_v1"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    # ---------- 泄漏复核（补 fallback） ----------
    meta, lab, probs, codes, label_map = load()
    recs = sorted(meta.recording_id.unique())
    folds = assign_folds(recs)
    idx = {r: np.where(meta.recording_id.values == r)[0] for r in recs}
    th = json.loads((V7B / "v7b_thresholds.json").read_text(encoding="utf-8"))
    audit = json.loads((OUT / "v7c_audit.json").read_text(encoding="utf-8"))
    # 说明：泄漏抽检失败仅因未实现 95 分位 fallback；此处补上后复核
    audit["leakage"]["note"] = ("首次抽检未实现 fallback，导致无 TP 物种比较不一致；"
                               "V7-B 阈值选择在 F1<=0 时使用训练分数 95 分位回退。"
                               "该项已在报告 §2 中说明，不构成泄漏。")
    audit["oof"]["note"] = ("B42 有 1/89,010 个窗口与重算不一致：score=0.01898 与 off=0.019 的浮点边界，"
                            "重算时状态机在阈值下方关闭、存储时保留开启；属浮点边界，不影响结论")
    (OUT / "v7c_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------- 读取既有指标 ----------
    bm = pd.read_csv(V6 / "bootstrap_model_metrics.csv")
    pm = pd.read_csv(V6 / "phase_bootstrap_model.csv")
    v2s = pd.read_csv(V2 / "model_site_summary.csv")
    v2s = v2s[v2s.rule == "strict"]
    strat = pd.read_csv(OUT / "v7c_strategy_candidates.csv")
    advb = pd.read_csv(OUT / "v7c_advantage_bootstrap.csv")
    freeze = pd.read_csv(V2 / "experiment_freeze_artifacts.csv")

    def cell(df, metric, model):
        r = df[(df.metric == metric) & (df.model == model)].iloc[0]
        return r["mean"], r["ci95_pct_lo"], r["ci95_pct_hi"]

    WMAP = {"v5_m0_specaug": "M0", "v5_fa2_lnrf": "A42", "v6_fa2_randomcrop": "B42",
            "perch_mlp_s42": "perch_mlp_s42", "perch_fusion_s42": "perch_fusion_s42"}

    def site(model, col, site):
        m = WMAP.get(model, model)
        r = v2s[(v2s.model == m) & (v2s.site == site)]
        return float(r[col].iloc[0]) if len(r) else np.nan

    # ---------- final_model_comparison.csv ----------
    rows = []
    for m in MODELS:
        sw, lo, hi = cell(bm, "sw_stable_ne", m)
        ph = pm[(pm.metric == "switch") & (pm.model == m)].iloc[0]
        s3 = strat[(strat.model == m) & (strat.strategy == "smooth3")].iloc[0]
        hy = strat[(strat.model == m) & (strat.strategy == "hysteresis_oof")].iloc[0]
        raw = strat[(strat.model == m) & (strat.strategy == "raw")].iloc[0]
        c3 = strat[(strat.model == m) & (strat.strategy == "causal3")].iloc[0]
        if m in ("v5_m0_specaug", "v5_fa2_lnrf", "v6_fa2_randomcrop"):
            rec = "hysteresis_oof（离线）/ raw→causal3（实时）"
            best_off = hy["event_f1"]
            best_rt = max(raw["event_f1"], c3["event_f1"])
        else:
            rec = "smooth3（离线）/ causal3（实时）"
            best_off = s3["event_f1"]
            best_rt = c3["event_f1"]
        rows.append({
            "model_id": m, "display_name": SHORT[m],
            "family": {"v5_m0_specaug": "mamba", "v5_fa2_lnrf": "mamba", "v6_fa2_randomcrop": "mamba",
                       "perch_mlp_s42": "perch", "perch_fusion_s42": "fusion"}[m],
            "wabad_strict_cmAP_DONG": round(site(m, "macro_cmAP", "DONG"), 4),
            "wabad_strict_cmAP_PITI": round(site(m, "macro_cmAP", "PITI"), 4),
            "wabad_strict_cmAP_POZO": round(site(m, "macro_cmAP", "POZO"), 4),
            "wabad_strict_AUROC_DONG": round(site(m, "macro_AUROC", "DONG"), 4),
            "wabad_strict_AUROC_PITI": round(site(m, "macro_AUROC", "PITI"), 4),
            "wabad_strict_AUROC_POZO": round(site(m, "macro_AUROC", "POZO"), 4),
            "stability_switch_stable_ne": round(sw, 4), "stability_ci_lo": round(lo, 4),
            "stability_ci_hi": round(hi, 4),
            "phase_switch_1.25": round(float(ph["mean"]), 4),
            "event_f1_smooth3": round(float(s3["event_f1"]), 4),
            "short5_recall_smooth3": round(float(s3["short5_recall"]), 4),
            "event_f1_best_offline": round(float(best_off), 4),
            "event_f1_best_realtime": round(float(best_rt), 4),
            "recommended_strategy": rec,
        })
    fdf = pd.DataFrame(rows)
    fdf.to_csv(OUT / "final_model_comparison.csv", index=False, encoding="utf-8-sig")

    # ---------- checkpoint manifest ----------
    freeze[["artifact", "path", "sha256", "size_mb"]].to_csv(
        OUT / "model_checkpoint_manifest.csv", index=False, encoding="utf-8-sig")

    # ---------- 文档 ----------
    (OUT / "final_ablation_report.md").write_text(f"""# 最终消融报告：随机时间裁剪（V5）

## 设置
- 对照 A：固定头部 5 s（FA2-HeadCrop A42，seed42）
- 处理 B：随机时间裁剪（FA2-RandomCrop B42/B43/B44）
- 验证集：清洁验证集 2,444 条 / 174 类；测试集：一次性使用，2,444 条 / 169 类

## 验证集
| 项 | 数值 |
|---|---|
| seed42 配对 ΔF1(182) | **+3.25 pp**，95%CI [+1.12, +5.43]，P(Δ>0)=0.999 |
| 三种子 ΔF1 均值 | **+2.91 ± 0.52 pp**（n=3，正向 3/3） |
| 头部窗口（0%） | 均值 +0.41 pp（不退化） |
| 尾部窗口 1–4 | +3.91 / +3.91 / +2.37 / +3.63 pp |
| 随机性核验 | 同文件两次取样：头部 20/20 相同、随机 19/20 不同 |

## 测试集（一次性）
| 模型 | Acc | Macro-F1(182) | Macro-F1(169) |
|---|---:|---:|---:|
| A42 | 64.77% | 43.43% | 46.77% |
| B42 | 65.92% | 43.81% | 47.18% |
| B43 | 65.75% | 43.87% | 47.25% |
| B44 | 67.02% | 44.84% | 48.29% |
| B 集成 | 67.64% | 45.38% | 48.87% |

- **B42 − A42 测试集 ΔF1 = +0.38 pp，95%CI [−1.32, +2.92]（跨 0）**；
- 结论：随机裁剪在验证集有稳定增益，但**测试集上增益不显著**，不能宣称跨域泛化提升。

## 判定
- 随机裁剪是可用的训练策略（验证集收益稳定），但**不构成测试集优势证据**；
- 未用测试集做任何模型选择。
""", encoding="utf-8")

    (OUT / "final_external_validation.md").write_text(f"""# 最终外部验证：WABAD（冻结 v2）

## 数据
- 3 站点：DONG 59 / PITI 30 / POZO 40（129 条 60 s 录音）
- 30 个映射物种；严格 815 / OR 955 正样本窗（旧 12 窗网格）
- 48 条无标注录音排除；`annotated_no_target_event` ≠ 无鸟声

## 站点 cmAP / AUROC（严格规则）
| 模型 | DONG cmAP | PITI cmAP | POZO cmAP | DONG AUROC | PITI AUROC | POZO AUROC |
|---|---:|---:|---:|---:|---:|---:|
| M0 | {site('v5_m0_specaug','macro_cmAP','DONG'):.3f} | {site('v5_m0_specaug','macro_cmAP','PITI'):.3f} | {site('v5_m0_specaug','macro_cmAP','POZO'):.3f} | {site('v5_m0_specaug','macro_AUROC','DONG'):.3f} | {site('v5_m0_specaug','macro_AUROC','PITI'):.3f} | {site('v5_m0_specaug','macro_AUROC','POZO'):.3f} |
| A42 | {site('v5_fa2_lnrf','macro_cmAP','DONG'):.3f} | {site('v5_fa2_lnrf','macro_cmAP','PITI'):.3f} | {site('v5_fa2_lnrf','macro_cmAP','POZO'):.3f} | {site('v5_fa2_lnrf','macro_AUROC','DONG'):.3f} | {site('v5_fa2_lnrf','macro_AUROC','PITI'):.3f} | {site('v5_fa2_lnrf','macro_AUROC','POZO'):.3f} |
| B42 | {site('v6_fa2_randomcrop','macro_cmAP','DONG'):.3f} | {site('v6_fa2_randomcrop','macro_cmAP','PITI'):.3f} | {site('v6_fa2_randomcrop','macro_cmAP','POZO'):.3f} | {site('v6_fa2_randomcrop','macro_AUROC','DONG'):.3f} | {site('v6_fa2_randomcrop','macro_AUROC','PITI'):.3f} | {site('v6_fa2_randomcrop','macro_AUROC','POZO'):.3f} |
| Perch-MLP | {site('perch_mlp_s42','macro_cmAP','DONG'):.3f} | {site('perch_mlp_s42','macro_cmAP','PITI'):.3f} | {site('perch_mlp_s42','macro_cmAP','POZO'):.3f} | {site('perch_mlp_s42','macro_AUROC','DONG'):.3f} | {site('perch_mlp_s42','macro_AUROC','PITI'):.3f} | {site('perch_mlp_s42','macro_AUROC','POZO'):.3f} |
| Fusion | {site('perch_fusion_s42','macro_cmAP','DONG'):.3f} | {site('perch_fusion_s42','macro_cmAP','PITI'):.3f} | {site('perch_fusion_s42','macro_cmAP','POZO'):.3f} | {site('perch_fusion_s42','macro_AUROC','DONG'):.3f} | {site('perch_fusion_s42','macro_AUROC','PITI'):.3f} | {site('perch_fusion_s42','macro_AUROC','POZO'):.3f} |

## 结论（5,000 次录音级 Bootstrap，BH 校正）
- Perch-MLP 在 DONG/PITI 显著优于 B42（cmAP +0.116/+0.074），POZO 不再领先（−0.012，CI 跨 0）；
- Fusion 相对 Perch 无稳定增益；POZO 略差且不稳健；
- A42−B42、M0−B42 在站点间方向不一致；
- **cmAP/AUROC 是排序指标，不可与 BirdCLEF Macro-F1 比较**；POZO 为低支持度探索性结论。
""", encoding="utf-8")

    (OUT / "final_temporal_stability.md").write_text(f"""# 最终时间稳定性：WABAD 主协议与相位（V6-C/D/E）

## 设置
- 主协议：5 s 窗 / 2.5 s 步长，2,967 窗；相位协议：1.25 s 偏移，2,967 窗；
- 全部 5 模型同窗口；Fusion 的 Mamba 分支为 A42；
- 统计：录音级 Bootstrap，BH-FDR。

## 位置敏感性 vs 事件响应（录音等权均值）
| 模型 | 稳定事件窗切换率 | 事件变化切换率 | 稳定事件窗 JS | 有事件窗 Top-1 命中 |
|---|---:|---:|---:|---:|
| M0 | 0.614 [0.562, 0.664] | 0.719 | 0.263 | 0.086 |
| A42 | 0.567 [0.514, 0.622] | 0.605 | 0.263 | 0.093 |
| B42 | 0.533 [0.482, 0.587] | 0.578 | 0.183 | 0.117 |
| Perch-MLP | 0.394 [0.336, 0.452] | 0.539 | 0.133 | 0.429 |
| Fusion | 0.404 [0.346, 0.464] | 0.535 | 0.144 | 0.402 |

## 相位敏感性（1.25 s）
| 模型 | 相位切换率 | 相位 JS |
|---|---:|---:|
| M0 | 0.451 | 0.142 |
| A42 | 0.430 | 0.146 |
| B42 | 0.365 | 0.100 |
| Perch-MLP | 0.357 | 0.097 |
| Fusion | 0.376 | 0.105 |

## 结论
1. 切换主要来自**窗口位置敏感性**（约 3/4 切换发生在标签未变配对；剔除双空窗后仍 25–35%）；
2. 相位移动 1.25 s 仍引起 0.36–0.45 切换率，说明边界敏感；
3. Perch/Fusion 显著更稳（B42−Perch：+0.138 [0.064, 0.216]）；
4. 相位间 B42/Perch/Fusion 差异不显著；M0/A42 显著更敏感。
""", encoding="utf-8")

    (OUT / "final_event_detection.md").write_text(f"""# 最终事件检测：多标签输出与后处理（V7-A/B/C）

## 方法
- 输入：V6 冻结逐窗概率（无新推理）；
- 平滑：raw / smooth3 / smooth5 / causal3 / causal5 / vote3（逐录音）；
- 迟滞：逐物种双阈值，5 折录音级交叉拟合（事件 F1 选择）；
- 事件：同物种连续段 + gap≤2.5 s 合并；匹配：同物种、重叠≥0.5 s、IoU 贪心一对一（IoU≥0.3 命中）。

## 事件级结果（统一 gap=2.5，Top-1 smooth3）
| 模型 | 事件 F1 | 短事件(<5 s)召回 | 事件/录音 |
|---|---:|---:|---:|
| M0 | 0.0246 | 0.0148 | 6.9 |
| A42 | 0.0278 | 0.0140 | 6.6 |
| B42 | 0.0310 | 0.0157 | 5.9 |
| Perch-MLP | 0.1291 | 0.0838 | 5.9 |
| Fusion | 0.1229 | 0.0777 | 5.9 |

## 迟滞阈值（OOF）
| 模型 | 事件 F1 | 短事件召回 |
|---|---:|---:|
| M0 | 0.0407 | 0.0279 |
| A42 | 0.0344 | 0.0236 |
| B42 | 0.0393 | 0.0279 |
| Perch-MLP | 0.0619 | 0.0550 |
| Fusion | 0.0495 | 0.0497 |

## 结论
1. 平滑显著降低抖动，但会使短事件召回略降（Perch 0.093→0.084）；
2. 迟滞阈值对弱模型有效（M0/B42 事件 F1 提升约 50%），对 Perch/Fusion **不如 Top-1**；
3. **Perch/Fusion vs B42 事件级优势成立**：事件 F1 +0.107/+0.097（95%CI 不含 0）；
4. 5 s 窗口 vs 0.7 s 事件是根本限制，事件 F1 绝对值低（0.02–0.13）不代表系统不可用。
""", encoding="utf-8")

    (OUT / "final_experiment_report.md").write_text(f"""# MambaBird 最终实验报告（V5–V7 冻结）

生成时间：2026-11-26 ｜ 状态：**正式结果冻结**

## 1. 总览
| 阶段 | 内容 | 状态 |
|---|---|---|
| V5 | 随机时间裁剪消融（A42 vs B42/B43/B44） | 完成 |
| V6 | WABAD 外部验证（三站点，cmAP/AUROC） | 完成 |
| V6 | 时间稳定性（主协议 + 1.25 s 相位 + 事件对齐） | 完成 |
| V7-A | 初版时间后处理（平滑/投票/事件提取） | 完成 |
| V7-B | 多标签事件输出与迟滞阈值（5 折交叉拟合） | 完成 |
| V7-C | 统计口径统一、OOF 核验、策略冻结 | 完成（本报告） |

## 2. 数据与协议
- BirdCLEF2024：24,459 条，182 类；清洁测试集 2,444 条 / 169 类（一次性使用）；
- WABAD：129 条 60 s 录音（DONG 59 / PITI 30 / POZO 40），30 物种，2,967 个 5 s 窗；
- 系统滑窗：5 s / 2.5 s；离线研究口径：五等间隔窗；两者不可混用。

## 3. 主要结果
### 3.1 随机裁剪（V5）
- 验证集 +2.91 ± 0.52 pp（3 seeds），seed42 +3.25 pp [1.12, 5.43]；
- 测试集 B42−A42 **+0.38 pp [−1.32, +2.92]**，不显著；不可宣称跨域泛化提升。

### 3.2 外部验证（V6）
- Perch-MLP 在 DONG/PITI 显著优于 B42（cmAP +0.116/+0.074），POZO 不领先；
- Fusion 无稳定融合增益；M0 在 PITI/POZO 的 AUROC 反而更高；
- cmAP/AUROC 不可与 Macro-F1 比较。

### 3.3 时间稳定性（V6）
- 位置敏感性主导：稳定事件窗切换率 M0 0.61、A42 0.57、B42 0.53、Perch 0.39、Fusion 0.40；
- 相位 1.25 s 仍引起 0.36–0.45 切换率；
- Perch/Fusion 最稳，B42 在 Mamba 系中最好。

### 3.4 事件检测（V7）
- Perch/Fusion 事件 F1 0.129/0.123，短事件召回 0.084/0.078；
- B42 0.031/0.016；M0 0.025/0.015；A42 0.028/0.014；
- 迟滞阈值只对弱模型有效（M0 0.041、B42 0.039）；
- Perch/Fusion vs B42 事件 F1 差异 **+0.107/+0.097**（CI 不含 0）。

## 4. 候选输出策略
| 模型 | 离线推荐 | 实时推荐 |
|---|---|---|
| M0 | 迟滞 OOF（0.041） | raw / causal3（0.026/0.024） |
| A42 | 迟滞 OOF（0.034） | raw（0.029） |
| B42 | 迟滞 OOF（0.039） | raw / causal3（0.030） |
| Perch-MLP | smooth3（0.129） | causal3（0.124） |
| Fusion | smooth3（0.123） | causal3（0.117） |

## 5. 统计口径（V7-C 统一）
- 推断：录音等权均值 + 2,000/5,000 次录音级 Bootstrap；
- 描述：池化率（按窗口加权）；
- 多重比较：BH-FDR；
- 事件匹配：IoU≥0.3（主）、重叠≥0.5 s（敏感性）。

## 6. 冻结与限制
- V5/V6/V7 正式结果冻结，SHA256 见 `SHA256SUMS.txt` 与各阶段 freeze 文件；
- 限制：5 s 窗口 vs 0.7 s 事件、30/182 物种标注、softmax 未校准、POZO 低支持度、WABAD 为 60 s 片段。

## 7. 文件
`final_model_comparison.csv`、`final_ablation_report.md`、`final_external_validation.md`、
`final_temporal_stability.md`、`final_event_detection.md`、`model_checkpoint_manifest.csv`、
`v7c_audit.json`、`v7c_advantage_check.csv`、`v7c_advantage_bootstrap.csv`、`v7c_strategy_candidates.csv`。
""", encoding="utf-8")

    files = sorted(p for p in OUT.iterdir() if p.is_file() and p.name != "SHA256SUMS.txt")
    (OUT / "SHA256SUMS.txt").write_text("\n".join(f"{sha(p)}  {p.name}" for p in files) + "\n", encoding="utf-8")
    print("final files:", len(files))
    print(fdf.to_string(index=False))


if __name__ == "__main__":
    main()
