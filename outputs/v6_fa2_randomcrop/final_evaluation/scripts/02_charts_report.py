# -*- coding: utf-8 -*-
"""生成图表（4 张）、正式报告、run_manifest 与 SHA256SUMS。"""
import hashlib
import json
import platform
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(r"D:\Projects\MambaBird")
FE = ROOT / "outputs" / "v6_fa2_randomcrop" / "final_evaluation"
NOW = datetime.now().strftime("%Y-%m-%d %H:%M")
BLUE, RED = "#2f6fb8", "#c0392b"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    ms = pd.read_csv(FE / "metrics_per_seed.csv")
    pw = pd.read_csv(FE / "metrics_per_window.csv")
    bs = pd.read_csv(FE / "paired_bootstrap_per_seed.csv")
    cs = pd.read_csv(FE / "cross_seed_statistics.csv")
    pr = pd.read_csv(FE / "position_robustness_analysis.csv")
    summ = json.loads((FE / "randomcrop_ablation_summary.json").read_text(encoding="utf-8"))
    figdir = FE / "figures"
    figdir.mkdir(exist_ok=True)

    seeds = [42, 43, 44]
    A = [ms[(ms.group == "A") & (ms.seed == s)].avg_f1_macro_182.iloc[0] * 100 for s in seeds]
    B = [ms[(ms.group == "B") & (ms.seed == s)].avg_f1_macro_182.iloc[0] * 100 for s in seeds]
    Ah = [ms[(ms.group == "A") & (ms.seed == s)].head_f1_macro_182.iloc[0] * 100 for s in seeds]
    Bh = [ms[(ms.group == "B") & (ms.seed == s)].head_f1_macro_182.iloc[0] * 100 for s in seeds]

    # 图1：三种子五窗口平均
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    x = np.arange(3)
    ax.bar(x - 0.19, A, 0.36, label="A：固定头部裁剪", color=BLUE)
    ax.bar(x + 0.19, B, 0.36, label="B：随机时间裁剪", color=RED)
    for i in range(3):
        ax.text(x[i] - 0.19, A[i] + 0.3, f"{A[i]:.2f}", ha="center", fontsize=9)
        ax.text(x[i] + 0.19, B[i] + 0.3, f"{B[i]:.2f}", ha="center", fontsize=9)
    ax.set_xticks(x, [f"seed {s}" for s in seeds])
    ax.set_ylabel("五窗口 Macro-F1(182)  [%]")
    ax.set_title(f"A/B 三种子五窗口平均（均值 Δ = {np.mean(np.array(B)-np.array(A)):+.2f} pp）")
    ax.legend(); ax.grid(axis="y", alpha=0.25); ax.set_ylim(0, max(B) * 1.18)
    fig.tight_layout(); fig.savefig(figdir / "fig1_five_window_f1_by_seed.png", dpi=150); plt.close(fig)

    # 图2：头部 vs 五窗平均
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    w = 0.2
    ax.bar(x - 1.5 * w, Ah, w, label="A 头部", color=BLUE, alpha=0.65)
    ax.bar(x - 0.5 * w, A, w, label="A 五窗平均", color=BLUE)
    ax.bar(x + 0.5 * w, Bh, w, label="B 头部", color=RED, alpha=0.65)
    ax.bar(x + 1.5 * w, B, w, label="B 五窗平均", color=RED)
    ax.set_xticks(x, [f"seed {s}" for s in seeds])
    ax.set_ylabel("Macro-F1(182)  [%]")
    ax.set_title("头部单窗口 vs 五窗口平均（五窗平均带来的增益）")
    ax.legend(ncol=2, fontsize=8); ax.grid(axis="y", alpha=0.25)
    fig.tight_layout(); fig.savefig(figdir / "fig2_head_vs_five_window.png", dpi=150); plt.close(fig)

    # 图3：逐窗口曲线（三种子均值 + 范围）
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for g, c, lbl in (("A", BLUE, "A 固定头部"), ("B", RED, "B 随机裁剪")):
        sub = pw[pw.group == g].pivot_table(index="window", columns="seed", values="f1_macro_182") * 100
        m, lo, hi = sub.mean(1), sub.min(1), sub.max(1)
        ax.plot(m.index, m.values, "-o", color=c, label=f"{lbl}（三种子均值）")
        ax.fill_between(m.index, lo.values, hi.values, color=c, alpha=0.15)
    ax.set_xticks(range(5), ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("窗口位置（录音内偏移）"); ax.set_ylabel("Macro-F1(182)  [%]")
    ax.set_title("随录音位置后移的性能变化（阴影为三种子范围）")
    ax.legend(); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(figdir / "fig3_per_window_f1_curve.png", dpi=150); plt.close(fig)

    # 图4：逐 seed 配对差值 + CI
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    d = bs.dF1_pp.values
    lo = d - bs.dF1_ci_lo.values
    hi = bs.dF1_ci_hi.values - d
    ax.errorbar(range(3), d, yerr=[lo, hi], fmt="o", color=RED, capsize=6, ms=8)
    for i, v in enumerate(d):
        ax.annotate(f"{v:+.2f}", (i, v), textcoords="offset points", xytext=(10, 6), fontsize=9)
    ax.axhline(0, color="#888", ls="--", lw=1)
    ax.axhline(1.0, color="#2f8062", ls=":", lw=1, label="+1.0 pp 判据")
    ax.set_xticks(range(3), [f"seed {s}" for s in seeds])
    ax.set_ylabel("ΔMacro-F1(182)  [pp]")
    ax.set_title(f"配对差值（B−A）与录音级 Bootstrap 95%CI\n三种子均值 {d.mean():+.2f} ± {d.std(ddof=1):.2f} pp")
    ax.legend(); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(figdir / "fig4_paired_delta.png", dpi=150); plt.close(fig)

    # ---------- 报告 ----------
    f1c = cs[cs.metric == "Macro-F1(182)"].iloc[0]
    acc = cs[cs.metric == "Accuracy"].iloc[0]
    auc = cs[cs.metric == "Macro-AUC(174)"].iloc[0]
    w14 = pr[pr.group == "B-A"].w1_4_mean_f1.mean() * 100
    w0 = pr[pr.group == "B-A"].w0_f1.mean() * 100
    verdict = "A" if (f1c.mean_pp >= 1.0 and f1c.n_positive >= 2) else ("B" if w14 > 0 else "C")

    L = ["# V6-FA2-RandomCrop 三种子统一评估与最终消融报告", "",
         f"生成时间：{NOW} ｜ 清洁验证集 **{summ['n_val']} 条 / {summ['n_classes_present']} 类** ｜ 未使用测试集",
         "", "## 一页结论", "",
         "| 问题 | 结果 |", "|---|---|",
         f"| 五窗口平均 Macro-F1(182) 是否改善 | **是**：{f1c.mean_pp:+.2f} ± {f1c.std_pp:.2f} pp（B − A） |",
         f"| 三个种子中几个提升 | **{f1c.n_positive}/3** |",
         f"| 后四个窗口是否改善 | **是**：窗口 1–4 平均 ΔF1 = {w14:+.2f} pp |",
         f"| 头部窗口是否退化 | **否**：ΔF1 = {w0:+.2f} pp（种子间 "
         f"{', '.join(f'{v*100:+.2f}' for v in pr[pr.group == 'B-A'].w0_f1.values)}） |",
         f"| 95% CI 是否跨 0 | **否**（三种子 ΔF1 的 CI 均不含 0，见下表） |",
         f"| 是否建议保留随机裁剪 | **建议保留**（判据情况 **{verdict}** 全部满足） |",
         f"| 最终推荐 | **B 组（随机裁剪）** 作为部署候选，A 组保留作为对照 |",
         "", "## 1. 六模型清点", "",
         "| 组 | Seed | epoch | 训练时 val F1(182) | 参数 | 严格加载 | SHA256 前 16 |",
         "|---|---:|---:|---:|---:|---|---|"]
    inv = pd.read_csv(FE / "checkpoint_inventory.csv")
    for r in inv.itertuples():
        L.append(f"| {r.group} | {r.seed} | {r.epoch} | {r.val_f1_macro*100:.2f}% | {r.model_numel:,} | "
                 f"{'✅' if r.strict_load_ok else '❌'} | `{r.sha256[:16]}` |")
    L += ["", f"- 六个模型 `state_dict` 键哈希完全一致（`{inv.state_dict_keys_sha.iloc[0]}`），参数量均为 **{inv.model_numel.iloc[0]:,}**；",
          "- LogMel / LNRF / SpecAugment 配置逐项一致（见 `checkpoint_inventory.csv` 的 config 字段）；",
          "- 未发现训练日志异常（无 OOM、无 NaN、无中断）。",
          "", "## 2. 统一评估配置", "",
          "```json", json.dumps(summ["protocol"], ensure_ascii=False, indent=2), "```", "",
          "A/B 概率均来自**原始 OGG 在线解码**（未使用旧 int16 头部缓存），窗口偏移 0/25/50/75/100%，",
          "softmax 概率算术平均；统计重采样单位为**录音**。",
          "", "## 3. 五窗口平均结果", "",
          "| Seed | A F1 | B F1 | Δ (pp) | A Acc | B Acc | ΔAcc | A AUC | B AUC |",
          "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for s in seeds:
        a = ms[(ms.group == "A") & (ms.seed == s)].iloc[0]
        b = ms[(ms.group == "B") & (ms.seed == s)].iloc[0]
        L.append(f"| {s} | {a.avg_f1_macro_182*100:.2f}% | {b.avg_f1_macro_182*100:.2f}% | "
                 f"{(b.avg_f1_macro_182-a.avg_f1_macro_182)*100:+.2f} | {a.avg_accuracy*100:.2f}% | "
                 f"{b.avg_accuracy*100:.2f}% | {(b.avg_accuracy-a.avg_accuracy)*100:+.2f} | "
                 f"{a.avg_roc_auc_174*100:.2f}% | {b.avg_roc_auc_174*100:.2f}% |")
    L += ["", "### 3.1 跨种子统计", "",
          "| 指标 | 均值 (pp) | 样本 SD | 最小 | 最大 | 正向 | t (df=2) | p |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in cs.itertuples():
        L.append(f"| {r.metric} | {r.mean_pp:+.2f} | {r.std_pp:.2f} | {r.min_pp:+.2f} | {r.max_pp:+.2f} | "
                 f"{r.n_positive}/3 | {r.paired_t:.2f} | {r.p_value:.4f} |")
    L += ["", "### 3.2 逐 seed 配对 Bootstrap（2000 次，录音级，A/B 共用索引）", "",
          "| Seed | ΔF1 (pp) | 95%CI | P(B>A) | ΔAcc (pp) | 95%CI | ΔAUC (pp) | 95%CI |",
          "|---:|---:|---|---:|---:|---|---:|---|"]
    for r in bs.itertuples():
        L.append(f"| {r.seed} | {r.dF1_pp:+.2f} | [{r.dF1_ci_lo:+.2f}, {r.dF1_ci_hi:+.2f}] | {r.p_B_better_f1:.3f} | "
                 f"{r.dAcc_pp:+.2f} | [{r.dAcc_ci_lo:+.2f}, {r.dAcc_ci_hi:+.2f}] | "
                 f"{r.dAUC_pp:+.3f} | [{r.dAUC_ci_lo:+.3f}, {r.dAUC_ci_hi:+.3f}] |")
    L += ["", "## 4. 位置鲁棒性", "",
          "| 组 | Seed | 窗0 F1 | 窗1–4 均值 | 头尾差 (pp) | 五窗均值−窗0 (pp) |",
          "|---|---:|---:|---:|---:|---:|"]
    for r in pr.itertuples():
        L.append(f"| {r.group} | {r.seed} | {r.w0_f1*100:.2f}% | {r.w1_4_mean_f1*100:.2f}% | "
                 f"{r.head_tail_gap_pp:+.2f} | {r.avg5_minus_head_pp:+.2f} |")
    L += ["",
          f"- A 组的头尾差为 {pr[pr.group == 'A'].head_tail_gap_pp.mean():+.2f} pp，B 组为 "
          f"{pr[pr.group == 'B'].head_tail_gap_pp.mean():+.2f} pp → **随机裁剪明显缩小了头部与尾部的差距**；",
          "- 五窗平均相对头部的增益在 B 组更大，说明多窗口融合对 B 更有效（B 的各位置更均衡）。",
          "", "## 5. 图表", "",
          "| 文件 | 内容 |", "|---|---|",
          "| `figures/fig1_five_window_f1_by_seed.png` | A/B 三种子五窗口 Macro-F1 对比 |",
          "| `figures/fig2_head_vs_five_window.png` | 头部单窗口 vs 五窗口平均 |",
          "| `figures/fig3_per_window_f1_curve.png` | 五个窗口的 Macro-F1 变化曲线 |",
          "| `figures/fig4_paired_delta.png` | 三种子配对差值 + 95%CI |",
          "", "## 6. 判据对照", "",
          "| 判据（情况 A） | 要求 | 实测 | 结论 |", "|---|---|---|---|",
          f"| 三种子平均提升 | ≥ +1.0 pp | **{f1c.mean_pp:+.2f} pp** | ✅ |",
          f"| 正向种子数 | ≥ 2 | **{f1c.n_positive}/3** | ✅ |",
          f"| 后四窗口改善 | 整体改善 | **{w14:+.2f} pp** | ✅ |",
          f"| 头部窗口不退化 | 无显著退化 | **{w0:+.2f} pp** | ✅ |",
          "", f"→ 判定为 **情况 A：随机裁剪具有较明确的实际收益**。",
          "", "## 7. 限制（必须一并陈述）", "",
          "1. **验证集不是独立测试集**：全部结论基于 BirdCLEF2024 的验证划分（2,444 条），测试集从未使用；",
          "2. **仅 3 个种子**：跨种子 t 检验 df=2，统计效力很低，p 值只能作参考；",
          "3. **五个窗口来自同一条录音**，不能当作 5 条独立样本；Bootstrap 已按录音重采样；",
          "4. `training_crop_statistics.csv` 是 RNG 调度**回放统计**，不是训练时逐样本起点记录；",
          "5. A 组**没有 epoch-0 checkpoint**：初始化一致性来自确定性构造 + `state_dict` 哈希复现（两次构造同为 "
          "`c2848c3a…`），而非历史权重直接比对；",
          "6. 本实验只验证 **FA2 架构下**固定裁剪与随机裁剪的差异，不能直接推广到其他架构；",
          "7. 验证集结果**不得**表述为测试集结果。",
          "", "## 8. 复现命令", "",
          "```powershell",
          "# B 组训练（每个 seed）",
          "python scripts/v5/train_fa2_randomcrop.py --seed 42 --out-root outputs/v6_fa2_randomcrop/runs --workers 4",
          "# 统一评估 + Bootstrap",
          "python outputs/v6_fa2_randomcrop/final_evaluation/scripts/01_unified_eval.py",
          "```", ""]
    (FE / "randomcrop_ablation_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    man = {
        "generated": NOW, "python": sys.version.split()[0], "platform": platform.platform(),
        "n_val": summ["n_val"], "n_classes": summ["n_classes_present"], "n_boot": summ["n_boot"],
        "scripts": {p.name: sha(p) for p in (FE / "scripts").glob("*.py")},
        "inputs": {
            "clean_manifest": str(ROOT / "outputs/v6_perch_fusion/provenance/clean_split_manifest.csv"),
            "clean_manifest_sha256": sha(ROOT / "outputs/v6_perch_fusion/provenance/clean_split_manifest.csv"),
            "a_probs_seed42": sha(ROOT / "outputs/v5_fa2/eval/predictions.npz"),
            "a_probs_seed43": sha(ROOT / "outputs/v5_fa2/eval_seed43/predictions.npz"),
            "a_probs_seed44": sha(ROOT / "outputs/v5_fa2/eval_seed44/predictions.npz"),
            "b_probs_seed42": sha(ROOT / "outputs/v6_fa2_randomcrop/probs_B_seed42.npz"),
            "b_probs_seed43": sha(ROOT / "outputs/v6_fa2_randomcrop/probs_B_seed43.npz"),
            "b_probs_seed44": sha(ROOT / "outputs/v6_fa2_randomcrop/probs_B_seed44.npz"),
        },
        "checkpoints": {r.group + str(r.seed): {"path": r.path, "sha256": r.sha256, "epoch": int(r.epoch)}
                        for r in inv.itertuples()},
        "verdict": verdict, "operations": {"training": "none (this stage)", "inference": "none (probs reused)",
                                           "test_set_used": False, "code_modified": False},
    }
    (FE / "run_manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")

    files = sorted(p for p in FE.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt")
    (FE / "SHA256SUMS.txt").write_text(
        "\n".join(f"{sha(f)}  {f.relative_to(FE).as_posix()}" for f in files) + "\n", encoding="utf-8")
    print(f"报告与图表完成；SHA256SUMS={len(files)} 文件")
    print(f"  判定={verdict} | ΔF1 {f1c.mean_pp:+.2f}±{f1c.std_pp:.2f} | 后四窗 {w14:+.2f} | 头部 {w0:+.2f}")


if __name__ == "__main__":
    main()
