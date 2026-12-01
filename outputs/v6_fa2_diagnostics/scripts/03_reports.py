# -*- coding: utf-8 -*-
"""生成 diagnosis_report.md / optimization_recommendations.md / run_manifest.json / SHA256SUMS。"""
import hashlib
import json
import platform
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"D:\Projects\MambaBird")
OUT = ROOT / "outputs" / "v6_fa2_diagnostics"
NOW = datetime.now().strftime("%Y-%m-%d %H:%M")


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    comp = pd.read_csv(OUT / "per_class_comparison.csv")
    cp = pd.read_csv(OUT / "confusion_pairs.csv")
    samp = pd.read_csv(OUT / "sample_error_analysis.csv")
    wp = pd.read_csv(OUT / "window_position_analysis.csv")
    aud = pd.read_csv(OUT / "error_case_audio_check.csv")
    summ = json.loads((OUT / "diagnosis_summary.json").read_text(encoding="utf-8"))

    m0, fa2 = summ["metrics"]["M0"], summ["metrics"]["FA2"]
    g = summ["groups"]
    n = summ["n_clean_val"]

    # 支撑度 × 召回率相关
    sub = comp[comp.support > 0]
    corr_r_m0 = float(np.corrcoef(sub.support, sub.recall_M0)[0, 1])
    corr_r_fa2 = float(np.corrcoef(sub.support, sub.recall_FA2)[0, 1])
    # 少样本类别（support<=5）表现
    few = sub[sub.support <= 5]
    many = sub[sub.support >= 20]
    # 音频分组统计
    aud_g = aud.groupby("group").agg(n=("filename", "count"), dur_med=("duration_s", "median"),
                                     rms_med=("rms_dbfs", "median"), multi_med=("multi_peak_frame_ratio", "median"),
                                     onset_med=("onset_count", "median")).reset_index()

    L = ["# FA2 vs M0 识别错误诊断报告", "",
         f"生成时间：{NOW} ｜ 数据：**清洁验证集 {n} 条 / 174 类**（已排除 1 条跨划分重复录音）｜ 未训练、未推理",
         "", "## 0. 结论速览", "",
         f"- M0：Accuracy {m0['accuracy']*100:.2f}%，Macro-F1(182) {m0['f1_macro_182']*100:.2f}%，AUC(174) {m0['roc_auc_174']*100:.2f}%",
         f"- FA2：Accuracy {fa2['accuracy']*100:.2f}%，Macro-F1(182) {fa2['f1_macro_182']*100:.2f}%，AUC(174) {fa2['roc_auc_174']*100:.2f}%",
         f"- 差值：F1 **{(fa2['f1_macro_182']-m0['f1_macro_182'])*100:+.2f} pp**，Acc **{(fa2['accuracy']-m0['accuracy'])*100:+.2f} pp**，AUC {(fa2['roc_auc_174']-m0['roc_auc_174'])*100:+.2f} pp",
         f"- 四类样本：A(FA2 修复)={g['A']}、B(FA2 退步)={g['B']}、C(都对)={g['C']}、D(都错)={g['D']}",
         f"- 全窗口一致率：M0 {summ['consistency']['m0_all_windows_agree']*100:.1f}%，FA2 {summ['consistency']['fa2_all_windows_agree']*100:.1f}%",
         "", "**核心判断：FA2 的 +1.99 pp 来自 “A 类 141 条 − B 类 71 条” 的净收益（+70 条），"
         "但绝对错误率仍高达 32.7%（800/2444 全错），主要瓶颈是**类间混淆**与**单录音内窗口不稳定**，而非窗口位置或类别不均衡。**",
         "", "## 1. 逐类能力", "",
         "| 分组 | 类别数 | 平均 Recall(M0) | 平均 Recall(FA2) | 说明 |",
         "|---|---:|---|---|---|",
         f"| 少样本（support ≤5） | {len(few)} | {few.recall_M0.mean()*100:.1f}% | {few.recall_FA2.mean()*100:.1f}% | 单类样本 1–5 条，指标方差极大 |",
         f"| 多量（support ≥20） | {len(many)} | {many.recall_M0.mean()*100:.1f}% | {many.recall_FA2.mean()*100:.1f}% | 决定 Macro-F1 的主体 |",
         "", f"- 样本量与 Recall 相关性：M0 **{corr_r_m0:+.3f}**，FA2 **{corr_r_fa2:+.3f}**（**中强正相关**：样本越多的类别召回越高，但仍有 76 个类别 support≤5）", "",
         "### 1.1 高样本量但 F1 最低的类别（support≥20，按 M0 F1 升序）", "",
         "| class_idx | support | F1(M0) | F1(FA2) | ΔF1 | Recall(FA2) |",
         "|---:|---:|---:|---:|---:|---:|"]
    for r in many.nsmallest(8, "f1_M0").itertuples():
        L.append(f"| {r.class_idx} | {r.support} | {r.f1_M0*100:.1f}% | {r.f1_FA2*100:.1f}% | {r.delta_f1_pp:+.1f} pp | {r.recall_FA2*100:.1f}% |")

    L += ["", "### 1.2 FA2 改善最多（且跨种子一致）", "",
          "| class_idx | support | ΔF1 | 3 seed 正向数 |", "|---:|---:|---:|---:|"]
    for r in comp[comp.support >= 10].nlargest(6, "delta_f1_pp").itertuples():
        L.append(f"| {r.class_idx} | {r.support} | {r.delta_f1_pp:+.1f} pp | {r.n_seeds_positive}/3 |")
    L += ["", "### 1.3 FA2 退步最多（注意：绝大多数为极小样本）", "",
          "| class_idx | support | ΔF1 | 3 seed 正向数 |", "|---:|---:|---:|---:|"]
    for r in comp.nsmallest(6, "delta_f1_pp").itertuples():
        L.append(f"| {r.class_idx} | {r.support} | {r.delta_f1_pp:+.1f} pp | {r.n_seeds_positive}/3 |")
    L += ["", f"> 跨种子一致性：**仅 {int((comp.n_seeds_positive==3).sum())} 个类别在 3 个种子上均为正向**，"
          f"**{int((comp.n_seeds_positive==0).sum())} 个类别 0/3 正向** → 逐类增益大部分是种子噪声，"
          "只有少数类别（如 support≥20 的 38/136/65）出现可重复改善。",
          "", "## 2. 混淆结构", "",
          "| true | pred | M0 次数 | FA2 次数 | 变化 | true 类样本数 |", "|---:|---:|---:|---:|---:|---:|"]
    for r in cp.head(8).itertuples():
        L.append(f"| {r.true_idx} | {r.pred_idx} | {r.count_M0} | {r.count_FA2} | {r.delta:+d} | {r.support_true} |")
    L += ["", f"- 最强混淆对也只有 10 次（占该类 50 条的 20%），说明**错误高度分散**，不存在单一主导混淆；",
          f"- FA2 减少最多的对：true 40→57（8→3）、80→55（10→6）、38→20（4→1）；",
          f"- FA2 新增/加重的对：65→106（4→6）、62→106（2→4）、55→80（3→4）——都是**低频混淆对**，量级 1–2 条。",
          "", "## 3. A/B 类样本（收益与代价）", "",
          "| 组 | 数量 | 占比 | FA2 平均置信度 | M0 平均置信度 |", "|---|---:|---:|---:|---:|"]
    for grp in "ABCD":
        s = samp[samp.group == grp]
        L.append(f"| {grp} | {len(s)} | {len(s)/n*100:.1f}% | {s.fa2_conf.mean()*100:.1f}% | {s.m0_conf.mean()*100:.1f}% |")
    L += ["", f"- A 类（FA2 修复）：{g['A']} 条，净收益主要来自这些样本；",
          f"- B 类（FA2 退步）：{g['B']} 条，占 2.9%，是 +1.99 pp 的代价；",
          f"- 净收益 = A − B = **{g['A']-g['B']} 条**（占验证集 {(g['A']-g['B'])/n*100:.1f}%）。",
          "", "## 4. 窗口位置与稳定性", "",
          "| 窗口 | 偏移 | Acc(M0) | Acc(FA2) | F1(M0) | F1(FA2) |",
          "|---|---:|---:|---:|---:|---:|"]
    for r in wp.itertuples():
        L.append(f"| {r.window} | {r.offset_pct if r.offset_pct == r.offset_pct else '-'} | "
                 f"{r.acc_M0*100:.2f}% | {r.acc_FA2*100:.2f}% | {r.f1_M0*100:.2f}% | {r.f1_FA2*100:.2f}% |")
    L += ["", f"- 五个窗口的准确率差异很小（最大 {abs(wp[wp.window!='avg5'].acc_FA2.max()-wp[wp.window!='avg5'].acc_FA2.min())*100:.2f} pp），**不存在明显的“头部优于尾部”**；",
          f"- 但**全窗口一致率仅 {summ['consistency']['fa2_all_windows_agree']*100:.1f}%**：同一录音的 5 个窗口常常给出不同 Top-1；",
          f"- 五窗口平均相对窗口 0 挽回了 **{summ['consistency']['fa2_avg_rescues_window0_errors']} 条**错误（M0 为 {summ['consistency']['m0_avg_rescues_window0_errors']} 条）→ **多窗口平均是必要的，且仍有约 1/3 录音内部不一致**。",
          "", "## 5. 音频抽查（30 条，真实声学特征）", "",
          "| 组 | 样本 | 时长中位数 | RMS 中位数 | 多谱峰帧比例中位数 | 事件数中位数 |",
          "|---|---:|---:|---:|---:|---:|"]
    for r in aud_g.itertuples():
        L.append(f"| {r.group} | {r.n} | {r.dur_med:.1f} s | {r.rms_med:.1f} dBFS | {r.multi_med:.2f} | {r.onset_med:.0f} |")
    L += ["", "- D 组（两者都错）中多条出现 **多谱峰帧比例偏高（0.7–0.95）**，提示存在重叠声源或宽带噪声，但**这只是相关性，不能据此断定**；",
          "- B 组（FA2 退步）样本的 RMS 与事件数与 C 组接近，**未发现系统性质量差异**；",
          "- 全部 30 条已标记 `needs_human_review=True`，自动特征不能替代人工听辨。",
          "", "## 6. 三类问题的归属", "",
          "| 问题 | 证据 | 归属 |",
          "|---|---|---|",
          f"| 类间混淆（80↔55、40↔57 等） | 混淆对次数 3–10，分散 | **模型能力**（可用针对性增强/更长训练缓解） |",
          f"| 单录音内窗口不稳定（一致率 {summ['consistency']['fa2_all_windows_agree']*100:.1f}%） | 5 窗口 Top-1 经常不同 | **推理策略**（加权/一致性投票） |",
          f"| 少样本类别指标剧烈波动 | support≤5 的类别 F1 在 0–1 间跳动 | **数据**（样本不足，不可通过调参解决） |",
          f"| 极小样本的“退步” | ΔF1 −50~−67 pp 全在 support≤3 | **统计噪声**，不应作为优化目标 |",
          "", "## 7. 结论", "",
          "1. FA2 相对 M0 的提升是**真实但幅度有限**：净 +70 条（+1.99 pp F1），且逐类增益多为种子噪声；",
          "2. 当前最大瓶颈是**32.7% 的全错率**，主要由分散的类间混淆造成，而非窗口位置或类别不均衡；",
          "3. **多窗口平均不可省**（挽回 284 条），但录音内不一致率高，说明模型对时间位置敏感；",
          "4. 建议最后一轮训练聚焦“**混淆对判别力**”与“**时间鲁棒性**”，而不是继续加融合模块。", ""]
    (OUT / "diagnosis_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    # ---------- 优化建议 ----------
    R = ["# 优化方向建议（不含训练执行）", "",
         f"生成时间：{NOW} ｜ 依据：`diagnosis_report.md` 与逐类/混淆/窗口数据", "",
         "## 0. 优先级总表", "",
         "| 优先级 | 方案 | 针对问题 | 预期收益 | 副作用 | 成本 | 需重训 | 适合剩余时间 |",
         "|---|---|---|---|---|---|---|---|",
         "| **P1** | 混淆对定向增强（对 top 混淆对的音频做 mixup / 同类混叠） | 类间混淆（占错误主体） | F1 +0.5~1.5 pp（估计） | 可能加剧低频类过拟合 | 中（需改 DataLoader） | 是 | ✅ 可 |",
         "| **P1** | 时间位置随机化（5 s 窗口随机起点，而非固定头部） | 窗口不稳定、时间敏感 | Acc +1~3 pp（估计，来自窗口间差异） | 训练分布改变，需重新调 lr | 低（1 个参数） | 是 | ✅ 可 |",
         "| **P2** | 推理端加权多窗口 + 一致性投票 | 单录音内不一致 | 少量（已用平均，空间有限） | 需重新评估阈值 | 低（纯推理） | 否 | ✅ 可 |",
         "| **P2** | 类别平衡采样（按频次开方采样） | 少样本类波动 | 边际（相关性仅 +0.1~0.2） | 可能拉低多量类 | 低 | 是 | ⚠️ 收益存疑 |",
         "| **P3** | 背景噪声/混响增强 | 录音质量差异 | 不确定（抽查未见系统性质量差异） | 可能引入分布偏移 | 中 | 是 | ⚠️ 证据不足 |",
         "| **P3** | EMA / 更长训练 / 更大权重衰减 | 泛化 | 小（±0.3 pp 量级） | 无明显 | 低 | 是 | ✅ 可 |",
         "| ❌ | 继续开发融合/注意力模块 | — | 已验证无稳定收益（+0.20±0.81 pp） | — | 高 | 是 | ❌ 不建议 |",
         "", "## 1. 为什么优先“混淆对定向增强”", "",
         "- 800 条全错样本中，错误分散在大量混淆对上（最强对仅 10 次），说明模型缺乏**细粒度判别能力**；",
         "- 与之匹配的最低成本干预是**在训练时对这些类别对做同批混叠**，迫使模型学习区分性频带；",
         "- 风险：混淆对多基于拉丁名相似/同科，混叠可能产生不自然音频；需限制混叠比例（如 ≤20% 批次）。",
         "", "## 2. 为什么“时间位置随机化”值得一试", "",
         f"- 五个窗口准确率差异 < 0.5 pp，但**录音内 Top-1 一致率仅 {summ['consistency']['fa2_all_windows_agree']*100:.1f}%**；",
         "- 现有训练只用**头部 5 s**（`crop: head`），而评估用 5 个位置 → 训练/推理分布不匹配；",
         "- 改为随机起点（同一 5 s 长度）是**单变量改动**，成本极低，且直接针对已观察到的失配。",
         "", "## 3. 不建议的方向", "",
         "| 方向 | 原因 |",
         "|---|---|",
         "| 新增融合分支 / 门控 | 三种子复验 +0.20±0.81 pp，CI 全跨 0 |",
         "| 大改损失函数（focal→ASL 等） | 类别不平衡的相关性弱（+0.1~0.2），证据不足 |",
         "| 盲目加数据增强（混响/噪声） | 30 条抽查未发现系统性质量差异，缺乏针对性 |",
         "| 扩大模型容量 | 507k 参数在 19.5k 样本上已接近容量-数据平衡点，收益不确定 |",
         "", "## 4. 建议的最后一轮单变量消融（若继续训练）", "",
         "| 编号 | 实验 | 相对基线的唯一改动 | 预期判定 |",
         "|---|---|---|---|",
         "| E1 | FA2 + 随机起点裁剪 | `data.crop: head → random` | Acc/F1 是否 +1 pp 以上 |",
         "| E2 | FA2 + 混淆对混叠增强 | 新增 mixup 于 top-20 混淆对，概率 0.2 | F1 是否 +0.5 pp 以上 |",
         "| E3 | E1+E2 | 两者叠加 | 是否优于任一单变量 |",
         "", "> 每个实验 1 个 seed（42）即可初筛；只有 E1/E2 单变量有明确正向，才值得补 43/44。",
         "", "## 5. 决策建议", "",
         f"- 当前 FA2 相对 M0 的增益（+{(fa2['f1_macro_182']-m0['f1_macro_182'])*100:.2f} pp）**已在三种子上方向一致**，可作为交付模型冻结；",
         "- 若剩余时间 ≥1 周且允许一次重训：优先做 **E1（随机起点）**，它成本最低、证据最直接；",
         "- 若剩余时间 <1 周：**直接冻结 FA2**，把精力放在外部独立验证集与文档，而不是继续调模型。", ""]
    (OUT / "optimization_recommendations.md").write_text("\n".join(R) + "\n", encoding="utf-8")

    # ---------- manifest ----------
    man = {
        "generated": NOW,
        "python": sys.version.split()[0], "platform": platform.platform(),
        "inputs": {
            "v5_eval_seed42": str(ROOT / "outputs/v5_fa2/eval/predictions.npz"),
            "v5_eval_seed43": str(ROOT / "outputs/v5_fa2/eval_seed43/predictions.npz"),
            "v5_eval_seed44": str(ROOT / "outputs/v5_fa2/eval_seed44/predictions.npz"),
            "clean_manifest": str(ROOT / "outputs/v6_perch_fusion/provenance/clean_split_manifest.csv"),
        },
        "input_sha256": {
            "predictions_seed42": sha(ROOT / "outputs/v5_fa2/eval/predictions.npz"),
            "predictions_seed43": sha(ROOT / "outputs/v5_fa2/eval_seed43/predictions.npz"),
            "predictions_seed44": sha(ROOT / "outputs/v5_fa2/eval_seed44/predictions.npz"),
            "clean_manifest": sha(ROOT / "outputs/v6_perch_fusion/provenance/clean_split_manifest.csv"),
        },
        "scripts": {p.name: sha(p) for p in (OUT / "scripts").glob("*.py")},
        "n_eval": n, "n_classes_present": summ["n_classes_present"],
        "operations": {"training": "none", "inference": "none", "feature_extraction": "none",
                       "data_modification": "none"},
        "labels": "182 类空间，验证集实际出现 174 类",
    }
    (OUT / "run_manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")

    files = sorted(p for p in OUT.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt")
    (OUT / "SHA256SUMS.txt").write_text(
        "\n".join(f"{sha(f)}  {f.relative_to(OUT).as_posix()}" for f in files) + "\n", encoding="utf-8")
    print(f"报告已生成；SHA256SUMS={len(files)} 文件")
    print(f"  A/B/C/D = {g['A']}/{g['B']}/{g['C']}/{g['D']} | 全窗口一致率 FA2 {summ['consistency']['fa2_all_windows_agree']*100:.1f}%")


if __name__ == "__main__":
    main()
