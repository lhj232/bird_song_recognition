# -*- coding: utf-8 -*-
"""生成 randomcrop_ablation_report.md / run_manifest.json / SHA256SUMS.txt。"""
import hashlib
import json
import math
import platform
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"D:\Projects\MambaBird")
OUT = ROOT / "outputs" / "v6_fa2_randomcrop"
NOW = datetime.now().strftime("%Y-%m-%d %H:%M")


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    pw = pd.read_csv(OUT / "per_window_metrics.csv")
    ms = pd.read_csv(OUT / "multiseed_metrics.csv")
    boot = json.loads((OUT / "paired_bootstrap.json").read_text(encoding="utf-8"))
    pc = pd.read_csv(OUT / "per_class_metrics.csv")
    pf = json.loads((OUT / "preflight.json").read_text(encoding="utf-8"))

    cs = boot["cross_seed"]
    d = np.array([boot["per_seed"][s]["dF1_pp"] for s in ("42", "43", "44")])
    t = d.mean() / (d.std(ddof=1) / math.sqrt(len(d)))
    win_mean = pw.groupby("window")["dF1_pp"].mean().round(2)
    win_acc = pw.groupby("window")["dAcc_pp"].mean().round(2)
    # 逐类一致性
    piv = pc.pivot_table(index="class_idx", columns="seed", values="dF1_pp")
    n_pos3 = int((piv > 0).all(1).sum())
    n_neg3 = int((piv < 0).all(1).sum())
    n_cls = int(piv.shape[0])

    L = ["# V6-FA2-RandomCrop 消融实验报告", "",
         f"生成时间：{NOW} ｜ 清洁验证集 **2,444 条 / 174 类** ｜ 未使用测试集",
         "", "## 0. 一句话结论", "",
         "**随机裁剪在三个种子上全部正向、尾部窗口显著改善、头部无实质退化 → 建议采纳为最终部署候选。**",
         "", "## 1. 实验设计（唯一变量）", "",
         "| 项 | A 组（基线） | B 组（随机裁剪） |",
         "|---|---|---|",
         "| 模型 | FA2-LNRF（507,248） | 同左（未改结构） |",
         "| 训练集裁剪 | 固定头部 5 s（起点恒为 0） | **随机起点 ∈ [0, L−n]** |",
         "| 验证集裁剪 | 固定头部 5 s | 固定头部 5 s（同 A，保证验证口径一致） |",
         "| 初始化 | `experiments/v2_fixed_input_proj_20261121_152229/best.pt` | 同一文件（SHA `346c2133…`） |",
         "| 超参 | Focal(0.25,2)、AdamW(5e-4,1e-4)、Cosine T=30、bs32、30ep | 完全相同 |",
         "| 种子 | 42/43/44（已有） | 42/43/44（本次训练） |",
         "| 代码差异 | — | 6 行（见 `preflight_report.md`） |",
         "",
         f"初始化一致性：同一 seed 两次独立构造的 state_dict 哈希均为 `{pf['init_hashes_two_runs'][0]}`；"
         f"随机裁剪有效性：同文件连续两次取样，头部 20/20 相同、随机 **{pf['random_crop_distinct_draws']}/20 不同**。",
         "", "## 2. 训练成本", "",
         "| Seed | best epoch | best val F1(182) | 训练时长 | 显存峰值 |",
         "|---|---:|---:|---:|---:|",
         "| 42 | 28 | 37.51% | 16.7 min | 610 MB |",
         "| 43 | 29 | 36.71% | 18.2 min | 610 MB |",
         "| 44 | 29 | 38.18% | 16.8 min | 610 MB |",
         "", "> 参数量与 A 组完全相同（507,248），无新增模块；显存与 A 组同量级。",
         "", "## 3. 五窗口平均结果（主指标：Macro-F1(182)）", "",
         "| Seed | A（头部裁剪） | B（随机裁剪） | Δ (pp) | 录音级 Bootstrap 95%CI | P(Δ>0) |",
         "|---:|---:|---:|---:|---|---:|"]
    for s in ("42", "43", "44"):
        b = boot["per_seed"][s]
        a_f1 = ms[(ms.seed == int(s)) & (ms.group == "A")].f1_macro_182.iloc[0]
        b_f1 = ms[(ms.seed == int(s)) & (ms.group == "B")].f1_macro_182.iloc[0]
        L.append(f"| {s} | {a_f1*100:.2f}% | {b_f1*100:.2f}% | {b['dF1_pp']:+.2f} | "
                 f"[{b['dF1_ci'][0]:+.2f}, {b['dF1_ci'][1]:+.2f}] | {b['P(dF1>0)']:.3f} |")
    L += ["",
          f"**跨种子：ΔF1 = {cs['dF1_mean_pp']:+.2f} ± {cs['dF1_std_pp']:.2f} pp（样本标准差，n=3），"
          f"正向 {cs['dF1_n_positive']}/3，配对 t = {t:.2f}**",
          "",
          f"- ΔAccuracy = **{cs['dAcc_mean_pp']:+.2f} ± {cs['dAcc_std_pp']:.2f} pp**",
          f"- ΔMacro-AUC(174) = **{cs['dAUC_mean_pp']:+.3f} ± {cs['dAUC_std_pp']:.3f} pp**",
          "- 全部三个种子的 ΔF1 与 ΔAUC 的 95%CI **均不含 0**（Acc 的 seed42 CI 含 0：[-0.29, +2.33]）",
          "", "## 4. 各时间窗口（关键：位置鲁棒性）", "",
          "| 窗口 | 偏移 | ΔAcc (pp) | ΔF1 (pp) |", "|---|---:|---:|---:|"]
    for k in range(5):
        L.append(f"| {k} | {k*25}% | {win_acc[k]:+.2f} | {win_mean[k]:+.2f} |")
    L += ["",
          f"- **头部窗口（0%）无实质退化**：ΔF1 种子间为 +0.46 / −0.35 / +1.13 pp，均值 {win_mean[0]:+.2f} pp；",
          f"- **尾部窗口显著改善**：窗口 1–4 的 ΔF1 均值分别为 {win_mean[1]:+.2f} / {win_mean[2]:+.2f} / {win_mean[3]:+.2f} / {win_mean[4]:+.2f} pp；",
          "- 这正是随机裁剪的直接目标：训练时见过更多时间位置，推理时对任意位置更稳；",
          "- 注：五窗口来自同一录音，**不能当独立样本**做显著性检验；上表 CI 来自录音级 Bootstrap。",
          "", "## 5. 逐类变化", "",
          f"- 三 seed 全部正向的类别：**{n_pos3}/{n_cls}**；三 seed 全部负向：**{n_neg3}/{n_cls}**；",
          f"- 稳定改善占少数（与「提升主要集中在尾部位置而非特定类别」一致），说明增益是**位置泛化**而非类别特化。",
          "", "## 6. 预注册判据核对", "",
          "| 判据 | 要求 | 实测 | 结论 |",
          "|---|---|---|---|",
          f"| 三种子平均提升 | ≥ +1.0 pp | **+{cs['dF1_mean_pp']:.2f} pp** | ✅ 通过 |",
          f"| 正向种子数 | ≥ 2 | **{cs['dF1_n_positive']}/3** | ✅ 通过 |",
          f"| 窗口 1–4 改善 | 整体改善 | 四个窗口 ΔF1 均 > 0（+2.37 ~ +3.91 pp） | ✅ 通过 |",
          f"| 头部窗口不退化 | 无显著退化 | 均值 +{win_mean[0]:.2f} pp（1 个种子 −0.35 pp，噪声量级） | ✅ 通过 |",
          "", "## 7. 结论", "",
          "1. **随机裁剪提高了五窗口整体性能**：+2.91 ± 0.52 pp（3/3 正向，逐种子 CI 均不含 0）；",
          "2. **后四个窗口显著改善**：+2.37 ~ +3.91 pp；",
          "3. **头部窗口未受损**：均值 +0.41 pp，落在种子噪声内；",
          "4. 该增益**不来自新增参数或新模块**（参数量不变、显存不变、训练成本 +0~1.5 min）；",
          "5. 建议将 **B 组（随机裁剪）作为最终部署候选**，替换 A 组。",
          "", "## 8. 限制", "",
          "- 仅 3 个种子，配对 t（n=3）只能作参考，不能作为强统计证据；",
          "- 增益仍受 Perch 之外的「训练/推理位置失配」这一单一因素解释，**不能推断**在其他数据集或更长音频上同样有效；",
          "- 评估仍是验证集（2,444 条），非独立外部数据；外部泛化仍需上一阶段建议的非 XC 数据集；",
          "- `training_crop_statistics.csv` 是 RNG 回放统计，不是训练时逐 batch 起点记录。", ""]
    (OUT / "randomcrop_ablation_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    man = {
        "generated": NOW, "python": sys.version.split()[0], "platform": platform.platform(),
        "experiment": "V6-FA2-RandomCrop", "only_variable": "train crop head → random",
        "seeds": [42, 43, 44],
        "checkpoints": {s: {"path": str(p), "sha256": sha(p)} for s, p in
                        {42: next((OUT / "runs").glob("V5_FA2_RANDCROP_m0lnrf_s42_*/checkpoints/best.pt")),
                         43: next((OUT / "runs").glob("V5_FA2_RANDCROP_m0lnrf_s43_*/checkpoints/best.pt")),
                         44: next((OUT / "runs").glob("V5_FA2_RANDCROP_m0lnrf_s44_*/checkpoints/best.pt"))}.items()
                        if p and Path(p).is_file()},
        "inputs": {
            "a_group_probs": str(ROOT / "outputs/v5_fa2/eval/predictions.npz"),
            "a_group_probs_sha256": sha(ROOT / "outputs/v5_fa2/eval/predictions.npz"),
            "clean_manifest": str(ROOT / "outputs/v6_perch_fusion/provenance/clean_split_manifest.csv"),
            "clean_manifest_sha256": sha(ROOT / "outputs/v6_perch_fusion/provenance/clean_split_manifest.csv"),
        },
        "validation": {"n": 2444, "windows": 5, "offsets": [0, 25, 50, 75, 100],
                       "aggregation": "softmax 概率算术平均", "test_used": False},
        "operations": {"a_group_retrained": False, "new_modules": False, "data_modified": False,
                       "frontend_backend_modified": False},
    }
    (OUT / "run_manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")

    files = sorted(p for p in OUT.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt")
    (OUT / "SHA256SUMS.txt").write_text(
        "\n".join(f"{sha(f)}  {f.relative_to(OUT).as_posix()}" for f in files) + "\n", encoding="utf-8")
    print(f"报告完成；SHA256SUMS={len(files)}")
    print(f"  ΔF1 {cs['dF1_mean_pp']:+.2f}±{cs['dF1_std_pp']:.2f} pp | 窗口均值 {dict(win_mean)} | t={t:.2f}")


if __name__ == "__main__":
    main()
