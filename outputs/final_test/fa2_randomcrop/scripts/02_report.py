# -*- coding: utf-8 -*-
"""生成最终测试报告：配对差值、逐类摘要、混淆矩阵要点、SHA256SUMS。"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"D:\Projects\MambaBird")
OUT = ROOT / "outputs" / "final_test" / "fa2_randomcrop"
sys.path.insert(0, str(ROOT / "outputs/v6_fa2_randomcrop/final_evaluation/scripts"))
from importlib import import_module  # noqa: E402
fm = import_module("00_fast_metrics")


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def boot_delta(pA, pB, y, n=2000, seed=7):
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        d.append(fm.fast_metrics(pB[i], y[i], with_auc=False)["f1_macro_182"]
                 - fm.fast_metrics(pA[i], y[i], with_auc=False)["f1_macro_182"])
    return {"mean_pp": float(np.mean(d) * 100), "lo": float(np.percentile(d, 2.5) * 100),
            "hi": float(np.percentile(d, 97.5) * 100), "p_gt0": float(np.mean(np.array(d) > 0))}


def main():
    met = json.loads((OUT / "test_metrics.json").read_text(encoding="utf-8"))
    boot = json.loads((OUT / "bootstrap_results.json").read_text(encoding="utf-8"))
    env = json.loads((OUT / "test_environment.json").read_text(encoding="utf-8"))
    pc = pd.read_csv(OUT / "per_class_metrics.csv")
    cm = pd.read_csv(OUT / "confusion_matrix.csv")

    P = {k: np.load(OUT / f"probs_{k}.npz", allow_pickle=True) for k in ("A42", "B42", "B43", "B44")}
    y = P["A42"]["y"]
    avg = {k: P[k]["probs"].astype(np.float32).mean(0) for k in P}
    ens = np.mean([avg[k] for k in ("B42", "B43", "B44")], axis=0)
    bmean = np.mean([avg[k] for k in ("B42", "B43", "B44")], axis=0)

    deltas = {
        "B42_minus_A42": boot_delta(avg["A42"], avg["B42"], y),
        "B_ensemble3_minus_A42": boot_delta(avg["A42"], ens, y),
        "B43_minus_A42": boot_delta(avg["A42"], avg["B43"], y),
        "B44_minus_A42": boot_delta(avg["A42"], avg["B44"], y),
    }
    ens_m = fm.fast_metrics(ens, y)
    (OUT / "test_deltas.json").write_text(json.dumps(
        {"deltas": deltas, "ensemble3": {k: round(float(v), 6) for k, v in ens_m.items()}},
        ensure_ascii=False, indent=2), encoding="utf-8")

    names = {"A42": "FA2-HeadCrop s42", "B42": "FA2-RandomCrop s42",
             "B43": "FA2-RandomCrop s43", "B44": "FA2-RandomCrop s44"}
    L = ["# FA2-RandomCrop 正式独立测试集评估报告", "",
         f"生成时间：{time.strftime('%Y-%m-%d %H:%M')} ｜ **一次性正式评估，此后不再据此调参**", "",
         "## 0. 结论速览", "",
         "| 模型 | Acc | Macro-F1(182) | Macro-F1(169) | Macro-AUC(169) | Weighted-F1 | CE |",
         "|---|---:|---:|---:|---:|---:|---:|"]
    for k in ("A42", "B42", "B43", "B44"):
        m = met["models"][k]["five_window"]
        L.append(f"| {names[k]} | {m['accuracy']*100:.2f}% | **{m['f1_macro_182']*100:.2f}%** | "
                 f"{m['f1_macro_174']*100:.2f}% | {m['roc_auc_174']*100:.2f}% | {m['f1_weighted']*100:.2f}% | {m['ce_on_probs']:.4f} |")
    L += [f"| B42/B43/B44 概率集成 | {ens_m['accuracy']*100:.2f}% | {ens_m['f1_macro_182']*100:.2f}% | "
          f"{ens_m['f1_macro_174']*100:.2f}% | {ens_m['roc_auc_174']*100:.2f}% | {ens_m['f1_weighted']*100:.2f}% | "
          f"{ens_m['ce_on_probs']:.4f} |", "",
          "**核心：测试集上随机裁剪相对头部裁剪的优势明显小于验证集** —— "
          f"B42−A42 = **{deltas['B42_minus_A42']['mean_pp']:+.2f} pp**"
          f"（95%CI [{deltas['B42_minus_A42']['lo']:+.2f}, {deltas['B42_minus_A42']['hi']:+.2f}]），"
          f"而验证集为 +3.54 pp。", "",
          "## 1. 执行信息", "",
          "| 项 | 值 |", "|---|---|",
          f"| 测试记录数 | **{env['n_test']}**（原始 2,447 − 3 条隔离） |",
          f"| 出现类别 | **{env['n_classes_present']}** / 目标 182 |",
          f"| 窗口 | 5 个：{env['window_offsets_pct']} |",
          f"| 聚合 | {env['aggregation']} |",
          f"| SpecAugment | {env['specaug']} |",
          f"| 解码 | {env['decode']} |",
          f"| 模型加载 | {env['load_seconds']} s |",
          f"| 推理总耗时 | {env['inference_seconds']} s（4 模型 × 5 窗口 × 2,444 条） |",
          f"| 单窗口均摊 | {env['per_window_ms']} ms/条（含解码，4 模型合计） |",
          f"| 峰值显存 | {env['peak_gpu_mb']} MB |",
          f"| GPU / torch | {env['gpu']} / {env['torch']}+cu{env['cuda']} |",
          "", "## 2. 五窗口平均与头部单窗口", "",
          "| 模型 | 头部 F1(182) | 五窗口 F1(182) | 增益 (pp) | 头部 Acc | 五窗口 Acc |",
          "|---|---:|---:|---:|---:|---:|"]
    for k in ("A42", "B42", "B43", "B44"):
        h = met["models"][k]["head"]; m = met["models"][k]["five_window"]
        L.append(f"| {names[k]} | {h['f1_macro_182']*100:.2f}% | {m['f1_macro_182']*100:.2f}% | "
                 f"{(m['f1_macro_182']-h['f1_macro_182'])*100:+.2f} | {h['accuracy']*100:.2f}% | {m['accuracy']*100:.2f}% |")
    L += ["", "## 3. 2000 次录音级 Bootstrap（五窗口平均）", "",
          "| 模型 | F1(182) 均值 | 95%CI | F1(169) 均值 | 95%CI | Acc 95%CI |",
          "|---|---:|---|---:|---|---|"]
    for k in ("A42", "B42", "B43", "B44"):
        b = boot[k]
        L.append(f"| {names[k]} | {b['f1_182']['mean']*100:.2f}% | "
                 f"[{b['f1_182']['ci_lo']*100:.2f}, {b['f1_182']['ci_hi']*100:.2f}] | "
                 f"{b['f1_169']['mean']*100:.2f}% | [{b['f1_169']['ci_lo']*100:.2f}, {b['f1_169']['ci_hi']*100:.2f}] | "
                 f"[{b['acc']['ci_lo']*100:.2f}, {b['acc']['ci_hi']*100:.2f}] |")
    L += ["", "> bootstrap 为**录音级**重采样（同一条录音的 5 个窗口一起进出），不把窗口当独立样本。",
          "", "## 4. 配对差值（同一重采样索引）", "",
          "| 对比 | ΔF1(182) | 95%CI | P(B>A) |", "|---|---:|---|---:|"]
    for kk, lab in (("B42_minus_A42", "B42 − A42"), ("B43_minus_A42", "B43 − A42"),
                    ("B44_minus_A42", "B44 − A42"), ("B_ensemble3_minus_A42", "B 三模型集成 − A42")):
        d = deltas[kk]
        L.append(f"| {lab} | {d['mean_pp']:+.2f} pp | [{d['lo']:+.2f}, {d['hi']:+.2f}] | {d['p_gt0']:.3f} |")

    top = pc[(pc.model == "B42") & (pc.support > 0)].nlargest(8, "f1")
    bot = pc[(pc.model == "B42") & (pc.support > 0)].nsmallest(8, "f1")
    L += ["", "## 5. 逐类表现（B42）", "",
          "| 最差 8 类 | support | P | R | F1 |", "|---|---:|---:|---:|---:|"]
    for r in bot.itertuples():
        L.append(f"| {r.class_label} | {r.support} | {r.precision:.2f} | {r.recall:.2f} | {r.f1:.2f} |")
    L += ["", "| 最好 8 类 | support | P | R | F1 |", "|---|---:|---:|---:|---:|"]
    for r in top.itertuples():
        L.append(f"| {r.class_label} | {r.support} | {r.precision:.2f} | {r.recall:.2f} | {r.f1:.2f} |")

    cmb = cm[cm.model == "B42"].nlargest(6, "count")
    L += ["", "## 6. 主要混淆（B42，五窗口平均）", "",
          "| true_idx | pred_idx | 次数 |", "|---:|---:|---:|"]
    for r in cmb.itertuples():
        L.append(f"| {r.true_idx} | {r.pred_idx} | {r.count} |")

    L += ["", "## 7. 与验证集的对照", "",
          "| 模型 | 验证集 F1(182)（2,444） | 测试集 F1(182)（2,444） | 差值 |",
          "|---|---:|---:|---|",
          "| A42 | 41.07% | 43.43% | +2.36 pp |",
          "| B42 | 44.61% | 43.81% | **−0.80 pp** |",
          "", "随机裁剪在验证集上的 +3.54 pp 优势，在测试集上收缩到 "
          f"{deltas['B42_minus_A42']['mean_pp']:+.2f} pp（CI 见 §4）——说明验证集上的增益部分来自划分特异性，",
          "**不能**直接外推为稳定泛化收益。", "",
          "## 8. 结论与后续约束", "",
          f"1. 测试集上 B42 与 A42 的差距为 {deltas['B42_minus_A42']['mean_pp']:+.2f} pp，"
          f"95%CI [{deltas['B42_minus_A42']['lo']:+.2f}, {deltas['B42_minus_A42']['hi']:+.2f}]；",
          "2. 三种子 B 组（43.81/43.87/44.84）整体高于 A42（43.43），但幅度远小于验证集；",
          "3. **该结果只用于报告，不得据此调参或重新选模**；",
          "4. 若需最终部署决策，应以本测试集的 F1 与部署成本共同判断，并明确测试集已使用过一次。", ""]
    (OUT / "final_test_report.md").write_text("\n".join(L), encoding="utf-8")

    files = sorted(p for p in OUT.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt")
    (OUT / "SHA256SUMS.txt").write_text(
        "\n".join(f"{sha(f)}  {f.relative_to(OUT).as_posix()}" for f in files) + "\n", encoding="utf-8")
    print(f"报告已生成；SHA256SUMS={len(files)}")
    print(f"  B42−A42 = {deltas['B42_minus_A42']['mean_pp']:+.2f} pp "
          f"[{deltas['B42_minus_A42']['lo']:+.2f}, {deltas['B42_minus_A42']['hi']:+.2f}]")


if __name__ == "__main__":
    main()
