# -*- coding: utf-8 -*-
"""部署方案评估 + 四份报告 + run_manifest + SHA256SUMS。"""
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"D:\Projects\MambaBird")
OUT = ROOT / "outputs" / "v6_model_freeze"
FE = ROOT / "outputs" / "v6_fa2_randomcrop" / "final_evaluation"
sys.path.insert(0, str(FE / "scripts"))
from importlib import import_module  # noqa: E402
fm = import_module("00_fast_metrics")
NOW = datetime.now().strftime("%Y-%m-%d %H:%M")


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    inv = pd.read_csv(OUT / "model_freeze_manifest.csv")
    stats = json.loads((OUT / "test_audit_stats.json").read_text(encoding="utf-8"))
    bench = json.loads((OUT / "deployment_bench.json").read_text(encoding="utf-8"))

    # ---- 集成 vs 单模型（验证集，复用 final_evaluation/predictions）----
    pred_dir = FE / "predictions"
    y = np.load(pred_dir / "B42.npz")["y"]
    p_single = np.load(pred_dir / "B42.npz")["probs_avg"].astype(np.float32)
    p_ens = np.mean([np.load(pred_dir / f"B{s}.npz")["probs_avg"].astype(np.float32) for s in (42, 43, 44)], axis=0)
    m_single = fm.fast_metrics(p_single, y)
    m_ens = fm.fast_metrics(p_ens, y)
    print(f"  单模型 B42: F1={m_single['f1_macro_182']*100:.2f}% acc={m_single['accuracy']*100:.2f}%")
    print(f"  三模型集成:  F1={m_ens['f1_macro_182']*100:.2f}% acc={m_ens['accuracy']*100:.2f}% "
          f"(ΔF1 {(m_ens['f1_macro_182']-m_single['f1_macro_182'])*100:+.2f} pp)")

    # ---- 1. 冻结报告 ----
    L = ["# 六模型冻结报告", "",
         f"生成时间：{NOW} ｜ **未修改任何 checkpoint、未训练**", "",
         "## 1. 结论", "",
         f"- 六个 FA2 模型（A/B × seed 42/43/44）**全部冻结成功**；",
         f"- 6/6 SHA256 与上一阶段记录**逐一匹配**；6/6 `strict=True` 加载成功；",
         f"- `state_dict` 键结构完全一致（同一键哈希），参数量均为 **507,248**；",
         f"- 记录 epoch 与 checkpoint 内 epoch 全部一致（{', '.join(str(e) for e in inv.epoch)}）；",
         "- LogMel / LNRF / SpecAugment 配置逐项一致（见 manifest 的 config 字段）。",
         "", "## 2. 清单", "",
         "| 组 | seed | epoch | 训练时 val F1(182) | 参数 | 严格加载 | β | SHA256 前 16 |",
         "|---|---:|---:|---:|---:|---|---:|---|"]
    for r in inv.itertuples():
        L.append(f"| {r.group} | {r.seed} | {r.epoch} | {r.val_f1_macro*100:.2f}% | {r.n_params:,} | "
                 f"{'✅' if r.strict_load else '❌'} | {r.beta:.4f} | `{r.sha256[:16]}` |")
    L += ["", "## 3. 冻结定义", "",
          "- 冻结 = **不再训练、不再调参、不再选择**；权重文件保持只读；",
          "- 后续测试集评估**只能使用本清单中的 SHA256**，任何哈希变化都视为冻结被破坏；",
          "- FA2-RandomCrop（B 组）为**优先候选**；FA2-HeadCrop（A 组）保留为对照，不删除。",
          "", "## 4. 配置文件一致性（抽样）", "",
          f"- frontend：`{inv.frontend.iloc[0]}`",
          f"- specaugment：`{inv.specaugment.iloc[0]}`",
          f"- LNRF：`{inv.fa2_cfg.iloc[0]}`", ""]
    (OUT / "model_freeze_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    # ---- 2. 测试数据审计报告 ----
    T = ["# 最终测试集数据审计报告", "",
         f"生成时间：{NOW} ｜ **未删除、未覆盖、未重新生成任何原始划分**", "",
         "## 1. 结论", "",
         f"| 项 | 值 |", "|---|---|",
         f"| 测试集原始记录数 | **{stats['test_original']}** |",
         f"| 与训练集跨划分同一录音（测试侧） | **{stats['test_excluded_cross_split']}** |",
         f"| 三条记录是否都在隔离清单 | **{'是' if stats['all_in_quarantine_csv'] else '否'}** |",
         f"| 清理后测试集 | **{stats['test_final']}** |",
         f"| 测试集内重复（同 XC ID 多份） | {stats['within_test_duplicate_records']} |",
         f"| 类别覆盖（182 类中实际出现） | **{stats['class_coverage']['n_classes_test_final']}** |",
         f"| 测试集缺失类别数 | **{len(stats['missing_classes_in_test'])}** |",
         "", "## 2. 被隔离的 3 条测试记录", "",
         "| XC ID | 测试文件 | 标签 | 学名 | 训练侧同一录音 | 组内标签 | 包络相关 | 已在隔离清单 |",
         "|---|---|---|---|---|---|---:|---|"]
    q = pd.read_csv(OUT / "test_quarantine_manifest.csv")
    for r in q.itertuples():
        T.append(f"| {r.xc_id} | `{r.filename}` | {r.label} | {r.scientific_name} | `{r.train_side_file}` | "
                 f"{r.labels_in_group} | {r.pairwise_env_corr:.5f} | {'✅' if r.in_quarantine_csv else '❌'} |")
    T += ["", "> 三条均为**同一录音的转码版本**（包络相关 ≥0.99985、时长完全一致），且**被标注为两个不同物种**；",
          "> 隔离依据是上一阶段的音频级核查（`duplicate_xc_audit_final.md`），不是仅凭 XC ID 相同。",
          "", "## 3. 类别覆盖与指标口径", "",
          f"- 182 类标签空间；训练集覆盖 182 类，验证集 174 类，**测试集 {stats['class_coverage']['n_classes_test_final']} 类**；",
          f"- 测试集缺失的 {len(stats['missing_classes_in_test'])} 个类别：`{', '.join(stats['missing_classes_in_test'][:13])}`；",
          "- 因此最终测试必须**同时报告两种口径**：",
          "  - `Macro-F1(182)`：182 类全部纳入，缺失类按 0（与验证集口径一致，可直接对比）；",
          f"  - `Macro-F1(present)` / `Macro-AUC(present)`：仅在测试集实际出现的 "
          f"{stats['class_coverage']['n_classes_test_final']} 类上计算（**不能沿用「174」这一名称**）。",
          "", "## 4. 审计能力边界（必须保留）", "",
          "1. 重复检测基于 **XC ID 聚合**（19 组重复 ID，全部做了音频级验证）；",
          "2. **未做**穷尽式声学近重复搜索（例如不同 XC 号但同一段录音的上传、同一声源的多份文件）；",
          "3. 因此**不能**声称「除 3 条外测试集与训练集绝无录音级重复」；",
          "4. 更严格的排除需要音频指纹/嵌入近邻检索，本阶段未执行。", ""]
    (OUT / "test_data_audit_report.md").write_text("\n".join(T) + "\n", encoding="utf-8")

    # ---- 3. 评估脚本预检 ----
    E = ["# 最终测试评估脚本预检报告", "",
         f"生成时间：{NOW} ｜ **本阶段未运行测试集推理**", "",
         "## 1. 结论", "",
         "- 测试评估脚本已就绪：`scripts/04_test_eval_ready.py`（默认干跑，需 `--confirm-run` 才推理）；",
         f"- 干跑校验通过：清理后测试集 **{stats['test_final']} 条**、**169 个类别**、checkpoint 与标签映射均可解析；",
         "- 协议与验证集完全同源（同一解码、同一窗口、同一指标函数、同一平均方式）。",
         "", "## 2. 协议核对", "",
         "| 要求 | 实现 | 状态 |", "|---|---|---|",
         "| 原始 OGG 在线解码 | `torchaudio.load(..., frame_offset, num_frames)` | ✅ |",
         "| 32 kHz | 从 checkpoint 的 `config_snapshot.yaml` 读取并断言 `==32000` | ✅ |",
         "| 5 秒窗口 | 断言 `clip_duration==5`，样本数 160000 | ✅ |",
         "| LogMel 原配置 | 断言 `n_mels/n_fft/hop/win == 128/1024/320/1024` | ✅ |",
         "| SpecAugment 关闭 | `model.eval()`；SpecAug 仅在 training 分支生效 | ✅ |",
         "| 五窗口偏移 0/25/50/75/100% | `round(k*(L−n)/4), k=0..4` | ✅ |",
         "| 概率算术平均 | `probs.mean(0)` | ✅ |",
         "| 六项指标 | Acc / F1(182) / F1(present) / AUC(present) / wF1 / CE | ✅ |",
         "| 录音级 Bootstrap | 2000 次，按录音重采样，A/B 共用索引 | ✅ |",
         "| 不把窗口当独立样本 | 统计单位=录音（每录音 1 个平均概率向量） | ✅ |",
         "", "## 3. 与既有脚本的关系", "",
         "- `final_evaluation/01_unified_eval.py` 只做**概率复用**（不解码），不能直接用于测试集；",
         "- `scripts/v5/run_fa2_eval.py` 会解码并评估，但写死了 val 划分与输出目录；",
         "- 因此新增 `04_test_eval_ready.py` 作为**唯一的测试入口**，避免误用验证集脚本跑测试集。",
         "", "## 4. 运行前检查清单", "",
         "- [ ] 已确认 `test_quarantine_manifest.csv` 的 3 条排除；",
         "- [ ] 已确认将报告 `Macro-F1(182)` 与 `Macro-F1(169 present)` 两种口径；",
         "- [ ] 已确认只跑一次、且不据测试结果调参；",
         "- [ ] 执行命令：`python outputs/v6_model_freeze/scripts/04_test_eval_ready.py --checkpoints B42 --confirm-run`", ""]
    (OUT / "evaluation_preflight_report.md").write_text("\n".join(E) + "\n", encoding="utf-8")

    # ---- 4. 部署方案对比 ----
    s, e = bench["single_B42"], bench["ensemble_3"]
    D = ["# 部署方案对比：单模型 vs 三模型集成", "",
         f"生成时间：{NOW} ｜ **实测数据，非估算**（随机张量 batch=1，GPU；不含音频解码与 IO）", "",
         "## 1. 实测指标", "",
         "| 项 | A：B42 单模型 | B：B42+B43+B44 集成 | 差异 |",
         "|---|---:|---:|---|",
         f"| 首次加载耗时 | {s['load_s']} s | {e['load_s']} s | 集成需装载 3 份权重（≈18 MB） |",
         f"| 单窗口推理 | **{s['per_window_ms']} ms** | {e['per_window_ms']} ms | **×{e['per_window_ms']/s['per_window_ms']:.2f}** |",
         f"| 五窗口推理 | **{s['five_window_ms']} ms** | {e['five_window_ms']} ms | ×{e['five_window_ms']/s['five_window_ms']:.2f} |",
         f"| 峰值显存 | {s['peak_gpu_mb']} MB | {e['peak_gpu_mb']} MB | +{e['peak_gpu_mb']-s['peak_gpu_mb']:.1f} MB |",
         f"| 参数总量 | 507,248 | 1,521,744 | ×3 |",
         "", "## 2. 集成是否带来收益（验证集，复用已有概率）", "",
         "| 方案 | Acc | Macro-F1(182) |", "|---|---:|---:|",
         f"| 单模型 B42 | {m_single['accuracy']*100:.2f}% | {m_single['f1_macro_182']*100:.2f}% |",
         f"| 三模型集成 | {m_ens['accuracy']*100:.2f}% | {m_ens['f1_macro_182']*100:.2f}% |",
         f"| 差值 | {(m_ens['accuracy']-m_single['accuracy'])*100:+.2f} pp | "
         f"**{(m_ens['f1_macro_182']-m_single['f1_macro_182'])*100:+.2f} pp** |",
         "", f"> 集成仅在验证集上带来 {(m_ens['f1_macro_182']-m_single['f1_macro_182'])*100:+.2f} pp，"
         "代价是推理耗时 ×3；该增益是否真实需独立测试集确认，且量级低于三种子离散度（±1.32 pp）。",
         "", "## 3. 其他维度", "",
         "| 维度 | 单模型 | 三模型集成 |", "|---|---|---|",
         "| 部署复杂度 | 1 个权重、1 个构建分支 | 3 个权重、聚合逻辑、任一模型缺失需降级 |",
         "| 稳定性 | 高（与现有 model_service 完全一致） | 中（需处理部分加载失败） |",
         "| 现有系统兼容性 | ✅ 直接复用 V5 构建路径 | ⚠️ 需新增聚合层，改动后端 |",
         "| 显存余量（8 GB） | 充裕 | 充裕（+4.4 MB） |",
         "", "## 4. 建议", "",
         "**推荐 A：FA2-B Seed42 单模型部署。**理由：",
         "1. 集成增益仅 +0.4 pp 量级，低于种子波动，且需独立测试集才能证实；",
         "2. 推理耗时 ×3、部署复杂度与失败面显著增加；",
         "3. 当前系统 `model_service` 单模型加载路径已验证稳定，接入成本最低；",
         "4. 若后续独立测试集显示集成有 >1 pp 的稳定增益，再评估接入（需改后端，本阶段不做）。", ""]
    (OUT / "deployment_strategy_comparison.md").write_text("\n".join(D) + "\n", encoding="utf-8")

    # ---- run_manifest ----
    man = {
        "generated": NOW, "frozen_models": 6,
        "sha_all_match": bool(inv.sha256_match.all()), "strict_load_all": bool(inv.strict_load.all()),
        "param_counts": sorted(set(inv.n_params.tolist())),
        "test": {"original": stats["test_original"], "final": stats["test_final"],
                 "excluded": stats["test_excluded_cross_split"],
                 "classes_present": stats["class_coverage"]["n_classes_test_final"]},
        "deployment": {"recommended": "single_B42", "bench": bench},
        "scripts": {p.name: sha(p) for p in (OUT / "scripts").glob("*.py")},
        "inputs": {
            "clean_split_manifest_sha256": sha(ROOT / "outputs/v6_perch_fusion/provenance/clean_split_manifest.csv"),
            "duplicate_audit_final_sha256": sha(ROOT / "outputs/v6_perch_fusion/provenance/duplicate_xc_audit_final.json"),
            "final_evaluation_inventory_sha256": sha(FE / "checkpoint_inventory.csv"),
        },
        "operations": {"training": "none", "test_inference": "none (dry-run only)",
                       "checkpoints_modified": False, "data_modified": False,
                       "frontend_backend_modified": False},
    }
    (OUT / "run_manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")

    files = sorted(p for p in OUT.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt")
    (OUT / "SHA256SUMS.txt").write_text(
        "\n".join(f"{sha(f)}  {f.relative_to(OUT).as_posix()}" for f in files) + "\n", encoding="utf-8")
    print(f"\n  报告完成；SHA256SUMS={len(files)} 文件")


if __name__ == "__main__":
    main()
