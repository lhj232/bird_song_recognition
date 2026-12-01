# -*- coding: utf-8 -*-
"""B42 验证指标一致性核查（只读，不训练、不推理）。

目标：确认 41.05% 与 44.61% 分别属于哪个模型/哪次评估，是否同一验证口径。
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"D:\Projects\MambaBird")
FE = ROOT / "outputs" / "v6_fa2_randomcrop" / "final_evaluation"
RC = ROOT / "outputs" / "v6_fa2_randomcrop"
NOW_DIR = ROOT / "outputs" / "v6_model_freeze"
sys_path = ROOT / "outputs" / "v6_fa2_randomcrop" / "final_evaluation" / "scripts"
import sys
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(sys_path))
from importlib import import_module  # noqa: E402
fm = import_module("00_fast_metrics")


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    out = NOW_DIR / "consistency"
    out.mkdir(parents=True, exist_ok=True)
    rows = []

    def add(item, value, source, note=""):
        rows.append({"item": item, "value": value, "source": source, "note": note})
        print(f"  {item:44s} {str(value):>28s}  <- {source}")

    print("=== 1. 各文件中的数值 ===")
    ms = pd.read_csv(FE / "metrics_per_seed.csv")
    a42 = ms[(ms.group == "A") & (ms.seed == 42)].iloc[0]
    b42 = ms[(ms.group == "B") & (ms.seed == 42)].iloc[0]
    add("A42 五窗 avg F1(182)", f"{a42.avg_f1_macro_182*100:.4f}%", "final_evaluation/metrics_per_seed.csv")
    add("B42 五窗 avg F1(182)", f"{b42.avg_f1_macro_182*100:.4f}%", "final_evaluation/metrics_per_seed.csv")
    add("A42 头部 F1(182)", f"{a42.head_f1_macro_182*100:.4f}%", "同上")
    add("B42 头部 F1(182)", f"{b42.head_f1_macro_182*100:.4f}%", "同上")

    v5 = json.loads((ROOT / "outputs/v5_fa2/eval/metrics.json").read_text(encoding="utf-8"))
    add("v5_fa2 原始评估 FA2 avg F1(182)", f"{v5['metrics']['FA2']['avg']['f1_macro_182']*100:.4f}%",
        "outputs/v5_fa2/eval/metrics.json")
    add("v5_fa2 原始评估 Aprime avg F1(182)", f"{v5['metrics']['Aprime']['avg']['f1_macro_182']*100:.4f}%",
        "同上")

    rep = json.loads((RC / "reports/train_perch_fusion_seed42.json").read_text(encoding="utf-8")) if False else None
    abl = (RC / "randomcrop_ablation_report.md").read_text(encoding="utf-8")
    for line in abl.splitlines():
        if "| 42 |" in line and "%" in line:
            add("首轮消融报告 seed42 行", line.strip()[:80], "v6_fa2_randomcrop/randomcrop_ablation_report.md")
            break
    dep = (NOW_DIR / "deployment_strategy_comparison.md").read_text(encoding="utf-8")
    for line in dep.splitlines():
        if "单模型 B42" in line:
            add("部署对比报告 单模型行", line.strip()[:80], "v6_model_freeze/deployment_strategy_comparison.md")
            break

    print("\n=== 2. 逐录音概率文件与口径核对 ===")
    pa = np.load(FE / "predictions" / "A42.npz", allow_pickle=True)
    pb = np.load(FE / "predictions" / "B42.npz", allow_pickle=True)
    fa, fb, ya, yb = pa["files"].astype(str), pb["files"].astype(str), pa["y"], pb["y"]
    add("A42 预测文件录音数", len(fa), "predictions/A42.npz")
    add("B42 预测文件录音数", len(fb), "predictions/B42.npz")
    add("两者录音 ID 顺序完全一致", bool((fa == fb).all()), "逐一比对")
    add("两者标签完全一致", bool((ya == yb).all()), "逐一比对")
    add("验证集类别数（出现）", int(len(np.unique(ya))), "predictions")
    man = pd.read_csv(ROOT / "outputs/v6_perch_fusion/provenance/clean_split_manifest.csv")
    val = man[(man.split == "val") & (~man.exclude_from_clean_eval)]
    add("清洁验证集条数（清单）", len(val), "clean_split_manifest.csv")
    add("预测文件与清洁清单集合一致", bool(set(fa) == set(val.filename)), "集合比对")

    # 用同一函数重算
    pA_avg = pa["probs_avg"].astype(np.float32)
    pB_avg = pb["probs_avg"].astype(np.float32)
    mA, mB = fm.fast_metrics(pA_avg, ya), fm.fast_metrics(pB_avg, yb)
    add("重算 A42 F1(182)", f"{mA['f1_macro_182']*100:.4f}%", "fast_metrics(probs_avg)")
    add("重算 B42 F1(182)", f"{mB['f1_macro_182']*100:.4f}%", "fast_metrics(probs_avg)")
    add("重算 A42 Acc", f"{mA['accuracy']*100:.4f}%", "同上")
    add("重算 B42 Acc", f"{mB['accuracy']*100:.4f}%", "同上")
    add("B42 − A42 (pp)", f"{(mB['f1_macro_182']-mA['f1_macro_182'])*100:+.4f}", "同上")

    # 用 probs_per_window 独立重算（验证平均与窗口数）
    pA5 = pa["probs_per_window"].astype(np.float32)
    pB5 = pb["probs_per_window"].astype(np.float32)
    add("A42 逐窗口数组形状", list(pA5.shape), "predictions/A42.npz")
    add("逐窗口均值 == probs_avg (A)", bool(np.allclose(pA5.mean(0), pA_avg, atol=1e-3)), "数值比对")
    add("逐窗口均值 == probs_avg (B)", bool(np.allclose(pB5.mean(0), pB_avg, atol=1e-3)), "数值比对")

    print("\n=== 3. checkpoint 与配置 ===")
    inv = pd.read_csv(FE / "checkpoint_inventory.csv")
    for g in ("A", "B"):
        r = inv[(inv.group == g) & (inv.seed == 42)].iloc[0]
        add(f"{g}42 checkpoint SHA256", r.sha256[:32], "checkpoint_inventory.csv")
        add(f"{g}42 epoch / val_f1(训练时头部)", f"{int(r.epoch)} / {r.val_f1_macro*100:.2f}%", "同上")
        add(f"{g}42 frontend/specaug", f"{json.loads(r.frontend)['n_mels']} mel / specaug={json.loads(r.specaugment)['enabled']}",
            "checkpoint config_snapshot")

    # 报告里 41.05 的来源定位
    print("\n=== 4. 41.05% 的来源定位 ===")
    hits = []
    for p in (RC / "randomcrop_ablation_report.md", FE / "randomcrop_ablation_report.md",
              NOW_DIR / "deployment_strategy_comparison.md"):
        if not p.is_file():
            continue
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if "41.0" in line or "44.6" in line:
                hits.append({"file": str(p.relative_to(ROOT)), "line": i, "text": line.strip()[:110]})
    for h in hits:
        print(f"  {h['file']}:{h['line']}  {h['text']}")

    df = pd.DataFrame(rows)
    df.to_csv(out / "b42_metric_consistency.csv", index=False, encoding="utf-8-sig")
    (out / "provenance_hits.json").write_text(json.dumps(hits, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写入 {out/'b42_metric_consistency.csv'}（{len(df)} 项）")


if __name__ == "__main__":
    main()
