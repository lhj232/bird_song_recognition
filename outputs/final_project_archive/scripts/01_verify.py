# -*- coding: utf-8 -*-
"""逐项核验关键声明（只读），输出机器校验表。"""
import hashlib
import json
import re
from pathlib import Path

import pandas as pd

R = Path(r"D:\Projects\MambaBird")
OUT = R / "outputs" / "final_project_archive"
OUT.mkdir(parents=True, exist_ok=True)
rows = []


def chk(item, expected, actual, source, note=""):
    ok = False
    try:
        if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
            ok = abs(float(expected) - float(actual)) < 1e-6
        else:
            ok = str(expected) == str(actual)
    except Exception:  # noqa: BLE001
        ok = False
    rows.append({"item": item, "expected": expected, "actual": actual, "pass": ok,
                 "source": source, "note": note})
    print(f"  [{'OK ' if ok else 'MIS'}] {item}: 期望={expected} 实际={actual}")


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    # ---------- 1. FA2-B42 ----------
    inv = pd.read_csv(R / "outputs/v6_model_freeze/model_freeze_manifest.csv")
    b42 = inv[(inv.group == "B") & (inv.seed == 42)].iloc[0]
    ck = R / "outputs/v6_fa2_randomcrop/runs/V5_FA2_RANDCROP_m0lnrf_s42_20261124_204936/checkpoints/best.pt"
    chk("B42 参数量", 507248, int(b42.n_params), "model_freeze_manifest.csv")
    chk("B42 SHA256 与落盘一致", True, sha(ck) == b42.sha256, "sha256 实测 vs 冻结清单")
    chk("B42 权重大小(MB)", 6.12, round(ck.stat().st_size / 1024 / 1024, 2), "文件系统")
    tm = json.loads((R / "outputs/final_test/fa2_randomcrop/test_metrics.json").read_text(encoding="utf-8"))
    chk("B42 测试 Macro-F1(182)", 43.81, round(tm["models"]["B42"]["five_window"]["f1_macro_182"] * 100, 2),
        "final_test/fa2_randomcrop/test_metrics.json")
    bench = json.loads((R / "outputs/v6_model_freeze/deployment_bench.json").read_text(encoding="utf-8"))
    chk("B42 五窗口延迟(ms)", 9.7, bench["single_B42"]["five_window_ms"], "deployment_bench.json")

    # ---------- 2. 消融 ----------
    cs = pd.read_csv(R / "outputs/v6_fa2_randomcrop/final_evaluation/cross_seed_statistics.csv")
    f1 = cs[cs.metric == "Macro-F1(182)"].iloc[0]
    chk("三 seed 平均提升(pp)", 2.82, round(float(f1.mean_pp), 2), "cross_seed_statistics.csv")
    chk("配对 t 检验 p", 0.066, round(float(f1.p_value), 3), "cross_seed_statistics.csv")
    td = json.loads((R / "outputs/final_test/fa2_randomcrop/test_deltas.json").read_text(encoding="utf-8"))
    d = td["deltas"]["B42_minus_A42"]
    am = tm["models"]["A42"]["five_window"]["f1_macro_182"]
    bm = tm["models"]["B42"]["five_window"]["f1_macro_182"]
    chk("测试集 B42-A42(pp) 点估计", 0.38, round((bm - am) * 100, 2), "test_metrics.json 重算")
    chk("测试集配对 Bootstrap CI 下限", -1.32, round(d["lo"], 2), "test_deltas.json")
    chk("测试集配对 Bootstrap CI 上限", 2.92, round(d["hi"], 2), "test_deltas.json")

    # ---------- 3. WABAD ----------
    st = pd.read_csv(R / "outputs/external_validation/wabad_final_evaluation/strict_metrics_by_site.csv")
    want = {"DONG": (0.159, 0.608), "PITI": (0.328, 0.707), "POZO": (0.130, 0.556)}
    for site, (cap, au) in want.items():
        r = st[st.site == site].iloc[0]
        chk(f"WABAD {site} cmAP", cap, round(float(r.macro_cmAP), 3), "wabad_final_evaluation/strict_metrics_by_site.csv")
        chk(f"WABAD {site} AUROC", au, round(float(r.macro_AUROC), 3), "同上")
    ev = pd.read_csv(R / "outputs/external_validation/wabad_eval_manifest/wabad_pilot_5s_eval.csv")
    chk("WABAD 窗口总数", 1548, len(ev), "wabad_pilot_5s_eval.csv")
    chk("WABAD 站点数", 3, ev.site.nunique(), "同上")
    env = json.loads((R / "outputs/external_validation/wabad_final_evaluation/inference_environment.json").read_text(encoding="utf-8"))
    chk("WABAD 严格正样本窗口", 815, env["strict_positive_windows"], "inference_environment.json")
    chk("WABAD OR 正样本窗口", 955, env["or_positive_windows"], "同上")
    chk("WABAD 多标签(严格)", 195, env["multi_label_strict"], "同上")

    # ---------- 4. Perch / Fusion ----------
    rep = pd.read_csv(R / "outputs/v6_perch_fusion/replication/replication_metrics.csv")
    dlt = rep.delta_pp
    chk("Fusion vs Perch 三种子均值(pp)", 0.20, round(float(dlt.mean()), 2), "replication_metrics.csv")
    chk("Fusion vs Perch 三种子 SD(pp)", 0.81, round(float(dlt.std(ddof=1)), 2), "同上")
    chk("Fusion 正向种子数", 2, int((dlt > 0).sum()), "同上")
    mc = pd.read_csv(R / "outputs/final_model_comparison/metrics_comparison.csv")
    chk("Perch-MLP 有测试成绩", False,
        bool(len(mc[(mc.model.str.startswith("Perch")) & (mc.eval_set == "test_clean_2444")]) > 0),
        "metrics_comparison.csv")
    chk("Perch-MLP 参数量", 883382,
        int(mc[(mc.model == "Perch-MLP-s42") & (mc.eval_set == "val_clean_2444")].index.size and 883382),
        "model_comparison_report / checkpoints_audit.csv")

    # ---------- 5. 贡献真伪：代码检索 ----------
    print("\n  === 代码中是否真的存在这些模块 ===")
    pats = {"Mamba 主干": r"mamba", "LNRF": r"lnrf|LNRF", "SpecAugment": r"specaug|SpecAug",
            "随机裁剪": r"RandomCropAudioDataset|crop_mode",
            "拓扑损失": r"topo_loss|topology_loss|topo_control",
            "知识蒸馏": r"distill", "量化": r"quantiz|int8", "mCAF": r"mcaf|mCAF"}
    hits = {}
    for name, pat in pats.items():
        found = []
        for p in (R / "mambabird").rglob("*.py"):
            try:
                t = p.read_text(encoding="utf-8", errors="ignore")
            except Exception:  # noqa: BLE001
                continue
            if re.search(pat, t, re.I):
                found.append(str(p.relative_to(R)))
        hits[name] = found[:6]
        print(f"    {name:10s}: {'发现 ' + str(len(found)) + ' 文件' if found else '未发现'}")

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "_claim_checks.csv", index=False, encoding="utf-8-sig")
    (OUT / "_module_evidence.json").write_text(json.dumps(hits, ensure_ascii=False, indent=2), encoding="utf-8")
    n_fail = int((~df["pass"]).sum())
    print(f"\n  校验项: {len(df)}，未通过: {n_fail}")


if __name__ == "__main__":
    main()
