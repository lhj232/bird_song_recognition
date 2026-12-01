# -*- coding: utf-8 -*-
"""
MambaBird 答辩实验结果 —— 只读核验脚本。

只做：读文件、（可选）读 checkpoint 的 state_dict 元数据、算 SHA256、重算统计汇总。
不做：训练、推理、修改任何历史文件。
"""
import csv
import hashlib
import json
import math
import statistics
from datetime import datetime
from pathlib import Path

ROOT = Path(r"D:\Projects\MambaBird")
OUT = ROOT / "outputs" / "defense_audit"
FA2 = ROOT / "outputs" / "v5_fa2"
M0_RUN = ROOT / "outputs" / "v5_raw_pipeline_ab" / "runs" / "v5_182cls_m0-specaug-headraw_s42_20261123_135156"

FA2_RUNS = {
    42: FA2 / "runs" / "V5_FA2_LNRF_seed42_m0lnrf_s42_20261123_163105",
    43: FA2 / "runs" / "seed43",
    44: FA2 / "runs" / "seed44",
}
AP_RUNS = {
    42: M0_RUN,
    43: FA2 / "runs" / "seed43_aprime",
    44: FA2 / "runs" / "seed44_aprime",
}
EVAL_DIRS = {42: FA2 / "eval", 43: FA2 / "eval_seed43", 44: FA2 / "eval_seed44"}

EXPECTED_CKPT = {
    42: "aabcbd0bde930e6654d5af0972220e0bfbbfb936977b3d6234e470389638b9ee",
    43: "d1db79dfbe9a5c7e5b5ea884aac44fc17c177fa412ee042da6b79ea7e50c69bb",
    44: "0da03813e0609bcee177cbc1c9fb5d756a7c98b2ea64f5576bf3d0449dc79397",
}

EXPECT_F1 = {42: (0.3907, 0.4105), 43: (0.3925, 0.3998), 44: (0.3951, 0.4314)}
EXPECT_ACC = {42: (0.6147, 0.6434), 43: (0.6348, 0.6450), 44: (0.6229, 0.6450)}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_files():
    items = []
    for seed, run in FA2_RUNS.items():
        for pat in ("checkpoints/*.pt", "*.yaml", "*.yml", "config*.json", "train_log.csv",
                    "history.csv", "branch_diagnostics.csv", "lnrf_diagnostics.csv", "logs*.txt"):
            for p in sorted(run.glob(pat)):
                items.append((f"FA2_seed{seed}", p))
    for p in sorted(M0_RUN.glob("checkpoints/*.pt")):
        items.append(("M0_seed42", p))
    for pat in ("*.yaml", "*.yml", "config*.json", "train_log.csv", "history.csv"):
        for p in sorted(M0_RUN.glob(pat)):
            items.append(("M0_seed42", p))
    for seed, d in EVAL_DIRS.items():
        for pat in ("metrics.json", "per_window_metrics.csv", "per_recording_paired.csv",
                    "per_class_avg.csv", "predictions.npz", "window_offsets.csv"):
            for p in sorted(d.glob(pat)):
                items.append((f"eval_seed{seed}", p))
    for name in ("multiseed_metrics.csv", "multiseed_diagnostics.csv", "multiseed_summary.json",
                 "FA2_multiseed_summary.md"):
        p = FA2 / name
        if p.is_file():
            items.append(("multiseed", p))
    for p in sorted((FA2 / "final_archive").glob("MANIFEST.json")):
        items.append(("archive", p))
    return items


def write_inventory():
    rows = []
    for group, p in collect_files():
        st = p.stat()
        rows.append({
            "group": group,
            "path": str(p),
            "rel_path": str(p.relative_to(ROOT)),
            "exists": True,
            "size_bytes": st.st_size,
            "size_kb": round(st.st_size / 1024, 1),
            "modified": datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
            "suffix": p.suffix.lower(),
            "sha256": sha256(p) if st.st_size < 64 * 1024 * 1024 else "(skip:>64MB)",
        })
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "file_inventory.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"file_inventory.csv: {len(rows)} 行")
    return rows


def verify_checkpoints():
    import torch

    rows = []
    # FA-2 三个种子
    for seed, run in FA2_RUNS.items():
        ck = run / "checkpoints" / "best.pt"
        row = {"seed": seed, "role": "FA2", "path": str(ck), "exists": ck.is_file()}
        if ck.is_file():
            row["sha256"] = sha256(ck)
            row["sha256_expected"] = EXPECTED_CKPT[seed]
            row["sha256_match"] = row["sha256"] == EXPECTED_CKPT[seed]
            row["size_mb"] = round(ck.stat().st_size / 1024 / 1024, 2)
            try:
                obj = torch.load(ck, map_location="cpu", weights_only=False)
                row["load_ok"] = True
                row["ckpt_keys"] = ",".join(sorted(obj.keys())[:12]) if isinstance(obj, dict) else type(obj).__name__
                sd = obj.get("model_state_dict") or obj.get("model_state") or obj.get("state_dict") or {}
                if isinstance(sd, dict) and sd:
                    n = sum(v.numel() for v in sd.values() if hasattr(v, "numel"))
                    row["n_params_from_state_dict"] = n
                    lnrf_keys = [k for k in sd if "lnrf" in k]
                    row["lnrf_param_count"] = len(lnrf_keys)
                    row["has_lnrf"] = bool(lnrf_keys)
                    row["has_beta"] = any(k.endswith("lnrf.beta") or k == "lnrf.beta" for k in sd)
                for k in ("epoch", "seed", "config", "val_metrics", "model_type", "selection_metric"):
                    if isinstance(obj, dict) and k in obj:
                        v = obj[k]
                        row[f"ckpt_{k}"] = json.dumps(v, ensure_ascii=False)[:200] if isinstance(v, (dict, list)) else v
            except Exception as e:  # noqa: BLE001
                row["load_ok"] = False
                row["load_error"] = f"{type(e).__name__}: {e}"
        rows.append(row)

    # M0 (A') 三个种子：seed42 用原始 run；43/44 用 Aprime 权重
    m0_ckpts = {seed: run / "checkpoints" / "best.pt" for seed, run in AP_RUNS.items()}

    diag = {int(r["seed"]): r for r in csv.DictReader(open(FA2 / "final_archive" / "data" / "multiseed_diagnostics.csv", encoding="utf-8"))}

    for seed, ck in m0_ckpts.items():
        row = {"seed": seed, "role": "M0(Aprime)", "path": str(ck), "exists": ck.is_file()}
        if ck.is_file():
            row["sha256"] = sha256(ck)
            row["sha256_expected"] = diag[seed]["aprime_ckpt_sha256"]
            row["sha256_match"] = row["sha256"] == diag[seed]["aprime_ckpt_sha256"]
            row["size_mb"] = round(ck.stat().st_size / 1024 / 1024, 2)
            try:
                obj = torch.load(ck, map_location="cpu", weights_only=False)
                row["load_ok"] = True
                row["ckpt_keys"] = ",".join(sorted(obj.keys())[:12]) if isinstance(obj, dict) else type(obj).__name__
                sd = obj.get("model_state_dict") or obj.get("model_state") or obj.get("state_dict") or {}
                if isinstance(sd, dict) and sd:
                    row["n_params_from_state_dict"] = sum(v.numel() for v in sd.values() if hasattr(v, "numel"))
                    row["has_lnrf"] = any("lnrf" in k for k in sd)
                for k in ("epoch", "seed", "config", "val_metrics", "model_type"):
                    if isinstance(obj, dict) and k in obj:
                        v = obj[k]
                        row[f"ckpt_{k}"] = json.dumps(v, ensure_ascii=False)[:200] if isinstance(v, (dict, list)) else v
            except Exception as e:  # noqa: BLE001
                row["load_ok"] = False
                row["load_error"] = f"{type(e).__name__}: {e}"
        rows.append(row)

    keys = sorted({k for r in rows for k in r})
    with open(OUT / "checkpoint_verification.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})
    print(f"checkpoint_verification.csv: {len(rows)} 行")
    return rows


def extract_metrics():
    """从三个评估目录的 metrics.json 提取 avg 指标。"""
    out = {}
    for seed, d in EVAL_DIRS.items():
        j = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        out[seed] = {"n_val": j.get("n_val"), "n_windows": j.get("n_windows"),
                     "window_policy": j.get("window_policy"), "models": {}}
        for model in ("Aprime", "FA2"):
            node = j["metrics"][model]
            avg = node.get("avg", node)
            out[seed]["models"][model] = {
                "head": node.get("head", {}),
                "avg": {k: avg.get(k) for k in
                        ("accuracy", "f1_macro_182", "f1_macro_174", "f1_weighted",
                         "roc_auc_174", "ce_on_probs", "n_auc_classes", "n_pred_classes")},
                "raw_keys": sorted(avg.keys()),
            }
        out[seed]["compare"] = j.get("compare", {})
        out[seed]["decision"] = j.get("decision", j.get("decision_seed42_rule", {}))
    (OUT / "raw_eval_metrics.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def t_test_paired(a, b):
    """配对 t 检验（双尾），返回 t 与 p。样本量 3。"""
    d = [y - x for x, y in zip(a, b)]
    n = len(d)
    m = statistics.mean(d)
    sd = statistics.stdev(d)
    if sd == 0:
        return float("inf"), 0.0
    t = m / (sd / math.sqrt(n))
    # 自由度 n-1 的双尾 p（用 t 分布 CDF 的解析近似：Student t）
    df = n - 1
    # 使用正则化不完全 Beta 函数
    x = df / (df + t * t)

    def betacf(a_, b_, x_):
        MAXIT, EPS, FPMIN = 200, 3e-16, 1e-300
        qab, qap, qam = a_ + b_, a_ + 1.0, a_ - 1.0
        c, d_ = 1.0, 1.0 - qab * x_ / qap
        if abs(d_) < FPMIN:
            d_ = FPMIN
        d_ = 1.0 / d_
        h = d_
        for m_ in range(1, MAXIT + 1):
            m2 = 2 * m_
            aa = m_ * (b_ - m_) * x_ / ((qam + m2) * (a_ + m2))
            d_ = 1.0 + aa * d_
            if abs(d_) < FPMIN:
                d_ = FPMIN
            c = 1.0 + aa / c
            if abs(c) < FPMIN:
                c = FPMIN
            d_ = 1.0 / d_
            h *= d_ * c
            aa = -(a_ + m_) * (qab + m_) * x_ / ((a_ + m2) * (qap + m2))
            d_ = 1.0 + aa * d_
            if abs(d_) < FPMIN:
                d_ = FPMIN
            c = 1.0 + aa / c
            if abs(c) < FPMIN:
                c = FPMIN
            d_ = 1.0 / d_
            de = d_ * c
            h *= de
            if abs(de - 1.0) < EPS:
                break
        return h

    def betai(a_, b_, x_):
        if x_ <= 0:
            return 0.0
        if x_ >= 1:
            return 1.0
        lbeta = math.lgamma(a_) + math.lgamma(b_) - math.lgamma(a_ + b_)
        bt = math.exp(lgamma_ := (math.log(x_) * a_ + math.log(1 - x_) * b_ - lbeta)) if False else math.exp(
            a_ * math.log(x_) + b_ * math.log(1 - x_) - lbeta)
        if x_ < (a_ + 1) / (a_ + b_ + 2):
            return bt * betacf(a_, b_, x_) / a_
        return 1.0 - bt * betacf(b_, a_, 1 - x_) / b_

    p = betai(df / 2.0, 0.5, x)
    return t, p


def recompute(metrics):
    rows = []
    for seed in (42, 43, 44):
        m = metrics[seed]["models"]
        a, f = m["Aprime"]["avg"], m["FA2"]["avg"]
        rows.append({
            "seed": seed,
            "M0_acc": a["accuracy"], "FA2_acc": f["accuracy"], "dAcc_pp": (f["accuracy"] - a["accuracy"]) * 100,
            "M0_f1_182": a["f1_macro_182"], "FA2_f1_182": f["f1_macro_182"], "dF1_182_pp": (f["f1_macro_182"] - a["f1_macro_182"]) * 100,
            "M0_f1_174": a["f1_macro_174"], "FA2_f1_174": f["f1_macro_174"], "dF1_174_pp": (f["f1_macro_174"] - a["f1_macro_174"]) * 100,
            "M0_auc": a["roc_auc_174"], "FA2_auc": f["roc_auc_174"], "dAUC_pp": (f["roc_auc_174"] - a["roc_auc_174"]) * 100,
            "M0_wF1": a["f1_weighted"], "FA2_wF1": f["f1_weighted"],
            "M0_ce": a["ce_on_probs"], "FA2_ce": f["ce_on_probs"],
            "M0_head_acc": m["Aprime"]["head"].get("accuracy"), "FA2_head_acc": m["FA2"]["head"].get("accuracy"),
            "M0_head_f1": m["Aprime"]["head"].get("f1_macro_182"), "FA2_head_f1": m["FA2"]["head"].get("f1_macro_182"),
        })

    def stats(key_m0, key_fa2):
        m0 = [r[key_m0] for r in rows]
        fa = [r[key_fa2] for r in rows]
        d = [b - a for a, b in zip(m0, fa)]
        t, p = t_test_paired(m0, fa)
        return {
            "M0_mean": statistics.mean(m0), "M0_std": statistics.stdev(m0),
            "FA2_mean": statistics.mean(fa), "FA2_std": statistics.stdev(fa),
            "diff_mean_pp": statistics.mean(d) * 100, "diff_std_pp": statistics.stdev(d) * 100,
            "n_positive": sum(1 for x in d if x > 0),
            "t": t, "p": p,
        }

    summary = {
        "n_seeds": 3,
        "std_type": "样本标准差 (ddof=1)",
        "accuracy": stats("M0_acc", "FA2_acc"),
        "f1_182": stats("M0_f1_182", "FA2_f1_182"),
        "f1_174": stats("M0_f1_174", "FA2_f1_174"),
        "auc": stats("M0_auc", "FA2_auc"),
        "wf1": stats("M0_wF1", "FA2_wF1"),
        "ce": stats("M0_ce", "FA2_ce"),
        "per_seed": rows,
    }
    with open(OUT / "multiseed_verified_metrics.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (OUT / "multiseed_verified_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("multiseed_verified_metrics.csv / multiseed_verified_summary.json 已生成")
    return summary


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    inv = write_inventory()
    ck = verify_checkpoints()
    met = extract_metrics()
    summ = recompute(met)

    print("\n=== 指标（五窗口概率平均，avg）===")
    for r in summ["per_seed"]:
        print(f"  seed{r['seed']}: F1 {r['M0_f1_182']*100:.2f}% → {r['FA2_f1_182']*100:.2f}% "
              f"(Δ{r['dF1_182_pp']:+.2f}pp) | Acc {r['M0_acc']*100:.2f}% → {r['FA2_acc']*100:.2f}% "
              f"(Δ{r['dAcc_pp']:+.2f}pp) | AUC {r['M0_auc']*100:.2f}% → {r['FA2_auc']*100:.2f}% "
              f"(Δ{r['dAUC_pp']:+.3f}pp)")
    print("\n=== 汇总（3 种子）===")
    for k in ("accuracy", "f1_182", "f1_174", "auc", "wf1", "ce"):
        s = summ[k]
        print(f"  {k:9s}: M0 {s['M0_mean']*100:.2f}±{s['M0_std']*100:.2f}% | "
              f"FA2 {s['FA2_mean']*100:.2f}±{s['FA2_std']*100:.2f}% | "
              f"Δ {s['diff_mean_pp']:+.3f}±{s['diff_std_pp']:.3f}pp | 正向 {s['n_positive']}/3 | "
              f"t={s['t']:.3f} p={s['p']:.4f}")
    print("\n=== 权重核验 ===")
    for r in ck:
        print(f"  seed{r['seed']} {r['role']}: exists={r['exists']} sha_match={r.get('sha256_match')} "
              f"params={r.get('n_params_from_state_dict')} lnrf={r.get('has_lnrf')} beta={r.get('has_beta')} "
              f"load={r.get('load_ok')}")


if __name__ == "__main__":
    main()
