# -*- coding: utf-8 -*-
"""第三/四部分：评估脚本属性检查 + 部署方案实测（单模型 vs 三模型集成）。

只做随机张量前向计时，不做任何测试集推理。
"""
import json
import re
import sys
import time
from pathlib import Path

import torch
import yaml

ROOT = Path(r"D:\Projects\MambaBird")
OUT = ROOT / "outputs" / "v6_model_freeze"
sys.path.insert(0, str(ROOT))
from mambabird.v5.freq_nonlinear import M0LNRFModel  # noqa: E402

CK = {
    "B42": ROOT / "outputs/v6_fa2_randomcrop/runs/V5_FA2_RANDCROP_m0lnrf_s42_20261124_204936",
    "B43": ROOT / "outputs/v6_fa2_randomcrop/runs/V5_FA2_RANDCROP_m0lnrf_s43_20261124_210631",
    "B44": ROOT / "outputs/v6_fa2_randomcrop/runs/V5_FA2_RANDCROP_m0lnrf_s44_20261124_212456",
}
PATTERNS = {
    "torchaudio_load(原始OGG解码)": r"torchaudio\.load",
    "32000Hz": r"32000",
    "5s=160000 samples": r"160000",
    "NW=5 窗口": r"\bNW\b.*5|n_windows",
    "五窗口偏移 round(k(L-n)/4)": r"round\(k \* ms / \(NW - 1\)\)|round\(j \* ms",
    "softmax 概率平均": r"mean\(0\)|probs\.mean",
    "eval 模式": r"\.eval\(\)",
    "no_grad": r"no_grad|inference_mode",
    "指标函数(与验证集同源)": r"run_raw_pipeline_eval|fast_metrics",
    "录音级 bootstrap": r"integrers|NBOOT",
    "SpecAugment 关闭": r"eval\(\)|specaug",
}


def check_scripts():
    rows = []
    for name, p in (("final_evaluation/01_unified_eval.py",
                     ROOT / "outputs/v6_fa2_randomcrop/final_evaluation/scripts/01_unified_eval.py"),
                    ("scripts/v5/run_fa2_eval.py", ROOT / "scripts/v5/run_fa2_eval.py"),
                    ("scripts/v5/run_raw_pipeline_eval.py", ROOT / "scripts/v5/run_raw_pipeline_eval.py")):
        t = p.read_text(encoding="utf-8")
        for k, pat in PATTERNS.items():
            rows.append({"script": name, "requirement": k, "found": bool(re.search(pat, t))})
    return rows


def bench_single():
    cfg = yaml.safe_load((CK["B42"] / "config_snapshot.yaml").read_text(encoding="utf-8"))
    t0 = time.time()
    m = M0LNRFModel(cfg, num_classes=182).cuda().eval()
    st = torch.load(CK["B42"] / "checkpoints/best.pt", map_location="cpu", weights_only=False)
    m.load_state_dict(st["model_state_dict"])
    load_s = time.time() - t0
    w = torch.randn(1, 160000, device="cuda")
    with torch.no_grad():
        for _ in range(5):
            m(w)
        torch.cuda.synchronize(); t = time.time()
        for _ in range(30):
            m(w)
        torch.cuda.synchronize()
        ms = (time.time() - t) / 30 * 1000
    mem = torch.cuda.max_memory_allocated() / 1024 / 1024
    del m, w
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    return {"load_s": round(load_s, 3), "per_window_ms": round(ms, 2),
            "five_window_ms": round(ms * 5, 1), "peak_gpu_mb": round(mem, 1)}


def bench_ensemble():
    cfgs = [yaml.safe_load((CK[k] / "config_snapshot.yaml").read_text(encoding="utf-8")) for k in ("B42", "B43", "B44")]
    t0 = time.time()
    ms_ = []
    for k, cfg in zip(("B42", "B43", "B44"), cfgs):
        m = M0LNRFModel(cfg, num_classes=182).cuda().eval()
        st = torch.load(CK[k] / "checkpoints/best.pt", map_location="cpu", weights_only=False)
        m.load_state_dict(st["model_state_dict"])
        ms_.append(m)
    load_s = time.time() - t0
    w = torch.randn(1, 160000, device="cuda")
    with torch.no_grad():
        for _ in range(5):
            for m in ms_:
                m(w)
        torch.cuda.synchronize(); t = time.time()
        for _ in range(30):
            for m in ms_:
                m(w)
        torch.cuda.synchronize()
        ms1 = (time.time() - t) / 30 * 1000
    mem = torch.cuda.max_memory_allocated() / 1024 / 1024
    for m in ms_:
        del m
    del w
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    return {"load_s": round(load_s, 3), "per_window_ms": round(ms1, 2),
            "five_window_ms": round(ms1 * 5, 1), "peak_gpu_mb": round(mem, 1)}


def main():
    rows = check_scripts()
    import pandas as pd
    pd.DataFrame(rows).to_csv(OUT / "eval_script_check.csv", index=False, encoding="utf-8-sig")
    miss = [r for r in rows if not r["found"]]
    print(f"  脚本属性检查: {len(rows)} 项，缺失 {len(miss)} 项")
    for r in miss[:10]:
        print("    缺失:", r["script"], r["requirement"])

    print("\n  单模型基准…")
    s = bench_single()
    print("    ", s)
    print("  三模型集成基准…")
    e = bench_ensemble()
    print("    ", e)
    (OUT / "deployment_bench.json").write_text(
        json.dumps({"single_B42": s, "ensemble_3": e,
                    "note": "随机张量前向计时（batch=1，GPU），未使用任何测试音频；"
                            "五窗口耗时 = 单窗口 × 5（不含解码/IO）"}, ensure_ascii=False, indent=2),
        encoding="utf-8")


if __name__ == "__main__":
    main()
