# -*- coding: utf-8 -*-
"""最终测试集评估脚本（**默认干跑，不会推理**）。

用法（确认后再执行）：
    python 04_test_eval_ready.py --checkpoints B42                 # 干跑，只校验清单/配置
    python 04_test_eval_ready.py --checkpoints B42 --confirm-run   # 真正跑测试集

设计约束（与验证集协议完全一致）：
- 原始 OGG 在线解码（torchaudio.load + 5 s seek）
- 32 kHz / 5 s / 128 mel / n_fft=1024 / hop=320 / win=1024（全部从 checkpoint 的 config_snapshot 读取）
- 五窗口偏移 round(k*(L-n)/4), k=0..4
- 五窗口 softmax 概率算术平均
- 指标：Acc / Macro-F1(182) / Macro-F1(出现类) / Macro-AUC(出现类) / Weighted-F1 / CE
- 录音级配对 Bootstrap（2000 次，同一索引）
- 只读，不写任何原始数据
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchaudio
import yaml

ROOT = Path(r"D:\Projects\MambaBird")
OUT = ROOT / "outputs" / "v6_model_freeze"
MANI = ROOT / "outputs" / "v6_perch_fusion" / "provenance" / "clean_split_manifest.csv"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(OUT / "scripts"))
sys.path.insert(0, str(ROOT / "outputs/v6_fa2_randomcrop/final_evaluation/scripts"))

MANIFEST = {
    "B42": ROOT / "outputs/v6_fa2_randomcrop/runs/V5_FA2_RANDCROP_m0lnrf_s42_20261124_204936",
    "B43": ROOT / "outputs/v6_fa2_randomcrop/runs/V5_FA2_RANDCROP_m0lnrf_s43_20261124_210631",
    "B44": ROOT / "outputs/v6_fa2_randomcrop/runs/V5_FA2_RANDCROP_m0lnrf_s44_20261124_212456",
    "A42": ROOT / "outputs/v5_fa2/runs/V5_FA2_LNRF_seed42_m0lnrf_s42_20261123_163105",
    "A43": ROOT / "outputs/v5_fa2/runs/seed43",
    "A44": ROOT / "outputs/v5_fa2/runs/seed44",
}
N, SR, NW = 160000, 32000, 5
LBL = np.arange(182)


def load_test_list():
    man = pd.read_csv(MANI)
    t = man[man.split == "test"].copy()
    t["xc_id"] = t["xc_id"].astype(str)
    # 与 test_quarantine_manifest.csv 一致的排除规则
    q = pd.read_csv(OUT / "test_quarantine_manifest.csv")
    excl = set(q.filename)
    t = t[~t.filename.isin(excl)]
    return t


@torch.no_grad()
def infer(model, names, audio_root, logmel_note):
    probs = np.zeros((NW, len(names), 182), dtype=np.float32)
    for k in range(NW):
        for i, name in enumerate(names):
            p = audio_root / name
            L = torchaudio.info(str(p)).num_frames
            ms = max(0, L - N)
            st = int(round(k * ms / (NW - 1)))
            w, _ = torchaudio.load(str(p), frame_offset=st, num_frames=N)
            w = w.mean(dim=0) if w.shape[0] > 1 else w.squeeze(0)
            if w.shape[0] < N:
                w = torch.nn.functional.pad(w, (0, N - w.shape[0]))
            probs[k, i] = torch.softmax(model(w[:N].unsqueeze(0).cuda(), None).float(), 1).cpu().numpy()[0]
        print(f"    window {k} done", flush=True)
    return probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", default="B42", help="逗号分隔，如 B42 或 B42,B43,B44")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--confirm-run", action="store_true", help="未指定时只做干跑校验")
    a = ap.parse_args()

    test = load_test_list()
    names = test.filename.tolist()
    y = test.label.map({c: i for i, c in enumerate(
        json.loads((ROOT / "outputs/v6_perch_fusion/features/label_map.json").read_text(encoding="utf-8")))}).values
    y = y.astype(np.int64)
    print(f"测试集（清理后）: {len(names)} 条 | 类别 {len(np.unique(y))} 个")

    keys = [k.strip() for k in a.checkpoints.split(",") if k.strip()]
    for k in keys:
        assert k in MANIFEST, f"未知 checkpoint 别名: {k}"
        assert (MANIFEST[k] / "checkpoints/best.pt").is_file(), f"缺权重: {k}"

    from importlib import import_module
    from mambabird.v5.freq_nonlinear import M0LNRFModel
    fm = import_module("00_fast_metrics")

    if not a.confirm_run:
        print("\n[干跑] 已完成：清单校验、checkpoint 存在性、标签映射。未加载模型、未推理。")
        print(f"[干跑] 将评估: {keys} | 五窗口 {NW} | bootstrap {a.n_boot}")
        return

    audio_root = ROOT / "data_raw/birdclef2024/train_audio"
    all_probs = []
    t0 = time.time()
    for k in keys:
        cfg = yaml.safe_load((MANIFEST[k] / "config_snapshot.yaml").read_text(encoding="utf-8"))
        assert int(cfg["data"]["sample_rate"]) == SR and int(cfg["data"]["clip_duration"]) == 5
        fe = cfg["frontend"]
        assert (fe["n_mels"], fe["n_fft"], fe["hop_length"], fe["win_length"]) == (128, 1024, 320, 1024)
        model = M0LNRFModel(cfg, num_classes=182).cuda().eval()
        st = torch.load(MANIFEST[k] / "checkpoints/best.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(st["model_state_dict"], strict=True)
        print(f"  {k}: 配置校验通过，开始推理…", flush=True)
        all_probs.append(infer(model, names, audio_root, fe))
        del model
        torch.cuda.empty_cache()

    probs = np.mean(all_probs, axis=0) if len(all_probs) > 1 else all_probs[0]
    avg = probs.mean(0)
    head = fm.fast_metrics(probs[0], y)
    avgm = fm.fast_metrics(avg, y)
    print(f"\n  五窗口平均: Acc {avgm['accuracy']*100:.2f}% F1(182) {avgm['f1_macro_182']*100:.2f}% "
          f"F1(present) {avgm['f1_macro_174']*100:.2f}% AUC(present) {avgm['roc_auc_174']*100:.2f}%")

    rng = np.random.default_rng(2026)
    d = []
    for _ in range(a.n_boot):
        idx = rng.integers(0, len(y), len(y))
        d.append(fm.fast_metrics(avg[idx], y[idx])["f1_macro_182"])
    ci = [float(np.percentile(d, 2.5) * 100), float(np.percentile(d, 97.5) * 100)]

    res = {"checkpoints": keys, "n_test": len(names), "n_classes_present": int(len(np.unique(y))),
           "head": head, "avg": avgm, "f1_bootstrap_ci_pp": ci,
           "elapsed_s": round(time.time() - t0, 1)}
    np.savez_compressed(OUT / "test_probs.npz", probs=probs.astype(np.float16), y=y, files=np.array(names))
    (OUT / "test_metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  完成 {res['elapsed_s']}s；结果写入 test_metrics.json / test_probs.npz")


if __name__ == "__main__":
    main()
