# -*- coding: utf-8 -*-
"""第三阶段：固化 12 条入选音频 + 双模型滑窗推理（5s 窗 / 2.5s 步长 / 概率平均）。"""
import json, sys, os, time, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(r"D:\Projects\MambaBird")
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)

SELECTED = [
    ("S01", "A", "litegr/XC734480.ogg",
     "periodicity=0.679、flux_mean 低于中位、seg5 活跃度达标（A 组放宽后排序第 3；前两名为 C 组候选/复杂样本）",
     "5/10/17–22/25–30 s 有清晰重复的窄带鸣声（约 3.7–5.6 kHz），背景干净",
     "清晰单一鸣叫（背景低）"),
    ("S02", "A", "grewar3/XC182937.ogg",
     "periodicity=0.610、flux_mean 低于中位；频谱最干净（稀疏高信噪比哨音）",
     "约每 5–8 s 一次纤细哨音（约 5.8–6.2 kHz），其余时段安静",
     "清晰单一鸣叫（极稀疏）"),
    ("S03", "B", "woosan/XC140651.ogg",
     "centroid=7825 Hz、band_high+vhigh 高于中位、flux_std 高于中位",
     "7 次清晰下扫频（约 7.5→4.0 kHz），单次 <0.3 s，局部频率变化明显",
     "短促高频（快速扫频）"),
    ("S04", "B", "comkin1/XC397189.ogg",
     "centroid=8526 Hz（B 组最高）、band_high+vhigh 高",
     "0.5–1.2 s 与 5.0–6.0 s 极短高频脉冲（约 4.5–6 kHz），背景近乎静音",
     "短促高频（稀疏脉冲）"),
    ("S05", "C", "lirplo/XC642220.ogg",
     "centroid=1019 Hz、band_low 高、periodicity=0.767（C 组最高）",
     "0–1 kHz 持续低频带 + 约 5.5/8.8/12 s 周期性上扫哨音",
     "低频持续 + 周期性鸣叫"),
    ("S06", "C", "comsan/XC492978.ogg",
     "centroid=1039 Hz、band_low 高、periodicity=0.717",
     "15–600 Hz 强而连续的低频带，带内能量随时间起伏，高频偶有零星成分",
     "低频为主（连续起伏）"),
    ("S07", "D", "bladro1/XC152449.ogg",
     "peak_count 与 complexity 均 ≥75 分位（仅提名，判定靠人工复核）",
     "复核：≥2 类可分离成分——(i) 1.5/8/9.5/12.5/22/25/27 s 宽带短脉冲；(ii) 约 1.5 kHz 的窄带节奏（3–5 s）",
     "多声源重叠（两类成分）"),
    ("S08", "D", "pursun3/XC653681.ogg",
     "peak_count 与 complexity 均 ≥75 分位（仅提名）",
     "复核：5–15 s 可见 ≥3 条平行谐波轨迹（频率间隔不同），另有贯穿性高频带",
     "多声源重叠（多谐波族）"),
    ("S09", "E", "piekin1/XC608939.ogg",
     "flatness ≥ 中位、band_low ≥ 中位（仅提名）",
     "复核：贯穿全频带的宽带底噪 + 4–4.6 kHz 鸣声脉冲串（0.6–1.5 s、8–10.5 s）",
     "鸟鸣 + 宽带背景干扰（疑似雨/虫/风，未判定具体类型）"),
    ("S10", "E", "grywag/XC135337.ogg",
     "flatness ≥ 中位、band_low ≥ 中位（仅提名）",
     "复核：贯穿性中低频底噪 + 约每 7 s 一次的 5–6.5 kHz 鸣声元素",
     "鸟鸣 + 宽带背景干扰（疑似环境/虫声，未判定具体类型）"),
    ("S11", "F", "graher1/XC528653.ogg",
     "bird_position=tail、thirds_high=0.983、thirds_low≈0",
     "复核：0–15.5 s 基本无目标频带能量，16–20 s 出现明确高频鸣声（3.5–6 kHz）",
     "鸟鸣位于后段"),
    ("S12", "F", "comsan/XC721325.ogg",
     "bird_position=tail、thirds_high=0.994",
     "复核：0–12 s 仅微弱底噪（4.5 s 一个短音），12.5–13.5 s 出现清晰 4.5–6 kHz 元素",
     "鸟鸣位于后段（单次）"),
]

SR, WIN_S, HOP_S = 32000, 5.0, 2.5


def make_windows(y, win=int(WIN_S * SR), hop=int(HOP_S * SR)):
    if len(y) <= win:
        z = np.zeros(win, dtype=np.float32); z[:len(y)] = y[:win]
        return [z], [0]
    starts = list(range(0, len(y) - win + 1, hop))
    if starts[-1] != len(y) - win:
        starts.append(len(y) - win)
    return [y[s:s + win] for s in starts], starts


def main():
    from mambabird.utils.config_parser import load_yaml_config
    from mambabird.v5.specaugment import SpecAugModel
    from mambabird.v5.freq_nonlinear import M0LNRFModel
    from mambabird.data.preprocessing.label_parser import build_label_mapping
    from mambabird.data.datasets.birdclef_dataset import split_metadata
    import torchaudio

    M0_RUN = ROOT / "outputs/v5_raw_pipeline_ab/runs/v5_182cls_m0-specaug-headraw_s42_20261123_135156"
    FA_RUN = ROOT / "outputs/v5_fa2/runs/V5_FA2_LNRF_seed42_m0lnrf_s42_20261123_163105"
    for p, exp in ((M0_RUN / "checkpoints/best.pt",
                    "5f2cb4ac8c67c40681055adf9c045a230876c94dd34f66e39eebc2212794c575"),
                   (FA_RUN / "checkpoints/best.pt",
                    "aabcbd0bde930e6654d5af0972220e0bfbbfb936977b3d6234e470389638b9ee")):
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        assert h == exp, f"checkpoint 哈希不匹配: {p}"
        print(f"  SHA256 OK: {p.parent.parent.name} = {h[:16]}…")

    l2i, i2l = build_label_mapping("data_raw/birdclef2024/train_metadata.csv", "primary_label")
    dev = "cuda"
    m0 = SpecAugModel(load_yaml_config(str(M0_RUN / "config_snapshot.yaml")), 182)
    m0.load_state_dict(torch.load(M0_RUN / "checkpoints/best.pt", map_location="cpu",
                                  weights_only=False)["model_state_dict"], strict=True)
    m0 = m0.to(dev).eval()
    fa = M0LNRFModel(load_yaml_config(str(FA_RUN / "config_snapshot.yaml")), 182)
    fa.load_state_dict(torch.load(FA_RUN / "checkpoints/best.pt", map_location="cpu",
                                  weights_only=False)["model_state_dict"], strict=True)
    fa = fa.to(dev).eval()
    print(f"  M0 参数 {sum(p.numel() for p in m0.parameters()):,} | "
          f"FA2 参数 {sum(p.numel() for p in fa.parameters()):,} | "
          f"FA2 μ/σ = {float(fa.lnrf.mu):.6f}/{float(fa.lnrf.sig):.6f}")

    df = pd.read_csv("data_raw/birdclef2024/train_metadata.csv")
    tr, va, _ = split_metadata(df, 0.8, 0.1, 0.1, 42)
    lab = dict(zip(va["filename"].astype(str), va["primary_label"].astype(str)))
    audio_dir = ROOT / "data_raw/birdclef2024/train_audio"

    # 预热（正式计时前）
    dummy = torch.randn(4, 160000, device=dev)
    for _ in range(5):
        with torch.no_grad():
            m0(dummy, None); fa(dummy, None)
    torch.cuda.synchronize()

    rows, per_window = [], []
    for sid, grp, fn, rule, visual, scene in SELECTED:
        wav, sr = torchaudio.load(str(audio_dir / fn))
        if wav.shape[0] > 1:
            wav = wav.mean(0, keepdim=True)
        if sr != SR:
            wav = torchaudio.functional.resample(wav, sr, SR)
        y = wav[0].numpy()
        wins, starts = make_windows(y)
        xb = torch.from_numpy(np.stack(wins)).float().to(dev)
        probs, dts = {}, {}
        for tag, model in (("M0", m0), ("FA2", fa)):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            with torch.no_grad():
                pr = torch.softmax(model(xb, None).float(), 1).cpu().numpy()
            torch.cuda.synchronize(); dts[tag] = (time.perf_counter() - t0) * 1000
            probs[tag] = pr
        agg = {t: probs[t].mean(0) for t in probs}
        rec = {"id": sid, "group": grp, "filename": fn, "true_label": lab[fn],
               "duration_s": len(y) / SR, "n_windows": len(wins),
               "selection_rule": rule, "visual_review": visual, "scene": scene,
               "M0_infer_ms": dts["M0"], "FA2_infer_ms": dts["FA2"]}
        for tag in ("M0", "FA2"):
            order = np.argsort(-agg[tag])[:5]
            rec[f"{tag}_top1"] = i2l[int(order[0])]
            rec[f"{tag}_top1_conf"] = float(agg[tag][order[0]])
            rec[f"{tag}_top5"] = [(i2l[int(i)], float(agg[tag][i])) for i in order]
            rec[f"{tag}_correct"] = bool(i2l[int(order[0])] == lab[fn])
            rec[f"{tag}_margin"] = float(agg[tag][order[0]] - agg[tag][order[1]])
            rec[f"{tag}_true_rank"] = int(np.where(order == l2i[lab[fn]])[0][0]) + 1 \
                if l2i[lab[fn]] in order else int(np.where(np.argsort(-agg[tag]) == l2i[lab[fn]])[0][0]) + 1
            rec[f"{tag}_true_prob"] = float(agg[tag][l2i[lab[fn]]])
        rec["agree"] = bool(rec["M0_top1"] == rec["FA2_top1"])
        for wi, (s0, pm, pff) in enumerate(zip(starts, probs["M0"], probs["FA2"])):
            per_window.append({"id": sid, "group": grp, "filename": fn, "window": wi,
                               "start_s": round(s0 / SR, 2), "end_s": round(s0 / SR + WIN_S, 2),
                               "M0_top1": i2l[int(pm.argmax())], "M0_conf": float(pm.max()),
                               "FA2_top1": i2l[int(pff.argmax())], "FA2_conf": float(pff.max())})
        rows.append(rec)

    out = ROOT / "outputs/v5_showcase"
    for d in ("selected_audio", "prediction_comparison", "summary"):
        (out / d).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(per_window).to_csv(out / "prediction_comparison/per_window.csv", index=False)

    jrows = []
    for r in rows:
        r2 = dict(r)
        r2["M0_top5"] = [{"label": a, "conf": b} for a, b in r["M0_top5"]]
        r2["FA2_top5"] = [{"label": a, "conf": b} for a, b in r["FA2_top5"]]
        jrows.append(r2)
    (out / "prediction_comparison/prediction_comparison.json").write_text(json.dumps(
        {"protocol": {"window_s": WIN_S, "hop_s": HOP_S, "sr": SR,
                      "aggregation": "mean of per-window softmax probabilities",
                      "preprocessing": "librosa/torchaudio resample to 32k, mono, same for both models",
                      "models": {"M0": "v5_m0_specaug (A' seed42)", "FA2": "v5_fa2_lnrf (seed42)"},
                      "timing": "CUDA synchronized, 5 warmup batches before measurement"},
         "results": jrows}, ensure_ascii=False, indent=2), encoding="utf-8")

    flat = [{"编号": r["id"], "组": r["group"], "音频文件名": r["filename"],
             "真实鸟种": r["true_label"], "场景": r["scene"], "时长(s)": round(r["duration_s"], 1),
             "M0预测": r["M0_top1"], "M0置信度": round(r["M0_top1_conf"], 4),
             "FA2预测": r["FA2_top1"], "FA2置信度": round(r["FA2_top1_conf"], 4),
             "M0正确": r["M0_correct"], "FA2正确": r["FA2_correct"], "预测一致": r["agree"],
             "M0耗时(ms)": round(r["M0_infer_ms"], 1), "FA2耗时(ms)": round(r["FA2_infer_ms"], 1),
             "窗口数": r["n_windows"]} for r in rows]
    pd.DataFrame(flat).to_csv(out / "prediction_comparison/prediction_comparison.csv",
                              index=False, encoding="utf-8-sig")
    pd.DataFrame([{"编号": s[0], "组": s[1], "音频文件名": s[2], "入选理由": s[3],
                   "人工复核": s[4], "场景标注": s[5]} for s in SELECTED]).to_csv(
        out / "selected_audio/selected_audio.csv", index=False, encoding="utf-8-sig")

    m0_ok = sum(r["M0_correct"] for r in rows); fa_ok = sum(r["FA2_correct"] for r in rows)
    agree = sum(r["agree"] for r in rows)
    print(f"\n  {len(rows)} 条完成 | M0 正确 {m0_ok}/12 | FA2 正确 {fa_ok}/12 | 一致 {agree}/12")
    print(f"  纯推理总耗时：M0 {sum(r['M0_infer_ms'] for r in rows):.0f} ms | "
          f"FA2 {sum(r['FA2_infer_ms'] for r in rows):.0f} ms")
    for r in rows:
        print(f"  {r['id']}[{r['group']}] true={r['true_label']:11s} "
              f"M0={r['M0_top1']:11s}({r['M0_top1_conf']:.3f}) "
              f"FA2={r['FA2_top1']:11s}({r['FA2_top1_conf']:.3f}) "
              f"{'O' if r['M0_correct'] else 'X'}/{'O' if r['FA2_correct'] else 'X'}")


if __name__ == "__main__":
    main()
