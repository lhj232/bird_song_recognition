# -*- coding: utf-8 -*-
"""错误案例音频抽查：对最多 30 条代表性样本计算真实声学特征（不推断录音环境）。"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import librosa
import soundfile as sf

ROOT = Path(r"D:\Projects\MambaBird")
OUT = ROOT / "outputs" / "v6_fa2_diagnostics"
AUDIO = ROOT / "data_raw" / "birdclef2024" / "train_audio"


def features(p: Path) -> dict:
    y, sr = sf.read(str(p), always_2d=False)
    if y.ndim > 1:
        y = y.mean(1)
    y = y.astype(np.float32)
    dur = len(y) / sr
    peak = float(np.abs(y).max()) or 1e-9
    rms = float(np.sqrt((y ** 2).mean())) + 1e-12
    # 静音比例（20ms 帧，低于峰值 -50 dB）
    fl, hop = int(0.02 * sr), int(0.01 * sr)
    n = max(1, 1 + (len(y) - fl) // hop)
    idx = np.arange(fl)[None, :] + hop * np.arange(n)[:, None]
    frames = y[idx]
    fr_rms = np.sqrt((frames ** 2).mean(1)) + 1e-12
    silence = float((fr_rms < peak * 10 ** (-50 / 20)).mean())
    y16 = librosa.resample(y, orig_sr=sr, target_sr=16000) if sr != 16000 else y
    cent = librosa.feature.spectral_centroid(y=y16, sr=16000)[0]
    flat = librosa.feature.spectral_flatness(y=y16)[0]
    onsets = librosa.onset.onset_detect(y=y16, sr=16000, units="time")
    # 频带能量占比
    S = np.abs(librosa.stft(y16, n_fft=1024, hop_length=256)) ** 2
    f = librosa.fft_frequencies(sr=16000, n_fft=1024)
    tot = S.sum() + 1e-12
    b1 = float(S[(f >= 0) & (f < 2000)].sum() / tot)
    b2 = float(S[(f >= 2000) & (f < 8000)].sum() / tot)
    b3 = float(S[(f >= 8000)].sum() / tot)
    # 多源代理：每帧谱峰数 ≥3 的帧比例
    frames_multi = 0
    Sm = np.abs(librosa.stft(y16, n_fft=1024, hop_length=256))
    for t in range(Sm.shape[1]):
        col = Sm[:, t]
        if col.max() <= 0:
            continue
        loc = librosa.util.peak_pick(col, pre_max=6, post_max=6, pre_avg=6, post_avg=6,
                                     delta=0.25 * col.max(), wait=4)
        if len(loc) >= 3:
            frames_multi += 1
    multi_ratio = frames_multi / max(1, Sm.shape[1])
    return {"duration_s": round(dur, 3), "rms_dbfs": round(20 * np.log10(rms), 2),
            "peak_dbfs": round(20 * np.log10(peak), 2), "silence_ratio": round(silence, 4),
            "centroid_hz": round(float(np.mean(cent)), 1), "flatness": round(float(np.mean(flat)), 5),
            "onset_count": int(len(onsets)), "band_0_2k": round(b1, 3), "band_2_8k": round(b2, 3),
            "band_8_16k": round(b3, 3), "multi_peak_frame_ratio": round(multi_ratio, 3)}


def main():
    samp = pd.read_csv(OUT / "sample_error_analysis.csv")
    sel = []
    for g, n in (("D", 10), ("B", 8), ("A", 7), ("C", 5)):
        sel.append(samp[samp.group == g].sort_values("fa2_conf", ascending=False).head(n))
    sub = pd.concat(sel).drop_duplicates("filename").head(30)
    rows = []
    for i, r in enumerate(sub.itertuples(), 1):
        p = AUDIO / r.filename
        rec = {"idx": i, "filename": r.filename, "group": r.group,
               "label_idx": r.label_idx, "scientific": r.scientific_name,
               "m0_top1": r.m0_top1, "fa2_top1": r.fa2_top1,
               "m0_conf": r.m0_conf, "fa2_conf": r.fa2_conf,
               "fa2_windows_agree": r.windows_agree_fa2}
        if p.is_file():
            try:
                rec.update(features(p))
            except Exception as e:  # noqa: BLE001
                rec["audio_error"] = f"{type(e).__name__}: {e}"
        rec["needs_human_review"] = True
        rec["interpretation_limit"] = "自动特征只能描述录音电平/频带/事件密度，不能据此断定鸟种或混音来源"
        rows.append(rec)
        print(f"  [{i:2d}] {r.filename:28s} {r.group} dur={rec.get('duration_s')}s "
              f"rms={rec.get('rms_dbfs')}dB 静音={rec.get('silence_ratio')} 事件={rec.get('onset_count')} "
              f"多峰帧={rec.get('multi_peak_frame_ratio')}")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "error_case_audio_check.csv", index=False, encoding="utf-8-sig")
    print(f"\n写入 {OUT/'error_case_audio_check.csv'}（{len(df)} 条，全部标记需人工复核）")


if __name__ == "__main__":
    main()
