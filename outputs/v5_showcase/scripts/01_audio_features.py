# -*- coding: utf-8 -*-
"""第一阶段：验证集 2445 条音频的声学特征统计（不使用模型预测）。"""
import json, sys, os, math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd


def features(args):
    path, filename = args
    import numpy as np, soundfile as sf, librosa
    rec = {"filename": filename}
    try:
        info = sf.info(str(path))
        rec.update(sample_rate=int(info.samplerate), channels=int(info.channels),
                   frames=int(info.frames), duration_s=float(info.duration))
        y, sr = sf.read(str(path), dtype="float32", always_2d=False)
        if getattr(y, "ndim", 1) > 1:
            y = y.mean(axis=1)
        if sr != 32000:
            y = librosa.resample(y, orig_sr=sr, target_sr=32000)
            sr = 32000
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
        return rec

    n = len(y)
    hop = int(0.02 * sr)
    win = int(0.04 * sr)
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop, win_length=win)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    total = S.sum() + 1e-12
    def band(lo, hi):
        m = (freqs >= lo) & (freqs < hi)
        return float(S[m].sum() / total)
    rec.update(band_low=band(0, 1000), band_mid=band(1000, 4000),
               band_high=band(4000, 10000), band_vhigh=band(10000, sr / 2 + 1))
    # 能量/静音
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=hop)[0]
    peak = float(np.abs(y).max() + 1e-12)
    rec.update(rms_db=float(20 * np.log10(rms.mean() + 1e-12)),
               rms_std=float(rms.std()), peak=float(peak),
               clip_ratio=float((np.abs(y) > 0.99).mean()),
               silence_ratio=float((rms < peak * 0.01).mean()))
    # 谱形
    cent = librosa.feature.spectral_centroid(S=S, sr=sr)[0]
    rec.update(centroid_hz=float(np.median(cent)),
               centroid_std=float(cent.std()),
               bandwidth_hz=float(np.median(librosa.feature.spectral_bandwidth(S=S, sr=sr)[0])),
               rolloff_hz=float(np.median(librosa.feature.spectral_rolloff(S=S, sr=sr, roll_percent=0.85)[0])),
               flatness=float(np.median(librosa.feature.spectral_flatness(S=S)[0])),
               zcr=float(librosa.feature.zero_crossing_rate(y, frame_length=1024, hop_length=hop)[0].mean()))
    # 通量
    Sn = S / (S.sum(axis=0, keepdims=True) + 1e-12)
    flux = np.sqrt(((np.diff(Sn, axis=1)) ** 2).sum(axis=0))
    rec.update(flux_mean=float(flux.mean()), flux_std=float(flux.std()))
    # 三段位置（2–10 kHz 目标带）
    mel = (freqs >= 2000) & (freqs <= 10000)
    e = S[mel].sum(axis=0)
    k = max(1, len(e) // 3)
    a, b, c = e[:k].sum(), e[k:2 * k].sum(), e[2 * k:].sum()
    s3 = a + b + c + 1e-12
    rec.update(thirds_low=float(a / s3), thirds_mid=float(b / s3), thirds_high=float(c / s3))
    rec["bird_position"] = ["head", "middle", "tail"][[a, b, c].index(max(a, b, c))]
    # 5s 窗活跃比例
    win_n = int(5.0 * sr)
    hop_n = int(2.5 * sr)
    if n >= win_n:
        starts = list(range(0, n - win_n + 1, hop_n))
        if starts[-1] != n - win_n:
            starts.append(n - win_n)
        seg_e = []
        for s0 in starts:
            seg = y[s0:s0 + win_n]
            Ss = np.abs(librosa.stft(seg, n_fft=2048, hop_length=hop, win_length=win)) ** 2
            seg_e.append(float(Ss[mel].sum()))
        seg_e = np.array(seg_e)
        rec["n_windows"] = len(starts)
        rec["seg5_active_ratio"] = float((seg_e > np.median(seg_e) * 1.2).mean())
        rec["seg5_energy_cv"] = float(seg_e.std() / (seg_e.mean() + 1e-12))
    else:
        rec["n_windows"] = 0
        rec["seg5_active_ratio"] = np.nan
        rec["seg5_energy_cv"] = np.nan
    # 周期性（2–10k 包络自相关）
    env = librosa.onset.onset_strength(S=librosa.power_to_db(S + 1e-12), sr=sr, hop_length=hop)
    env = env - env.mean()
    if env.std() > 1e-12 and len(env) > 20:
        ac = np.correlate(env, env, mode="full")[len(env) - 1:]
        ac = ac / (ac[0] + 1e-12)
        lag_lo = int(0.15 * sr / hop)
        lag_hi = min(len(ac) - 1, int(2.0 * sr / hop))
        rec["periodicity"] = float(np.max(ac[lag_lo:lag_hi])) if lag_hi > lag_lo else 0.0
    else:
        rec["periodicity"] = 0.0
    # 平均频谱显著峰个数
    mean_spec = S.mean(axis=1)
    mean_spec = mean_spec / (mean_spec.max() + 1e-12)
    pk = np.atleast_1d(librosa.util.peak_pick(mean_spec, pre_max=8, post_max=8,
                                              pre_avg=8, post_avg=8, delta=0.03, wait=6))
    if len(pk):
        pf = freqs[pk]
        keep = [pf[0]]
        for f in pf[1:]:
            if f - keep[-1] > 300:
                keep.append(f)
        rec["peak_count"] = len(keep)
    else:
        rec["peak_count"] = 0
    return rec


def main():
    ROOT = Path(r"D:\Projects\MambaBird")
    sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
    from mambabird.data.datasets.birdclef_dataset import split_metadata
    from mambabird.data.preprocessing.label_parser import build_label_mapping

    df = pd.read_csv("data_raw/birdclef2024/train_metadata.csv")
    tr, va, te = split_metadata(df, 0.8, 0.1, 0.1, 42)
    audio = Path("data_raw/birdclef2024/train_audio")
    tasks = [(audio / str(f), str(f)) for f in va["filename"]]
    print(f"验证集 {len(tasks)} 条，开始提取特征…", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for i, r in enumerate(ex.map(features, tasks, chunksize=8)):
            rows.append(r)
            if (i + 1) % 400 == 0:
                print(f"  {i+1}/{len(tasks)}", flush=True)
    feat = pd.DataFrame(rows)
    feat["primary_label"] = va["primary_label"].astype(str).values
    feat["filename_full"] = va["filename"].astype(str).values
    # 训练集类别计数
    l2i, _ = build_label_mapping("data_raw/birdclef2024/train_metadata.csv", "primary_label")
    cnt = pd.Series([l2i[str(x)] for x in tr["primary_label"]]).value_counts()
    feat["train_count"] = [int(cnt.get(l2i[str(l)], 0)) for l in feat["primary_label"]]
    out = ROOT / "outputs/v5_showcase/summary"
    out.mkdir(parents=True, exist_ok=True)
    feat.to_csv(out / "audio_features.csv", index=False)
    print(f"\n已保存 {out/'audio_features.csv'}  ({len(feat)} 行 × {len(feat.columns)} 列)")
    print(f"解码失败: {int(feat.get('error', pd.Series([None]*len(feat))).notna().sum())}")
    num = feat.select_dtypes(include=[np.number])
    print("\n数值特征摘要（中位数 / 5% / 95%）：")
    for c in ["duration_s", "sample_rate", "rms_db", "peak", "silence_ratio", "centroid_hz",
              "flatness", "flux_std", "band_low", "band_high", "periodicity", "peak_count",
              "seg5_active_ratio", "thirds_high", "train_count"]:
        if c in num:
            q = num[c].quantile([0.05, 0.5, 0.95]).values
            print(f"  {c:18s} {q[0]:10.3f} {q[1]:10.3f} {q[2]:10.3f}")
    print("\nbird_position 分布:", feat["bird_position"].value_counts().to_dict())
    print("时长>6s 且 sr>=16k 且 train_count>=20:",
          int(((feat.duration_s > 6) & (feat.sample_rate >= 16000) & (feat.train_count >= 20)).sum()))


if __name__ == "__main__":
    main()


