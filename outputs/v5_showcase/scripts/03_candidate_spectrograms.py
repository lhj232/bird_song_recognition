# -*- coding: utf-8 -*-
"""为每组候选生成 LogMel 频谱网格（与模型 frontend 参数一致），供人工复核。"""
import sys, os
from pathlib import Path
import numpy as np
import pandas as pd
import torch, torchaudio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SR, N_FFT, HOP, WIN, N_MELS, FMIN, FMAX = 32000, 1024, 320, 1024, 128, 0, 16000


def logmel(path):
    w, sr = torchaudio.load(str(path))
    if w.shape[0] > 1:
        w = w.mean(0, keepdim=True)
    if sr != SR:
        w = torchaudio.functional.resample(w, sr, SR)
    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=SR, n_fft=N_FFT, hop_length=HOP, win_length=WIN,
        n_mels=N_MELS, f_min=FMIN, f_max=FMAX)(w)
    db = torchaudio.transforms.AmplitudeToDB()(mel)[0].numpy()
    return db, w.shape[1] / SR


def main():
    ROOT = Path(r"D:\Projects\MambaBird"); os.chdir(ROOT)
    cand = pd.read_csv("outputs/v5_showcase/summary/candidates.csv")
    audio = ROOT / "data_raw/birdclef2024/train_audio"
    outdir = ROOT / "outputs/v5_showcase/reports/candidates"
    outdir.mkdir(parents=True, exist_ok=True)
    # 固定色标：以全局参考上限 0 dB、下限 -80 dB（相对各自峰值归一化）
    for g, sub in cand.groupby("group"):
        sub = sub.head(4)
        fig, axes = plt.subplots(2, 2, figsize=(16, 8))
        for ax, (_, r) in zip(axes.ravel(), sub.iterrows()):
            db, dur = logmel(audio / r.filename)
            im = ax.imshow(db, origin="lower", aspect="auto", cmap="magma",
                           vmin=db.max() - 80, vmax=db.max(), extent=[0, dur, 0, N_MELS])
            ax.set_title(f"{r.filename} | {r.primary_label} | {dur:.1f}s | "
                         f"centroid={r.centroid_hz:.0f}Hz pos={r.bird_position}", fontsize=9)
            ax.set_xlabel("time (s)"); ax.set_ylabel("mel bin (0-127)")
            plt.colorbar(im, ax=ax, fraction=0.03, pad=0.01, label="dB")
        for ax in axes.ravel()[len(sub):]:
            ax.axis("off")
        fig.suptitle(f"Group {g} — candidates (LogMel 128 mels, 32kHz, n_fft=1024, hop=320)", fontsize=12)
        plt.tight_layout()
        p = outdir / f"grid_{g}.png"
        fig.savefig(p, dpi=110); plt.close(fig)
        print(f"  {p.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
