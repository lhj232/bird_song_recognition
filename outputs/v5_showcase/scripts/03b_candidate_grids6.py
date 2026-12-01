# -*- coding: utf-8 -*-
"""补充：为 A/C/F 组生成 6 个候选的频谱网格（便于选出合适的展示样本）。"""
import sys, os
from pathlib import Path
import numpy as np, pandas as pd, torch, torchaudio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SR, N_FFT, HOP, WIN, N_MELS = 32000, 1024, 320, 1024, 128


def logmel(path):
    w, sr = torchaudio.load(str(path))
    if w.shape[0] > 1:
        w = w.mean(0, keepdim=True)
    if sr != SR:
        w = torchaudio.functional.resample(w, sr, SR)
    mel = torchaudio.transforms.MelSpectrogram(sample_rate=SR, n_fft=N_FFT, hop_length=HOP,
                                               win_length=WIN, n_mels=N_MELS, f_min=0, f_max=16000)(w)
    return torchaudio.transforms.AmplitudeToDB()(mel)[0].numpy(), w.shape[1] / SR


def main():
    ROOT = Path(r"D:\Projects\MambaBird"); os.chdir(ROOT)
    cand = pd.read_csv("outputs/v5_showcase/summary/candidates.csv")
    audio = ROOT / "data_raw/birdclef2024/train_audio"
    outdir = ROOT / "outputs/v5_showcase/reports/candidates"
    for g in ("A", "C", "F"):
        sub = cand[cand.group == g].head(6)
        fig, axes = plt.subplots(3, 2, figsize=(16, 12))
        for ax, (_, r) in zip(axes.ravel(), sub.iterrows()):
            db, dur = logmel(audio / r.filename)
            im = ax.imshow(db, origin="lower", aspect="auto", cmap="magma",
                           vmin=db.max() - 80, vmax=db.max(), extent=[0, dur, 0, N_MELS])
            ax.set_title(f"{r.filename} | {r.primary_label} | {dur:.1f}s | "
                         f"cent={r.centroid_hz:.0f}Hz pos={r.bird_position} thr_high={r.thirds_high:.2f}",
                         fontsize=9)
            ax.set_xlabel("time (s)"); ax.set_ylabel("mel bin")
            plt.colorbar(im, ax=ax, fraction=0.03, pad=0.01)
        fig.suptitle(f"Group {g} — top 6 candidates", fontsize=12)
        plt.tight_layout()
        fig.savefig(outdir / f"grid6_{g}.png", dpi=100); plt.close(fig)
        print(f"  grid6_{g}.png")


if __name__ == "__main__":
    main()
