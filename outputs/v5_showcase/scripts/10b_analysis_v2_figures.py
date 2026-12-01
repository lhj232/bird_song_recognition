# -*- coding: utf-8 -*-
"""生成 V2 音频分析图（服务端等价渲染，数据与前端同源）+ 数值校验。"""
import sys, os, json
from pathlib import Path
import numpy as np

ROOT = Path(r"D:\Projects\MambaBird")
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "web_app"))
os.chdir(ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
from matplotlib.colors import LinearSegmentedColormap

MEL_SEQ = ["#0d0b1a", "#221a44", "#3b2670", "#5c2f8f", "#8a3a9e",
           "#b83f9a", "#dc5590", "#f17d7b", "#fba36a", "#fdc96b", "#f9f871"]
DIV = ["#1a4a8a", "#2f6fb8", "#7fb3e0", "#e8f1f8", "#f8e8e8", "#e8a09a", "#c8524a", "#8f1f1a"]
CM_SEQ = LinearSegmentedColormap.from_list("m", MEL_SEQ, N=256)
CM_DIV = LinearSegmentedColormap.from_list("d", DIV, N=256)

# 文件 → 包含目标鸣叫的窗口序号（5 s 窗 / 2.5 s 步长，与识别服务一致）
FILES = [
    ("comsan/XC721325.ogg", 5, "12.5–13.5 s 处单次鸣叫"),
    ("comkin1/XC397189.ogg", 0, "0.5–1.2 s 处首个短促高频脉冲"),
    ("grewar3/XC182937.ogg", 38, "约 95–97 s 处稀疏哨音"),
]
OUT = ROOT / "outputs/v5_showcase/reports/analysis_v2"
WIN_S, HOP_S = 5.0, 2.5


def main():
    from backend.services import audio_service as A, audio_spectra as SP, model_features as MF
    from backend.services.model_service import model_service
    for m in model_service.models.values():
        m.load()
    OUT.mkdir(parents=True, exist_ok=True)
    audio = ROOT / "data_raw/birdclef2024/train_audio"
    summary = []

    for rel, wid, desc in FILES:
        tag = rel.split("/")[1].replace(".ogg", "")
        y, sr = A.load_audio(audio / rel)
        dur = len(y) / sr
        wstart = wid * HOP_S
        print(f"\n[{tag}] {dur:.2f}s @ {sr} Hz | 窗口 {wid}: {wstart:.1f}–{wstart + WIN_S:.1f}s")

        # ---------------- 基础图 ----------------
        lm = SP.logmel_model(y, sr)
        fft = SP.fft_spectrum(y, sr)
        stft = SP.stft_spectrogram(y, sr)
        dbm = np.asarray(lm["db"])
        t = np.arange(len(y)) / sr

        fig, axes = plt.subplots(4, 1, figsize=(15, 12),
                                 gridspec_kw={"height_ratios": [1.0, 2.2, 1.4, 1.8]})
        axes[0].plot(t, y, lw=0.3, color="#2b6cb0")
        axes[0].set_xlim(0, dur); axes[0].set_xlabel("时间 (s)"); axes[0].set_ylabel("幅度")
        axes[0].set_title(f"波形 · {tag} · {dur:.2f}s @ {sr} Hz ｜ 绿框=模型窗口 {wid}（{wstart:.1f}–{wstart+WIN_S:.1f}s）", fontsize=10)
        axes[0].grid(alpha=0.25)
        axes[0].axvspan(wstart, min(dur, wstart + WIN_S), color="#2fbb6b", alpha=0.16)

        xv = np.asarray(lm["times"]); yv = np.asarray(lm["mel_freqs_hz"])
        if xv.size != dbm.shape[1]:
            xv = np.linspace(0, dur, dbm.shape[1])
        im = axes[1].imshow(dbm, origin="lower", aspect="auto", cmap=CM_SEQ,
                            vmin=dbm.max() - 80, vmax=dbm.max(),
                            extent=[xv[0], xv[-1], yv[0], yv[-1]])
        axes[1].axvspan(wstart, min(dur, wstart + WIN_S), fill=False, ec="#39ff14", lw=1.2, ls="--")
        axes[1].set_title(
            "Log-Mel（模型输入特征，Mel 频带轴）· "
            f"sr={lm['params']['sample_rate']} n_fft={lm['params']['n_fft']} "
            f"win={lm['params']['win_length']} hop={lm['params']['hop_length']} "
            f"n_mels={lm['params']['n_mels']} fmax={lm['params']['fmax']} ｜ "
            f"{dbm.shape[1]} 帧 × {dbm.shape[0]} 带 ｜ 色标：峰值 {dbm.max():.1f} ~ {dbm.max()-80:.1f} dBFS",
            fontsize=9)
        axes[1].set_xlabel("时间 (s)"); axes[1].set_ylabel("Mel 频率 (Hz)")
        plt.colorbar(im, ax=axes[1], fraction=0.02, pad=0.01, label="dBFS")

        fq = np.asarray(fft["freqs"]); md = np.asarray(fft["mag_db"])
        axes[2].plot(fq, md, lw=0.8, color="#3f6fb5")
        axes[2].fill_between(fq, md, -100, color="#3f6fb5", alpha=0.15)
        axes[2].set_xlim(0, 16000); axes[2].set_ylim(-100, 3)
        axes[2].set_title(
            f"FFT 频谱（整段平均幅度谱，线性频率轴）· Hann 窗 n_fft={fft['n_fft']} · "
            f"{fft['n_frames']} 帧平均 · 分辨率 {fft['resolution_hz']:.1f} Hz ｜ 0–{fft['nyquist_hz']/1000:.0f} kHz 单边谱",
            fontsize=9)
        axes[2].set_xlabel("频率 (Hz)"); axes[2].set_ylabel("幅度 (dB)"); axes[2].grid(alpha=0.25)

        sdb = np.asarray(stft["db"]); sf = np.asarray(stft["freqs_hz"]); stt = np.asarray(stft["times"])
        im2 = axes[3].imshow(sdb, origin="lower", aspect="auto", cmap=CM_SEQ, vmin=-80, vmax=0,
                             extent=[stt[0], stt[-1], sf[0], sf[-1]])
        axes[3].axvspan(wstart, min(dur, wstart + WIN_S), fill=False, ec="#39ff14", lw=1.2, ls="--")
        axes[3].set_title(
            f"STFT 频谱图（时间 × 线性频率）· n_fft={stft['params']['n_fft']} "
            f"hop={stft['params']['hop_length']} Hann 窗 ｜ 相对峰值 0 ~ −80 dB", fontsize=9)
        axes[3].set_xlabel("时间 (s)"); axes[3].set_ylabel("频率 (Hz)")
        plt.colorbar(im2, ax=axes[3], fraction=0.02, pad=0.01, label="dB")
        fig.tight_layout()
        fig.savefig(OUT / f"{tag}_basic.png", dpi=120); plt.close(fig)
        print(f"  saved {tag}_basic.png")

        # ---------------- M0 ----------------
        m0 = MF.extract_m0(model_service.models["v5_m0_specaug"].model, y, sr, wstart, WIN_S)
        m0map = np.asarray(m0["map"], float)
        m0z = (m0map - m0map.mean(axis=1, keepdims=True)) / (m0map.std(axis=1, keepdims=True) + 1e-6)
        xt = np.asarray(m0["time_axis_s"])
        fig, axes = plt.subplots(2, 1, figsize=(15, 8.5), gridspec_kw={"height_ratios": [2.4, 1.0]})
        lim = float(np.abs(m0z).max())
        im = axes[0].imshow(m0z, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim,
                            extent=[xt[0], xt[-1], 0, m0z.shape[0]])
        axes[0].set_title(
            f"V5-M0-SpecAug · Mamba 时序特征（窗口 {wid}：{wstart:.1f}–{wstart+WIN_S:.1f} s，{desc}）\n"
            f"提取层：{m0['layer']}（pooled 之前）｜ 原始 {m0['map_shape_raw'][0]}×{m0['map_shape_raw'][1]}"
            f" → 显示 {m0z.shape[1]} 帧（时间最大值池化，步长 {m0['col_stride']}）\n"
            f"显示为逐通道 z-score（原值不变）｜ logits 一致性 max|Δ|={m0['consistency']['logits_max_abs_diff_vs_model']:.1e}",
            fontsize=9)
        axes[0].set_xlabel("时间 (s)"); axes[0].set_ylabel("特征通道")
        plt.colorbar(im, ax=axes[0], fraction=0.02, pad=0.01, label="z-score")
        axes[1].plot(np.arange(m0z.shape[1]), m0z.mean(axis=0), lw=1.2, color="#2f8062")
        axes[1].set_title("各时间帧平均激活（逐通道 z-score 后）", fontsize=9)
        axes[1].set_xlabel("帧"); axes[1].set_ylabel("均值"); axes[1].grid(alpha=0.25)
        fig.tight_layout(); fig.savefig(OUT / f"{tag}_m0.png", dpi=120); plt.close(fig)
        print(f"  saved {tag}_m0.png")

        # ---------------- FA2 ----------------
        fa = MF.extract_fa2(model_service.models["v5_fa2_lnrf"].model, y, sr, wstart, WIN_S)
        X = np.asarray(fa["map_logmel"], float)
        R = np.asarray(fa["map_residual"], float)
        P = np.asarray(fa["map_enhanced"], float)
        xf = np.asarray(fa["time_axis_s"])
        neg, pos = fa["residual_range"]["neg"], fa["residual_range"]["pos"]
        limr = max(abs(neg), abs(pos), 1e-6)
        note = "（本窗口残差全为正，故色彩偏单侧）" if neg == 0.0 else "（正负双向）"
        fig, axes = plt.subplots(3, 1, figsize=(15, 11))
        im0 = axes[0].imshow(X, origin="lower", aspect="auto", cmap=CM_SEQ,
                             vmin=X.max() - 80, vmax=X.max(), extent=[xf[0], xf[-1], 0, X.shape[0]])
        axes[0].set_title(f"A. 原始 Log-Mel X（dBFS）· 窗口 {wid}：{wstart:.1f}–{wstart+WIN_S:.1f} s "
                          f"（{desc}）· 色标 {X.max():.1f} ~ {X.max()-80:.1f}", fontsize=9)
        plt.colorbar(im0, ax=axes[0], fraction=0.02, pad=0.01, label="dBFS")
        im1 = axes[1].imshow(R, origin="lower", aspect="auto", cmap=CM_DIV, vmin=-limr, vmax=limr,
                             extent=[xf[0], xf[-1], 0, R.shape[0]])
        axes[1].set_title(
            f"B. LNRF 残差贡献 β·R（0 为中心，对称色标 ±{limr:.2f} dB，三张图共用同一范围）· "
            f"β={fa['lnrf_params']['beta']:.4f} ｜ 实测 min={R.min():.2f} max={R.max():.2f} {note}", fontsize=9)
        plt.colorbar(im1, ax=axes[1], fraction=0.02, pad=0.01, label="β·R (dB)")
        im2 = axes[2].imshow(P, origin="lower", aspect="auto", cmap=CM_SEQ,
                             vmin=P.max() - 80, vmax=P.max(), extent=[xf[0], xf[-1], 0, P.shape[0]])
        axes[2].set_title(f"C. 增强后特征 X′ = X + β·R（dBFS）· 色标 {P.max():.1f} ~ {P.max()-80:.1f}", fontsize=9)
        plt.colorbar(im2, ax=axes[2], fraction=0.02, pad=0.01, label="dBFS")
        for ax in axes:
            ax.set_xlabel("时间 (s)"); ax.set_ylabel("Mel 频带")
        fig.suptitle(
            f"V5-FA2-LNRF 三联图 · {tag} · 残差/输入范数比 = {fa['stats']['residual_to_input_ratio']*100:.1f}%"
            f" ｜ 残差 RMS = {fa['stats']['residual_rms']:.2f} dB"
            f" ｜ logits 一致性 max|Δ| = {fa['consistency']['logits_max_abs_diff_vs_model']:.1e}",
            fontsize=10)
        fig.tight_layout(); fig.savefig(OUT / f"{tag}_fa2.png", dpi=120); plt.close(fig)
        print(f"  saved {tag}_fa2.png")

        summary.append({
            "file": rel, "duration": round(dur, 3), "sr": sr,
            "window": {"index": wid, "start_s": wstart, "end_s": wstart + WIN_S, "contains": desc},
            "logmel": {"shape": list(dbm.shape), "params": lm["params"], "params_source": lm["params_source"],
                       "db_max": float(dbm.max())},
            "fft": {"n_fft": fft["n_fft"], "frames": fft["n_frames"], "resolution_hz": fft["resolution_hz"],
                    "bins": len(fq), "window": fft["window"]},
            "stft": {"shape": [len(sdb), len(sdb[0])], "n_fft": stft["params"]["n_fft"],
                     "hop": stft["params"]["hop_length"]},
            "m0": {"layer": m0["layer"], "map_shape": m0["map_shape_raw"],
                   "logits_max_abs_diff": m0["consistency"]["logits_max_abs_diff_vs_model"],
                   "feat_mean": m0["stats"]["feat_mean"], "feat_std": m0["stats"]["feat_std"]},
            "fa2": {"layer": fa["layer"], "beta": fa["lnrf_params"]["beta"],
                    "mu": fa["lnrf_params"]["mu"], "sigma": fa["lnrf_params"]["sigma"],
                    "residual_ratio": fa["stats"]["residual_to_input_ratio"],
                    "residual_rms": fa["stats"]["residual_rms"],
                    "residual_min": float(R.min()), "residual_max": float(R.max()),
                    "residual_all_positive": bool(neg == 0.0),
                    "logits_max_abs_diff": fa["consistency"]["logits_max_abs_diff_vs_model"]},
        })

    (OUT / "figures_manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n清单: {OUT/'figures_manifest.json'}")


if __name__ == "__main__":
    main()
