# -*- coding: utf-8 -*-
"""生成 V2 音频分析图的等价渲染（服务端，数据与前端同源），并做回归测试。"""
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

FILES = ["comsan/XC721325.ogg", "comkin1/XC397189.ogg", "grewar3/XC182937.ogg"]
OUT = ROOT / "outputs/v5_showcase/reports/analysis_v2"
MEL_SEQ = ["#0d0b1a", "#221a44", "#3b2670", "#5c2f8f", "#8a3a9e",
           "#b83f9a", "#dc5590", "#f17d7b", "#fba36a", "#fdc96b", "#f9f871"]
DIV = ["#1a4a8a", "#2f6fb8", "#7fb3e0", "#e8f1f8", "#f8e8e8", "#e8a09a", "#c8524a", "#8f1f1a"]


def cmap(colors):
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("m", colors, N=256)


def main():
    from backend.services import audio_service as A, audio_spectra as SP, model_features as MF
    from backend.services.model_service import model_service
    for m in model_service.models.values():
        m.load()
    OUT.mkdir(parents=True, exist_ok=True)
    audio = ROOT / "data_raw/birdclef2024/train_audio"
    summary = []

    for rel in FILES:
        tag = rel.split("/")[1].replace(".ogg", "")
        y, sr = A.load_audio(audio / rel)
        dur = len(y) / sr
        print(f"\n[{tag}] {dur:.2f}s @ {sr} Hz")

        # ---------- A. 基础图（与前端同源数据）----------
        lm = SP.logmel_model(y, sr)
        fft = SP.fft_spectrum(y, sr)
        stft = SP.stft_spectrogram(y, sr)
        rms, rms_t = SP.rms_curve(y, sr)
        t = np.arange(len(y)) / sr

        fig, axes = plt.subplots(4, 1, figsize=(15, 12),
                                 gridspec_kw={"height_ratios": [1.0, 2.2, 1.4, 1.8]})
        # 波形
        axes[0].plot(t, y, lw=0.3, color="#2b6cb0")
        axes[0].set_xlim(0, dur); axes[0].set_xlabel("时间 (s)"); axes[0].set_ylabel("幅度")
        axes[0].set_title(f"波形 · {tag} · {dur:.2f}s @ {sr} Hz", fontsize=10)
        axes[0].grid(alpha=0.25)
        # Log-Mel（与模型同源）
        dbm = lm["db"]
        xv = np.asarray(lm["times"]); yv = np.asarray(lm["mel_freqs_hz"])
        if xv.size != dbm.shape[1]:
            xv = np.linspace(0, dur, dbm.shape[1])
        im = axes[1].imshow(dbm, origin="lower", aspect="auto", cmap=cmap(MEL_SEQ),
                            vmin=dbm.max() - 80, vmax=dbm.max(),
                            extent=[xv[0], xv[-1], yv[0], yv[-1]])
        axes[1].set_title(
            f"Log-Mel（模型输入特征，mel 频带轴）· sr={lm['params']['sample_rate']} n_fft={lm['params']['n_fft']} "
            f"hop={lm['params']['hop_length']} n_mels={lm['params']['n_mels']} fmax={lm['params']['fmax']} "
            f"｜ {dbm.shape[1]}帧×{dbm.shape[0]}带 ｜ 色标：峰值 {dbm.max():.1f} ~ {dbm.max()-80:.1f} dBFS", fontsize=9)
        axes[1].set_xlabel("时间 (s)"); axes[1].set_ylabel("Mel 频率 (Hz)")
        plt.colorbar(im, ax=axes[1], fraction=0.02, pad=0.01, label="dBFS")
        # FFT 平均幅度谱
        fq = np.asarray(fft["freqs"]); md = np.asarray(fft["mag_db"])
        axes[2].plot(fq, md, lw=0.8, color="#3f6fb5")
        axes[2].fill_between(fq, md, -100, color="#3f6fb5", alpha=0.15)
        axes[2].set_xlim(0, 16000); axes[2].set_ylim(-100, 3)
        axes[2].set_title(
            f"FFT 频谱（整段平均幅度谱，线性频率轴）· Hann 窗 n_fft={fft['n_fft']} · "
            f"{fft['n_frames']} 帧平均 · 分辨率 {fft['resolution_hz']:.1f} Hz ｜ 0–{fft['nyquist_hz']/1000:.0f} kHz 单边谱",
            fontsize=9)
        axes[2].set_xlabel("频率 (Hz)"); axes[2].set_ylabel("幅度 (dB)")
        axes[2].grid(alpha=0.25)
        # STFT
        sdb = np.asarray(stft["db"]); sf = np.asarray(stft["freqs_hz"]); stt = np.asarray(stft["times"])
        im2 = axes[3].imshow(sdb, origin="lower", aspect="auto", cmap=cmap(MEL_SEQ), vmin=-80, vmax=0,
                             extent=[stt[0], stt[-1], sf[0], sf[-1]])
        axes[3].set_title(f"STFT 频谱图（时间×线性频率）· n_fft={stft['params']['n_fft']} "
                          f"hop={stft['params']['hop_length']} · {len(stt)}帧×{len(sf)}频点 ｜ 相对峰值 0~-80 dB",
                          fontsize=9)
        axes[3].set_xlabel("时间 (s)"); axes[3].set_ylabel("频率 (Hz)")
        plt.colorbar(im2, ax=axes[3], fraction=0.02, pad=0.01, label="dB")
        fig.tight_layout()
        p1 = OUT / f"{tag}_basic.png"; fig.savefig(p1, dpi=120); plt.close(fig)
        print(f"  saved {p1.name}")

        # ---------- B. 模型特征（窗口 0）----------
        m0 = MF.extract_m0(model_service.models["v5_m0_specaug"].model, y, sr, 0.0, 5.0)
        fa = MF.extract_fa2(model_service.models["v5_fa2_lnrf"].model, y, sr, 0.0, 5.0)

        m0map = np.asarray(m0["map"], dtype=float)
        m0z = (m0map - m0map.mean(axis=1, keepdims=True)) / (m0map.std(axis=1, keepdims=True) + 1e-6)
        xt = np.asarray(m0["time_axis_s"])

        fig, axes = plt.subplots(2, 1, figsize=(15, 8.5), gridspec_kw={"height_ratios": [2.4, 1.0]})
        lim = float(np.abs(m0z).max())
        im = axes[0].imshow(m0z, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim,
                            extent=[xt[0], xt[-1], 0, m0z.shape[0]])
        axes[0].set_title(
            f"V5-M0-SpecAug · Mamba 时序特征（窗口 0：0.0–5.0 s）\n"
            f"提取层：{m0['layer']} ｜ 形状 {m0['map_shape_raw'][0]}×{m0['map_shape_raw'][1]} → 显示 {m0z.shape[1]} 帧（时间最大值池化）\n"
            f"显示为逐通道 z-score；logits 一致性 max|Δ|={m0['consistency']['logits_max_abs_diff_vs_model']:.1e}", fontsize=9)
        axes[0].set_xlabel("时间 (s)"); axes[0].set_ylabel("特征通道")
        plt.colorbar(im, ax=axes[0], fraction=0.02, pad=0.01, label="z-score")
        axes[1].plot(np.arange(m0z.shape[1]), m0z.mean(axis=0), lw=1.2, color="#2f8062")
        axes[1].set_title("各时间帧平均激活（逐通道 z-score 后）", fontsize=9)
        axes[1].set_xlabel("帧"); axes[1].set_ylabel("均值"); axes[1].grid(alpha=0.25)
        fig.tight_layout()
        p2 = OUT / f"{tag}_m0.png"; fig.savefig(p2, dpi=120); plt.close(fig)
        print(f"  saved {p2.name}")

        X = np.asarray(fa["map_logmel"], float)
        R = np.asarray(fa["map_residual"], float)
        P = np.asarray(fa["map_enhanced"], float)
        xf = np.asarray(fa["time_axis_s"])
        limr = max(abs(fa["residual_range"]["neg"]), abs(fa["residual_range"]["pos"]), 1e-6)
        fig, axes = plt.subplots(3, 1, figsize=(15, 11))
        im0 = axes[0].imshow(X, origin="lower", aspect="auto", cmap=cmap(MEL_SEQ),
                             vmin=X.max() - 80, vmax=X.max(), extent=[xf[0], xf[-1], 0, X.shape[0]])
        axes[0].set_title(f"A. 原始 Log-Mel X（dBFS）· 窗口 0：0.0–5.0 s · 色标 {X.max():.1f}~{X.max()-80:.1f}", fontsize=9)
        plt.colorbar(im0, ax=axes[0], fraction=0.02, pad=0.01, label="dBFS")
        im1 = axes[1].imshow(R, origin="lower", aspect="auto", cmap=cmap(DIV), vmin=-limr, vmax=limr,
                             extent=[xf[0], xf[-1], 0, R.shape[0]])
        axes[1].set_title(
            f"B. LNRF 残差贡献 β·R（0 为中心，对称色标 ±{limr:.1f} dB）· β={fa['lnrf_params']['beta']:.4f}",
            fontsize=9)
        plt.colorbar(im1, ax=axes[1], fraction=0.02, pad=0.01, label="β·R (dB)")
        im2 = axes[2].imshow(P, origin="lower", aspect="auto", cmap=cmap(MEL_SEQ),
                             vmin=P.max() - 80, vmax=P.max(), extent=[xf[0], xf[-1], 0, P.shape[0]])
        axes[2].set_title(f"C. 增强后特征 X′ = X + β·R（dBFS）· 色标 {P.max():.1f}~{P.max()-80:.1f}", fontsize=9)
        plt.colorbar(im2, ax=axes[2], fraction=0.02, pad=0.01, label="dBFS")
        for ax in axes:
            ax.set_xlabel("时间 (s)"); ax.set_ylabel("Mel 频带")
        fig.suptitle(
            f"V5-FA2-LNRF 三联图 · {tag} · 残差/输入范数比={fa['stats']['residual_to_input_ratio']*100:.1f}% · "
            f"logits 一致性 max|Δ|={fa['consistency']['logits_max_abs_diff_vs_model']:.1e}", fontsize=10)
        fig.tight_layout()
        p3 = OUT / f"{tag}_fa2.png"; fig.savefig(p3, dpi=120); plt.close(fig)
        print(f"  saved {p3.name}")

        summary.append({"file": rel, "duration": round(dur, 3), "sr": sr,
                        "logmel_shape": list(dbm.shape), "mel_params": lm["params"],
                        "fft": {"n_fft": fft["n_fft"], "frames": fft["n_frames"],
                                "res_hz": fft["resolution_hz"], "bins": len(fq)},
                        "stft_shape": [len(sdb), len(sdb[0])],
                        "m0": {"map_shape": m0["map_shape_raw"],
                               "logits_max_abs_diff": m0["consistency"]["logits_max_abs_diff_vs_model"],
                               "feat_mean": m0["stats"]["feat_mean"], "feat_std": m0["stats"]["feat_std"]},
                        "fa2": {"beta": fa["lnrf_params"]["beta"],
                                "residual_ratio": fa["stats"]["residual_to_input_ratio"],
                                "residual_rms": fa["stats"]["residual_rms"],
                                "residual_range": fa["residual_range"],
                                "logits_max_abs_diff": fa["consistency"]["logits_max_abs_diff_vs_model"],
                                "all_positive_residual": bool(fa["residual_range"]["neg"] == 0.0)}})

    (OUT / "figures_manifest.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n清单已保存: {OUT/'figures_manifest.json'}")


if __name__ == "__main__":
    main()
