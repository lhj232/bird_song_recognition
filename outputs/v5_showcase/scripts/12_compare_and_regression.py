# -*- coding: utf-8 -*-
"""改进前后对比图（旧 22050/2048/512 管线 vs 新模型同源管线）+ 预测回归测试。"""
import sys, os, json, hashlib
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
CM = LinearSegmentedColormap.from_list("m", MEL_SEQ, N=256)
OUT = ROOT / "outputs/v5_showcase/reports/analysis_v2"
FILE = "comsan/XC721325.ogg"


def old_pipeline(y, sr):
    """复刻改动前的分析管线：22050 Hz / n_fft=2048 / hop=512 / power_to_db(ref=max)。"""
    import librosa
    y2 = librosa.resample(y, orig_sr=sr, target_sr=22050)
    mel = librosa.feature.melspectrogram(y=y2, sr=22050, n_fft=2048, hop_length=512,
                                         n_mels=128, power=2.0)
    db = librosa.power_to_db(mel, ref=np.max)
    return db, librosa.frames_to_time(np.arange(db.shape[1]), sr=22050, hop_length=512)


def frontend_downsample(m, max_cols=240):
    """复刻改动前前端的降采样：每 ceil(T/240) 列取 1 列（最近邻）。"""
    T = m.shape[1]
    step = max(1, -(-T // max_cols))
    return m[:, ::step], step


def main():
    from backend.services import audio_service as A, audio_spectra as SP
    y, sr = A.load_audio(ROOT / "data_raw/birdclef2024/train_audio" / FILE)
    dur = len(y) / sr

    old, old_t = old_pipeline(y, sr)
    old_ds, step = frontend_downsample(old)
    new = SP.logmel_model(y, sr)
    ndb = np.asarray(new["db"]); nt = np.asarray(new["times"]); nf = np.asarray(new["mel_freqs_hz"])

    print(f"音频 {FILE}  {dur:.2f}s")
    print(f"  旧管线: {old.shape[1]} 帧 → 前端降采样(step={step}) → {old_ds.shape[1]} 帧 | 频率上限 11025 Hz")
    print(f"  新管线: {ndb.shape[1]} 帧（时间最大值池化 stride={new['col_stride']}，原始 1855 帧）| 频率上限 16000 Hz")

    fig, axes = plt.subplots(2, 1, figsize=(15, 7.6))
    im0 = axes[0].imshow(old_ds, origin="lower", aspect="auto", cmap=CM,
                         vmin=old_ds.max() - 80, vmax=old_ds.max(),
                         extent=[0, dur, 0, 11025])
    axes[0].set_title(
        f"改进前：22050 Hz · n_fft=2048 · hop=512 · power_to_db(ref=max) · 前端最近邻降采样到 {old_ds.shape[1]} 帧\n"
        f"频率上限仅 11,025 Hz（模型实际看 16 kHz），时间分辨率 43 帧/秒", fontsize=10)
    axes[0].set_xlabel("时间 (s)"); axes[0].set_ylabel("Mel 频率 (Hz)")
    plt.colorbar(im0, ax=axes[0], fraction=0.02, pad=0.01, label="dB (rel. max)")
    im1 = axes[1].imshow(ndb, origin="lower", aspect="auto", cmap=CM,
                         vmin=ndb.max() - 80, vmax=ndb.max(),
                         extent=[nt[0], nt[-1], nf[0], nf[-1]])
    axes[1].set_title(
        f"改进后：32000 Hz · n_fft=1024 · win=1024 · hop=320 · dBFS(top_db=80) · 时间最大值池化到 {ndb.shape[1]} 帧\n"
        f"与 V5 模型 LogMelFrontend 完全同源；频率上限 16,000 Hz，时间分辨率 100 帧/秒", fontsize=10)
    axes[1].set_xlabel("时间 (s)"); axes[1].set_ylabel("Mel 频率 (Hz)")
    plt.colorbar(im1, ax=axes[1], fraction=0.02, pad=0.01, label="dBFS")
    for ax in axes:
        ax.axvspan(12.5, 17.5, fill=False, ec="#39ff14", lw=1.2, ls="--")
    fig.suptitle("Log-Mel 分析图：改进前 vs 改进后（同一音频，绿框=模型窗口 5）", fontsize=11)
    fig.tight_layout()
    p = OUT / "compare_logmel_before_after.png"
    fig.savefig(p, dpi=130); plt.close(fig)
    print(f"  对比图: {p.name}")

    # ---------------- 回归测试 ----------------
    from backend.services.model_service import model_service
    for m in model_service.models.values():
        m.load()
    base = json.loads((ROOT / "outputs/v5_showcase/summary/prediction_baseline_before_viz.json")
                      .read_text(encoding="utf-8"))
    files = ["comsan/XC721325.ogg", "comkin1/XC397189.ogg", "grewar3/XC182937.ogg"]
    audio = ROOT / "data_raw/birdclef2024/train_audio"
    report = {"checkpoints": {}, "files": [], "all_identical": True}
    for tag, run in (("v5_m0_specaug", "outputs/v5_raw_pipeline_ab/runs/v5_182cls_m0-specaug-headraw_s42_20261123_135156"),
                     ("v5_fa2_lnrf", "outputs/v5_fa2/runs/V5_FA2_LNRF_seed42_m0lnrf_s42_20261123_163105")):
        p = ROOT / run / "checkpoints/best.pt"
        report["checkpoints"][tag] = {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                                      "unchanged": hashlib.sha256(p.read_bytes()).hexdigest()
                                      == base["checkpoints"][tag]}
    for rel in files:
        row = {"file": rel, "models": {}}
        for name in ("v5_m0_specaug", "v5_fa2_lnrf"):
            r = model_service.predict(audio / rel, name)
            now = {"top5": [(t["label"], round(t["confidence"], 6)) for t in r["top5"]],
                   "num_windows": r["num_windows"]}
            bef = base["predictions"][rel][name]
            same = (now["top5"] == [tuple(x) for x in bef["top5"]]) and now["num_windows"] == bef["num_windows"]
            row["models"][name] = {"before_top5": bef["top5"], "after_top5": now["top5"],
                                   "num_windows": now["num_windows"], "identical": same}
            report["all_identical"] &= same
            print(f"  {rel} {name}: top1={now['top5'][0][0]}({now['top5'][0][1]:.6f}) 一致={same}")
        report["files"].append(row)
    (ROOT / "outputs/v5_showcase/summary/regression_after_viz.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n  回归结论: 全部一致 = {report['all_identical']} | checkpoint 未变 = "
          f"{all(v['unchanged'] for v in report['checkpoints'].values())}")


if __name__ == "__main__":
    main()
