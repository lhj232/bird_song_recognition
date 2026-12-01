# -*- coding: utf-8 -*-
"""
backend/services/audio_spectra.py

【新增文件】音频频谱分析层：与 V5 模型 **同一套** Log-Mel 参数，外加真正的 FFT 平均幅度谱与 STFT 线性频谱。

为什么需要它：
    原有 `audio_service._logmel()` 用 22050 Hz / n_fft=2048 / hop=512 生成"Log-Mel"，
    与模型实际输入（32000 Hz / n_fft=1024 / win=1024 / hop=320 / n_mels=128 / fmax=16000）不一致，
    导致分析图只到 11 kHz、时间分辨率只有模型的 1/2.3，看起来"糊"。
    本模块从**当前部署模型**的 config_snapshot.yaml 读取真实前端参数（不写死），
    直接用 torchaudio 复刻 `mambabird.frontend.logmel_frontend.LogMelFrontend`，
    因此展示的 Log-Mel 与模型输入**逐位同源**（同一 transform、同一 dB 定义）。

三种图严格区分：
    1) Log-Mel（mel 频带轴）      —— 模型输入特征
    2) FFT 平均幅度谱（线性 Hz 轴）—— 整段音频的总体频率分布（Hann 窗、单边谱、跨帧平均）
    3) STFT 线性频谱图（时间×Hz）  —— 频率随时间的变化（与模型 hop 一致）

注意：本模块只用于**展示**，不参与任何推理路径。
"""
from __future__ import annotations

import functools
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

# 模型参数兜底值（仅在读不到部署配置时使用；正常路径会从模型配置读取）

def to_jsonable(obj):
    """递归把 numpy 类型转换为可 JSON 序列化的原生类型（FastAPI/pydantic 不接受 ndarray）。"""
    import numpy as _np

    if isinstance(obj, _np.ndarray):
        return obj.tolist()
    if isinstance(obj, _np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return obj


_FALLBACK = {
    "sample_rate": 32000, "n_fft": 1024, "win_length": 1024, "hop_length": 320,
    "n_mels": 128, "fmin": 0, "fmax": 16000, "clip_duration": 5.0, "top_db": 80.0,
}

# JSON 传输的尺寸上限（超出则按块池化，避免几百 KB~MB 的数组拖垮前端）
MAX_MEL_COLS = 800
MAX_STFT_COLS = 500
MAX_STFT_ROWS = 129


@functools.lru_cache(maxsize=1)
def model_audio_params() -> Dict[str, Any]:
    """从当前部署模型（web_app/model_config.py 的第一个条目）读取真实音频参数。"""
    params = dict(_FALLBACK)
    params["source"] = "fallback"
    try:
        import importlib.util
        cfg_path = Path(__file__).resolve().parents[2] / "model_config.py"
        spec = importlib.util.spec_from_file_location("_mc_audio", cfg_path)
        mod = importlib.util.module_from_spec(spec)          # type: ignore[arg-type]
        spec.loader.exec_module(mod)                          # type: ignore[union-attr]
        models = getattr(mod, "MODELS", {}) or {}
        default_name = getattr(mod, "DEFAULT_MODEL", None) or (next(iter(models)) if models else None)
        entry = models.get(default_name) if default_name else None
        if entry:
            import yaml
            snap = Path(entry["experiment_yaml"])
            if snap.is_file():
                cfg = yaml.safe_load(snap.read_text(encoding="utf-8")) or {}
                fe = cfg.get("frontend") or {}
                data = cfg.get("data") or {}
                for k_src, k_dst in (("n_fft", "n_fft"), ("win_length", "win_length"),
                                     ("hop_length", "hop_length"), ("n_mels", "n_mels"),
                                     ("fmin", "fmin"), ("fmax", "fmax")):
                    if k_src in fe:
                        params[k_dst] = int(fe[k_src])
                if "sample_rate" in data:
                    params["sample_rate"] = int(data["sample_rate"])
                if "clip_duration" in data:
                    params["clip_duration"] = float(data["clip_duration"])
                params["source"] = f"{snap.name}:{default_name}"
    except Exception:  # noqa: BLE001  分析层不应因配置读取失败而中断
        pass
    params["db"] = {"stype": "power", "top_db": params["top_db"], "ref": 1.0}
    return params


def _as_mono_32k(y: np.ndarray, sr: int, target_sr: int) -> np.ndarray:
    import torch
    import torchaudio

    w = torch.from_numpy(np.asarray(y, dtype=np.float32)).reshape(1, -1)
    if int(sr) != int(target_sr):
        w = torchaudio.functional.resample(w, int(sr), int(target_sr))
    return w[0].numpy()


def _pool_max(mat: np.ndarray, max_rows: int | None, max_cols: int) -> Tuple[np.ndarray, int, int]:
    """按块取最大值池化（dB 域），保留峰值结构，避免最近邻抽样丢瞬态。"""
    r, c = mat.shape
    rs = max(1, math.ceil(r / max_rows)) if max_rows else 1
    cs = max(1, math.ceil(c / max_cols))
    out = np.empty((math.ceil(r / rs), math.ceil(c / cs)), dtype=np.float32)
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            blk = mat[i * rs:(i + 1) * rs, j * cs:(j + 1) * cs]
            out[i, j] = float(np.max(blk)) if blk.size else float(np.nan)
    return out, rs, cs


def _pool_mean_signed(mat: np.ndarray, max_rows: int, max_cols: int) -> Tuple[np.ndarray, int, int]:
    """有符号量（如残差）用块均值池化，保留正负符号。"""
    r, c = mat.shape
    rs = max(1, math.ceil(r / max_rows))
    cs = max(1, math.ceil(c / max_cols))
    out = np.empty((math.ceil(r / rs), math.ceil(c / cs)), dtype=np.float32)
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            blk = mat[i * rs:(i + 1) * rs, j * cs:(j + 1) * cs]
            out[i, j] = float(np.nanmean(blk)) if blk.size else float("nan")
    return out, rs, cs


def logmel_model(y: np.ndarray, sr: int) -> Dict[str, Any]:
    """与模型完全同源的 Log-Mel（dBFS，power→dB，top_db=80）。"""
    import torch
    import torchaudio

    p = model_audio_params()
    y32 = _as_mono_32k(y, sr, p["sample_rate"])
    w = torch.from_numpy(y32).reshape(1, -1)
    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=p["sample_rate"], n_fft=p["n_fft"], win_length=p["win_length"],
        hop_length=p["hop_length"], f_min=p["fmin"], f_max=p["fmax"],
        n_mels=p["n_mels"], power=2.0,
    )(w)
    db = torchaudio.transforms.AmplitudeToDB(stype="power", top_db=p["top_db"])(mel)[0].numpy()
    times = np.arange(db.shape[1]) * p["hop_length"] / p["sample_rate"]
    # Mel 频带中心频率（Hz）：用 torchaudio 的 mel 滤波器组反推
    fb = torchaudio.functional.melscale_fbanks(
        n_freqs=p["n_fft"] // 2 + 1, f_min=p["fmin"], f_max=p["fmax"],
        n_mels=p["n_mels"], sample_rate=p["sample_rate"], norm="slaney", mel_scale="slaney",
    ).numpy()
    freqs_hz = (fb * np.linspace(0, p["sample_rate"] / 2, fb.shape[0])[:, None]).sum(0) / (fb.sum(0) + 1e-12)
    pooled, rs, cs = _pool_max(db, None, MAX_MEL_COLS)
    return {
        "db": np.round(pooled.astype(np.float64), 2).tolist(), "row_stride": int(rs), "col_stride": int(cs),
        "n_rows": int(db.shape[0]), "n_cols": int(db.shape[1]),
        "times": times[::cs].astype(float).tolist(), "mel_freqs_hz": freqs_hz.astype(float).tolist(),
        "params": {k: p[k] for k in ("sample_rate", "n_fft", "win_length", "hop_length",
                                     "n_mels", "fmin", "fmax", "top_db")},
        "params_source": p["source"],
        "duration": len(y32) / p["sample_rate"],
        "dB_range_note": "dBFS（功率谱 → 10log10），top_db=80 截断，与模型输入一致",
    }


def fft_spectrum(y: np.ndarray, sr: int, n_fft: int = 2048, hop: int | None = None) -> Dict[str, Any]:
    """整段音频的 FFT 平均幅度谱（Hann 窗、单边谱、50% 重叠、跨帧平均）。

    与 Log-Mel 的本质区别：这是**线性频率轴上的加窗 FFT**，不做 Mel 滤波、不做对数压缩；
    反映整段音频的总体频率分布。
    """
    p = model_audio_params()
    y32 = _as_mono_32k(y, sr, p["sample_rate"])
    hop = hop or n_fft // 2
    win = np.hanning(n_fft).astype(np.float32)
    win_sum = float(win.sum()) + 1e-12
    n = len(y32)
    if n < n_fft:
        y32 = np.pad(y32, (0, n_fft - n))
    starts = list(range(0, max(1, len(y32) - n_fft + 1), hop)) or [0]
    acc = np.zeros(n_fft // 2 + 1, dtype=np.float64)
    for s0 in starts:
        seg = y32[s0:s0 + n_fft]
        if len(seg) < n_fft:
            seg = np.pad(seg, (0, n_fft - len(seg)))
        spec = np.fft.rfft(seg * win)
        acc += np.abs(spec) / win_sum          # 幅度归一化（正弦波幅度≈1）
    mag = acc / len(starts)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / p["sample_rate"])
    peak = float(mag.max()) + 1e-12
    mag_db = 20.0 * np.log10(mag / peak + 1e-8)
    return {
        "freqs": np.round(freqs.astype(float), 1).tolist(),
        "mag_lin": np.round((mag / peak).astype(np.float64), 4).tolist(),
        "mag_db": np.round(mag_db.astype(np.float64), 2).tolist(),
        "n_fft": int(n_fft), "window": "hann", "overlap": 0.5,
        "n_frames": len(starts), "resolution_hz": float(p["sample_rate"] / n_fft),
        "nyquist_hz": float(p["sample_rate"] / 2),
        "normalization": "幅度归一化：|X|/sum(win) 后跨帧平均，再除以全谱峰值（0 dB = 最强分量）",
        "note": "线性频率轴；不做 Mel 滤波、不做对数频率压缩",
    }


def stft_spectrogram(y: np.ndarray, sr: int) -> Dict[str, Any]:
    """STFT 幅度谱图（时间 × 线性频率），用于观察频率随时间的结构。"""
    import torch
    import torchaudio

    p = model_audio_params()
    y32 = _as_mono_32k(y, sr, p["sample_rate"])
    w = torch.from_numpy(y32).reshape(1, -1)
    spec = torch.stft(w, n_fft=p["n_fft"], hop_length=p["hop_length"], win_length=p["win_length"],
                      window=torch.hann_window(p["win_length"]),
                      center=True, return_complex=True)
    mag = spec[0].abs().numpy()                       # (freq, time)
    db = 20.0 * np.log10(mag / (mag.max() + 1e-12) + 1e-8)
    pooled, rs, cs = _pool_max(db, MAX_STFT_ROWS, MAX_STFT_COLS)
    freqs = np.linspace(0, p["sample_rate"] / 2, db.shape[0])
    times = np.arange(db.shape[1]) * p["hop_length"] / p["sample_rate"]
    return {
        "db": np.round(pooled.astype(np.float64), 1).tolist(), "row_stride": int(rs), "col_stride": int(cs),
        "freqs_hz": freqs[::rs].astype(float).tolist(),
        "times": times[::cs].astype(float).tolist(),
        "params": {"sample_rate": p["sample_rate"], "n_fft": p["n_fft"],
                   "win_length": p["win_length"], "hop_length": p["hop_length"]},
        "note": "线性频率轴 STFT（Hann 窗），dB 相对全图峰值；与 Log-Mel 的 Mel 频带轴不同",
    }


def rms_curve(y: np.ndarray, sr: int, max_points: int = 2000) -> Tuple[List[float], List[float]]:
    """RMS 能量曲线（与模型无关的基础分析）。"""
    p = model_audio_params()
    y32 = _as_mono_32k(y, sr, p["sample_rate"])
    frame, hop = 1024, 512
    n = len(y32)
    if n < frame:
        y32 = np.pad(y32, (0, frame - n))
    cnt = 1 + (len(y32) - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(cnt)[:, None]
    frames = y32[idx]
    rms = np.sqrt((frames ** 2).mean(axis=1))
    t = np.arange(cnt) * hop / p["sample_rate"]
    if cnt > max_points:
        sel = np.linspace(0, cnt - 1, max_points).astype(np.int64)
        rms, t = rms[sel], t[sel]
    return np.round(rms.astype(np.float64), 4).tolist(), np.round(t.astype(float), 3).tolist()


def acoustics_metrics(y: np.ndarray, sr: int) -> Dict[str, Any]:
    """音频层面的描述性统计（不是模型依据，也不代表识别准确率）。"""
    import librosa

    p = model_audio_params()
    y32 = _as_mono_32k(y, sr, p["sample_rate"])
    sp = float(np.abs(y32).max()) or 1e-9
    fl, hop = 640, 320
    n = 1 + max(0, (len(y32) - fl) // hop)
    idx = np.arange(fl)[None, :] + hop * np.arange(n)[:, None]
    fr = y32[idx]
    rms = np.sqrt((fr ** 2).mean(axis=1)) + 1e-12
    silence = float((rms < sp * 10 ** (-50 / 20)).mean())
    zcr = float(librosa.feature.zero_crossing_rate(y32, frame_length=fl, hop_length=hop)[0].mean())
    cent = librosa.feature.spectral_centroid(y=y32, sr=p["sample_rate"], n_fft=p["n_fft"],
                                             hop_length=p["hop_length"])[0]
    bw = librosa.feature.spectral_bandwidth(y=y32, sr=p["sample_rate"], n_fft=p["n_fft"],
                                            hop_length=p["hop_length"])[0]
    ro = librosa.feature.spectral_rolloff(y=y32, sr=p["sample_rate"], n_fft=p["n_fft"],
                                          hop_length=p["hop_length"], roll_percent=0.85)[0]
    return {
        "peak_dbfs": round(float(20 * np.log10(sp)), 2),
        "rms_dbfs": round(float(20 * np.log10(float(np.sqrt((y32 ** 2).mean())) + 1e-12)), 2),
        "silence_ratio": round(silence, 4),
        "zcr": round(zcr, 4),
        "centroid_hz": round(float(np.mean(cent)), 1),
        "bandwidth_hz": round(float(np.mean(bw)), 1),
        "rolloff85_hz": round(float(np.mean(ro)), 1),
    }
