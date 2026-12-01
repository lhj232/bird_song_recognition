"""音频上传保存 + 基础分析（波形、Log-Mel、RMS）。"""
import uuid
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
from backend.config import (
    ALLOWED_AUDIO_EXT,
    MAX_UPLOAD_MB,
    UPLOAD_DIR,
    ensure_dirs,
)

# Log-Mel 参数（分析展示用，与模型预处理参数解耦）
ANALYSIS_SR = 22050
N_MELS = 128
N_FFT = 2048
HOP_LENGTH = 512


class AudioError(Exception):
    """音频处理相关异常。"""


def save_upload(filename: str, content: bytes) -> Path:
    """校验并保存上传音频，返回存储路径。"""
    ensure_dirs()
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_AUDIO_EXT:
        raise AudioError(f"不支持的音频格式: {ext}，仅支持 {sorted(ALLOWED_AUDIO_EXT)}")
    if len(content) > MAX_UPLOAD_MB * 1024 * 1024:
        raise AudioError(f"文件超过 {MAX_UPLOAD_MB}MB 限制")
    if len(content) == 0:
        raise AudioError("上传文件为空")
    stored_name = f"{uuid.uuid4().hex}{ext}"
    path = UPLOAD_DIR / stored_name
    path.write_bytes(content)
    return path


def load_audio(path: Path) -> tuple[np.ndarray, int]:
    """读取音频为单声道 float32 与采样率。"""
    try:
        data, sr = sf.read(str(path), always_2d=False)
    except Exception as e:  # noqa: BLE001
        raise AudioError(f"音频读取失败: {e}") from e
    if isinstance(data, np.ndarray) and data.ndim > 1:
        data = data.mean(axis=1)
    data = np.asarray(data, dtype=np.float32)
    if data.size == 0:
        raise AudioError("音频无有效采样点")
    return data, int(sr)


def basic_info(filename: str, path: Path, y: np.ndarray, sr: int) -> dict[str, Any]:
    return {
        "filename": filename,
        "duration": round(len(y) / sr, 3),
        "sample_rate": sr,
        "channels": 1,
        "audio_format": path.suffix.lower().lstrip("."),
    }


def _downsample_waveform(y: np.ndarray, max_points: int = 2000) -> list[float]:
    if y.size <= max_points:
        return [float(v) for v in y]
    idx = np.linspace(0, y.size - 1, max_points).astype(np.int64)
    return [float(v) for v in y[idx]]


def _logmel(y: np.ndarray, sr: int):
    """Log-Mel：与 V5 模型**同一套参数与同一定义**（见 backend/services/audio_spectra.py）。

    旧实现用 22050 Hz / n_fft=2048 / hop=512，与模型（32000/1024/1024/320）不一致，
    导致频率上限只有 11 kHz、时间分辨率低 2.3 倍 —— 这是"Log-Mel 看不清"的根因。
    """
    from backend.services import audio_spectra

    res = audio_spectra.logmel_model(y, sr)
    return (res["db"],
            np.asarray(res["mel_freqs_hz"], dtype=float),
            np.asarray(res["times"], dtype=float),
            res["params"],
            res["params_source"])


def _rms_curve(y: np.ndarray, sr: int):
    from backend.services import audio_spectra

    return audio_spectra.rms_curve(y, sr)


def analyze(path: Path, filename: str) -> dict[str, Any]:
    """完整基础分析，供 /api/audio/analyze 与 /api/recognition/{id}/analysis 使用。

    返回字段（旧字段保持原名与语义，新增字段追加在后）：
        info / waveform / logmel / rms / logmel_freq_bins / logmel_time_frames   ← 原有
        mel_params / mel_params_source / logmel_db_note / rms_time / fft / stft  ← 新增
    """
    from backend.services import audio_spectra

    y, sr = load_audio(path)
    info = basic_info(filename, path, y, sr)
    waveform = _downsample_waveform(y)
    logmel, freqs, frames, mel_params, mel_src = _logmel(y, sr)
    rms, rms_t = _rms_curve(y, sr)
    fft = audio_spectra.fft_spectrum(y, sr)
    stft = audio_spectra.stft_spectrogram(y, sr)
    return audio_spectra.to_jsonable({
        "info": info,
        "waveform": [waveform],
        "logmel": np.round(np.asarray(logmel, dtype=float), 2).tolist(),
        "rms": rms,
        "logmel_freq_bins": [round(float(f), 1) for f in freqs],
        "logmel_time_frames": [float(t) for t in frames],
        # ---- 新增：参数透明化 + 真正的 FFT / STFT ----
        "mel_params": mel_params,
        "mel_params_source": mel_src,
        "logmel_db_note": "dBFS（功率→dB，top_db=80），与 V5 模型输入特征同源",
        "rms_time": rms_t,
        "fft": fft,
        "stft": stft,
        "acoustics": audio_spectra.acoustics_metrics(y, sr),
    })
