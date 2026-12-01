# -*- coding: utf-8 -*-
"""字节级替换 audio_service.py 的 _logmel/_rms_curve/analyze（保持 CRLF）。"""
from pathlib import Path

P = Path(r"D:\Projects\MambaBird\web_app\backend\services\audio_service.py")
NEW_TAIL = '''def _logmel(y: np.ndarray, sr: int):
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
    return {
        "info": info,
        "waveform": [waveform],
        "logmel": logmel.tolist(),
        "rms": rms,
        "logmel_freq_bins": [float(f) for f in freqs],
        "logmel_time_frames": [float(t) for t in frames],
        # ---- 新增：参数透明化 + 真正的 FFT / STFT ----
        "mel_params": mel_params,
        "mel_params_source": mel_src,
        "logmel_db_note": "dBFS（功率→dB，top_db=80），与 V5 模型输入特征同源",
        "rms_time": rms_t,
        "fft": fft,
        "stft": stft,
    }
'''


def main():
    raw = P.read_bytes()
    text = raw.decode("utf-8").replace("\r\n", "\n")
    marker = "def _logmel(y: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:"
    i = text.index(marker)
    head = text[:i]
    new = head + NEW_TAIL
    P.write_bytes(new.replace("\n", "\r\n").encode("utf-8"))
    print(f"已替换 {P.name}: 原 {len(text.splitlines())} 行 → 新 {len(new.splitlines())} 行")
    out = P.read_bytes()
    n_crlf = out.count(b"\r\n")
    n_lf = out.count(b"\n") - n_crlf
    print(f"  CRLF={n_crlf} 裸LF={n_lf}")


if __name__ == "__main__":
    main()
