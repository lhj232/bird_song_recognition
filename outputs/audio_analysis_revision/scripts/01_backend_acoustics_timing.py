# -*- coding: utf-8 -*-
"""后端补齐：声学指标、per-model 耗时、窗口接口。"""
from pathlib import Path

R = Path(r"D:\Projects\MambaBird")
AS = R / "web_app/backend/services/audio_spectra.py"
ASV = R / "web_app/backend/services/audio_service.py"
MS = R / "web_app/backend/services/model_service.py"
SC = R / "web_app/backend/schemas.py"


def patch(path: Path, old: str, new: str, note: str) -> None:
    t = path.read_bytes().decode("utf-8").replace("\r\n", "\n")
    if new in t:
        print(f"  [SKIP] {note}")
        return
    if old not in t:
        print(f"  [FAIL] {note}")
        return
    t = t.replace(old, new, 1)
    path.write_bytes(t.replace("\n", "\r\n").encode("utf-8"))
    print(f"  [OK]   {note}")


ACOUSTICS = '''

def acoustics_metrics(y: np.ndarray, sr: int) -> Dict[str, Any]:
    """音频层面的描述性统计（不是模型依据，也不代表识别准确率）。"""
    import librosa

    p = model_audio_params()
    y32 = _as_mono_32k(y, sr, p["sample_rate"])
    sp = float(np.abs(y32).max()) or 1e-9
    # 静音比例：20 ms 帧，RMS 低于峰值 -50 dB 视为静音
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
        "peak_dbfs": float(20 * np.log10(sp)),
        "rms_dbfs": float(20 * np.log10(float(np.sqrt((y32 ** 2).mean())) + 1e-12)),
        "silence_ratio": round(silence, 4),
        "zcr": round(zcr, 4),
        "centroid_hz": round(float(np.mean(cent)), 1),
        "bandwidth_hz": round(float(np.mean(bw)), 1),
        "rolloff85_hz": round(float(np.mean(ro)), 1),
        "note": "音频层面的描述性统计，不代表模型准确率或识别依据",
    }
'''

t = AS.read_bytes().decode("utf-8").replace("\r\n", "\n")
if "def acoustics_metrics(" not in t:
    t = t.rstrip("\n") + "\n" + ACOUSTICS
    AS.write_bytes(t.replace("\n", "\r\n").encode("utf-8"))
    print("  [OK]   audio_spectra: acoustics_metrics()")

patch(ASV,
      '        "fft": fft,\n        "stft": stft,\n    })',
      '        "fft": fft,\n        "stft": stft,\n        "acoustics": audio_spectra.acoustics_metrics(y, sr),\n    })',
      "analyze 返回 acoustics")

# per-model 耗时
patch(MS,
      '''            try:
                results.append(m.predict(audio_path))
            except Exception as e:  # noqa: BLE001''',
      '''            try:
                t0 = _perf_counter()
                r = m.predict(audio_path)
                r["inference_ms"] = round((_perf_counter() - t0) * 1000, 1)
                results.append(r)
            except Exception as e:  # noqa: BLE001''',
      "predict_compare 记录每模型耗时")

raw = MS.read_bytes().decode("utf-8").replace("\r\n", "\n")
if "_perf_counter" not in raw.split("class ModelService")[0]:
    raw = raw.replace("import torch\n", "import torch\nfrom time import perf_counter as _perf_counter\n", 1) \
             if "import torch\n" in raw else raw
    MS.write_bytes(raw.replace("\n", "\r\n").encode("utf-8"))
    print("  [OK]   model_service: 导入 perf_counter")

patch(SC,
      "    is_long_audio: bool = False\n    error: Optional[str] = None",
      "    is_long_audio: bool = False\n    inference_ms: Optional[float] = None\n    error: Optional[str] = None",
      "schemas: SinglePredictResult.inference_ms")
