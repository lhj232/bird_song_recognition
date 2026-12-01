# -*- coding: utf-8 -*-
"""共用音频工具：与现有 model_service 完全一致的解码 / 重采样 / 切窗 / Top-K。

保持与 `SingleModel.predict` 相同的行为：
- soundfile 解码，多声道取均值；
- libroso.resample 到目标采样率；
- 5 s 窗、2.5 s 步长，末窗对齐结尾，不足一窗补零。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def load_mono(path: Path, target_sr: int) -> tuple[np.ndarray, int]:
    import soundfile as sf

    wav, sr = sf.read(str(path), always_2d=False)
    if isinstance(wav, np.ndarray) and wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav = np.asarray(wav, dtype=np.float32)
    if sr != target_sr:
        # 与 V5/V6/V7 实验协议一致：polyphase 重采样（非 librosa/soxr）
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(int(sr), int(target_sr))
        wav = resample_poly(wav, int(target_sr) // g, int(sr) // g).astype(np.float32)
    return np.asarray(wav, dtype=np.float32), int(sr)


def split_windows(wav: np.ndarray, sr: int, window_s: float, hop_s: float):
    """返回 [(start_sec, end_sec, segment), ...]，与现有服务逻辑逐行一致。"""
    win = int(round(window_s * sr))
    hop = int(round(hop_s * sr))
    out: list[tuple[float, float, np.ndarray]] = []
    if len(wav) <= win:
        seg = wav[:win] if len(wav) >= win else np.concatenate(
            [wav, np.zeros(win - len(wav), dtype=np.float32)])
        out.append((0.0, round(len(wav) / sr, 3), seg))
        return out
    starts = list(range(0, len(wav) - win + 1, hop))
    last = len(wav) - win
    if starts[-1] != last:
        starts.append(last)
    for s in starts:
        out.append((round(s / sr, 3), round((s + win) / sr, 3), wav[s:s + win]))
    return out


def topk(probs: np.ndarray, idx_to_label: dict[int, str], k: int = 5) -> list[dict[str, Any]]:
    k = min(k, len(probs))
    idxs = np.argsort(-probs)[:k]
    return [{"label": idx_to_label.get(int(i), f"class_{int(i)}"),
             "confidence": float(probs[int(i)])} for i in idxs]


def make_result(model: str, display_name: str, family: str, device: str,
                n_params: int, size_mb: float, probs: np.ndarray,
                windows: list[dict[str, Any]], idx_to_label: dict[int, str],
                duration: float, window_s: float, lazy: bool, weights_loaded: bool) -> dict:
    return {
        "model": model,
        "display_name": display_name,
        "family": family,
        "device": device,
        "n_params": int(n_params),
        "size_mb": float(size_mb),
        "top5": topk(probs, idx_to_label),
        "probs": [round(float(x), 5) for x in probs],
        "windows": windows,
        "num_windows": len(windows),
        "is_long_audio": bool(duration > window_s),
        "lazy": bool(lazy),
        "weights_loaded": bool(weights_loaded),
    }
