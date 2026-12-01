# -*- coding: utf-8 -*-
"""Perch-MLP 适配器：原始音频 → 32 kHz/160k → Perch ONNX(1536) → MLP 头(182)。

- 不经过 Mamba 的 LogMel；
- ONNX 仅 CPU，Session 全局单例复用；
- 头权重冻结，懒加载 + 线程安全（双重检查锁）。
"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from .audio import load_mono, make_result, split_windows, topk
from .onnx_session import get_session

ROOT = Path(__file__).resolve().parents[4]  # web_app/backend/services/adapters -> 项目根


def _load_head_module():
    """复用冻结的模型定义（outputs/v6_perch_fusion/code/fusion_model.py），避免重复实现。"""
    import importlib.util

    p = ROOT / "outputs" / "v6_perch_fusion" / "code" / "fusion_model.py"
    if not p.is_file():
        raise FileNotFoundError(f"缺少 Perch/Fusion 模型定义: {p}")
    spec = importlib.util.spec_from_file_location("mambabird_fusion_model", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _state_dict(ckpt: Any) -> dict:
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        return ckpt["model_state_dict"]
    return ckpt


class PerchMLPAdapter:
    family = "perch"

    def __init__(self, name: str, display_name: str, head_path: str | Path,
                 onnx_path: str | Path, idx_to_label: dict[int, str],
                 sample_rate: int = 32000, n_params: int = 883382, size_mb: float = 3.37,
                 window_s: float = 5.0, hop_s: float = 2.5) -> None:
        self.name = name
        self.display_name = display_name
        self.head_path = Path(head_path)
        self.onnx_path = Path(onnx_path)
        self.idx_to_label = idx_to_label
        self.sample_rate = sample_rate
        self.n_params = n_params
        self.size_mb = size_mb
        self.window_s = window_s
        self.hop_s = hop_s
        self.lazy = True
        self.weights_loaded = False
        self.device = "cpu"
        self._head = None
        self._sess = None
        self._iname = None
        self._lock = threading.Lock()
        self.load_error: str | None = None

    # ---------------- 懒加载 ----------------
    def ensure_loaded(self) -> None:
        if self.weights_loaded:
            return
        with self._lock:
            if self.weights_loaded:
                return
            import torch

            if not self.head_path.is_file():
                raise FileNotFoundError(f"Perch-MLP 头权重不存在: {self.head_path}")
            if not self.onnx_path.is_file():
                raise FileNotFoundError(f"Perch ONNX 不存在: {self.onnx_path}")
            mod = _load_head_module()
            head = mod.PerchMLP()
            head.load_state_dict(_state_dict(torch.load(str(self.head_path), map_location="cpu",
                                                         weights_only=False)))
            head.eval()
            self._dev = "cuda" if torch.cuda.is_available() else "cpu"
            self._head = head.to(self._dev)
            self._sess, self._iname = get_session(self.onnx_path)
            self.device = f"mix(onnx:cpu, head:{self._dev})"
            self.weights_loaded = True
            self.load_error = None

    # ---------------- 推理 ----------------
    def predict(self, audio_path: Path) -> dict[str, Any]:
        self.ensure_loaded()
        import torch

        t0 = time.perf_counter()
        wav, _ = load_mono(audio_path, self.sample_rate)
        duration = len(wav) / self.sample_rate
        wins = split_windows(wav, self.sample_rate, self.window_s, self.hop_s)

        probs_list, win_rows = [], []
        B = 16
        with torch.inference_mode():
            for i in range(0, len(wins), B):
                chunk = wins[i:i + B]
                xb = np.stack([w[2] for w in chunk]).astype(np.float32)
                emb = self._sess.run(None, {self._iname: xb})[0].astype(np.float32)
                logits = self._head(torch.from_numpy(emb).to(self._dev))
                ps = torch.softmax(logits.float(), dim=1).cpu().numpy()
                for j, (start, end, _seg) in enumerate(chunk):
                    probs_list.append(ps[j])
                    win_rows.append({"index": i + j, "start": start, "end": end,
                                     "top5": topk(ps[j], self.idx_to_label)})
        agg = np.mean(np.stack(probs_list, axis=0), axis=0)
        out = make_result(self.name, self.display_name, self.family, self.device,
                          self.n_params, self.size_mb, agg, win_rows, self.idx_to_label,
                          duration, self.window_s, self.lazy, True)
        out["inference_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return out
