# -*- coding: utf-8 -*-
"""Mamba 系适配器（M0-SpecAug / FA2-HeadCrop A42 / FA2-RandomCrop B42）。

不重新实现模型：接收已经构建并加载权重的 torch 模型，只统一输入/输出格式。
LogMel 仍由模型内部的 frontend 完成，不做任何额外特征计算。
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from .audio import load_mono, make_result, split_windows, topk


class MambaAdapter:
    family = "mamba"

    def __init__(self, name: str, display_name: str, model: Any, device: str,
                 idx_to_label: dict[int, str], sample_rate: int,
                 n_params: int = 0, size_mb: float = 0.0,
                 window_s: float = 5.0, hop_s: float = 2.5,
                 lazy: bool = False) -> None:
        self.name = name
        self.display_name = display_name
        self.model = model
        self.device = device
        self.idx_to_label = idx_to_label
        self.sample_rate = sample_rate
        self.n_params = n_params
        self.size_mb = size_mb
        self.window_s = window_s
        self.hop_s = hop_s
        self.lazy = lazy
        self.weights_loaded = True

    # 懒加载接口对齐（Mamba 系在服务启动时就已加载）
    def ensure_loaded(self) -> None:
        return None

    def predict(self, audio_path: Path) -> dict[str, Any]:
        import torch

        t0 = time.perf_counter()
        wav, _orig_sr = load_mono(audio_path, self.sample_rate)
        duration = len(wav) / self.sample_rate
        wins = split_windows(wav, self.sample_rate, self.window_s, self.hop_s)

        probs_list = []
        win_rows = []
        with torch.inference_mode():
            for i, (start, end, seg) in enumerate(wins):
                x = torch.from_numpy(seg).float().unsqueeze(0).to(self.device)
                p = torch.softmax(self.model(x).float(), dim=1).cpu().numpy()[0]
                probs_list.append(p)
                win_rows.append({"index": i, "start": start, "end": end, "top5": topk(p, self.idx_to_label)})
        agg = np.mean(np.stack(probs_list, axis=0), axis=0)
        out = make_result(self.name, self.display_name, self.family, self.device,
                          self.n_params, self.size_mb, agg, win_rows, self.idx_to_label,
                          duration, self.window_s, self.lazy, True)
        out["inference_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return out
