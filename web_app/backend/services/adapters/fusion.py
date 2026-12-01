# -*- coding: utf-8 -*-
"""Fusion 适配器：A42 Mamba 分支(128) + Perch ONNX(1536) → 投影 → Softmax 门控 → 分类头。

关键约束：
- Mamba 分支**必须**是 A42（训练时即如此），加载前校验 SHA256；
- 两路特征缺一即抛错，禁止静默降级；
- ONNX Session 与 A42 模型实例在适配器内复用（懒加载 + 线程安全）。
"""
from __future__ import annotations

import hashlib
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from .audio import load_mono, make_result, split_windows, topk
from .onnx_session import get_session
from .perch import ROOT, _load_head_module, _state_dict


class FusionAdapter:
    family = "fusion"

    def __init__(self, name: str, display_name: str, head_path: str | Path,
                 onnx_path: str | Path, mamba_checkpoint: str | Path,
                 mamba_config_yaml: str | Path, idx_to_label: dict[int, str],
                 expected_mamba_sha256: str | None = None,
                 sample_rate: int = 32000, n_params: int = 984872, size_mb: float = 1.83,
                 window_s: float = 5.0, hop_s: float = 2.5) -> None:
        self.name = name
        self.display_name = display_name
        self.head_path = Path(head_path)
        self.onnx_path = Path(onnx_path)
        self.mamba_checkpoint = Path(mamba_checkpoint)
        self.mamba_config_yaml = Path(mamba_config_yaml)
        self.expected_mamba_sha256 = expected_mamba_sha256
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
        self._mamba = None
        self._sess = None
        self._iname = None
        self._lock = threading.Lock()
        self.load_error: str | None = None
        self.mamba_sha256_actual: str | None = None

    @staticmethod
    def _sha256(p: Path) -> str:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for c in iter(lambda: f.read(1 << 20), b""):
                h.update(c)
        return h.hexdigest()

    def ensure_loaded(self) -> None:
        if self.weights_loaded:
            return
        with self._lock:
            if self.weights_loaded:
                return
            import torch
            from mambabird.v5.deploy import build_fa2_model, load_fa2_checkpoint

            for p, label in ((self.head_path, "Fusion 头"), (self.onnx_path, "Perch ONNX"),
                             (self.mamba_checkpoint, "A42 权重"), (self.mamba_config_yaml, "A42 配置")):
                if not p.is_file():
                    raise FileNotFoundError(f"{label} 不存在: {p}")

            actual = self._sha256(self.mamba_checkpoint)
            self.mamba_sha256_actual = actual
            if self.expected_mamba_sha256 and actual != self.expected_mamba_sha256:
                raise ValueError(
                    f"Fusion 的 Mamba 分支必须是 A42，但 SHA256 不匹配: 期望 "
                    f"{self.expected_mamba_sha256[:16]}… 实际 {actual[:16]}…")

            mamba = build_fa2_model(self.mamba_config_yaml, num_classes=182)
            load_fa2_checkpoint(mamba, str(self.mamba_checkpoint))
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            mamba = mamba.to(dev).eval()

            mod = _load_head_module()
            head = mod.PerchFusionHead(mamba_dim=128, perch_dim=1536)
            head.load_state_dict(_state_dict(torch.load(str(self.head_path), map_location="cpu",
                                                         weights_only=False)))
            self._dev = dev
            self._mamba = mamba
            self._head = head.to(dev).eval()
            self._sess, self._iname = get_session(self.onnx_path)
            self.device = f"mix(onnx:cpu, mamba+head:{dev})"
            self.weights_loaded = True
            self.load_error = None

    def _mamba_features(self, xb):
        """与训练时一致：audiomamba_hidden(backbone, lnrf(frontend(wave))).mean(dim=1) → (B,128)。"""
        from mambabird.v5.models import audiomamba_hidden

        feats = self._mamba.frontend(xb)
        return audiomamba_hidden(self._mamba.backbone, self._mamba.lnrf(feats)).mean(dim=1)

    def predict(self, audio_path: Path) -> dict[str, Any]:
        self.ensure_loaded()
        if self._sess is None or self._mamba is None or self._head is None:
            raise RuntimeError(
                "Fusion 需要 Perch ONNX 与 A42 Mamba 两路特征，当前缺少至少一路，拒绝降级为单分支预测")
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
                xb_np = np.stack([w[2] for w in chunk]).astype(np.float32)
                xb = torch.from_numpy(xb_np).to(self._dev)
                # 两路特征：缺任一路都会在这里抛错（不静默降级）
                h = self._mamba_features(xb)
                perch = self._sess.run(None, {self._iname: xb_np})[0].astype(np.float32)
                logits = self._head(h, torch.from_numpy(perch).to(self._dev))
                ps = torch.softmax(logits.float(), dim=1).cpu().numpy()
                for j, (start, end, _seg) in enumerate(chunk):
                    probs_list.append(ps[j])
                    win_rows.append({"index": i + j, "start": start, "end": end,
                                     "top5": topk(ps[j], self.idx_to_label)})
        agg = np.mean(np.stack(probs_list, axis=0), axis=0)
        out = make_result(self.name, self.display_name, self.family, self.device,
                          self.n_params, self.size_mb, agg, win_rows, self.idx_to_label,
                          duration, self.window_s, self.lazy, True)
        out["fusion_branch"] = {"mamba": "A42", "mamba_sha256": self.mamba_sha256_actual}
        out["inference_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return out
