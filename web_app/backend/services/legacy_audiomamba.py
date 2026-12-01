"""V2 AudioMamba 的推理专用结构，与 v2_logmel_audiomamba_20260622_153310/best.pt 完全对齐。

训练时用的 AudioMamba 基于官方 mamba_ssm.Mamba（不是原项目现在的
手写 SelectiveSSMBlock 版本），本文件仅用于 web_app 推理，不修改原项目。
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


class LegacyAudioMambaBackbone(nn.Module):
    """与 V2 训练 checkpoint 完全对齐的 AudioMamba 骨干网络。"""

    def __init__(self, backbone_config: dict[str, Any]) -> None:
        super().__init__()
        from mamba_ssm import Mamba as SelectiveSSMBlock

        self.d_model = int(backbone_config["d_model"])
        n_layers = int(backbone_config["n_layers"])
        d_state = int(backbone_config.get("d_state", 16))
        d_conv = int(backbone_config.get("d_conv", 4))
        expand_factor = int(backbone_config.get("expand_factor", 2))
        num_classes = int(backbone_config["num_classes"])
        self.in_channels = int(backbone_config.get("in_channels", 1))

        # 输入特征维度 = in_channels * n_mels = 1 * 128 = 128
        # 训练时在 __init__ 里固定创建，并注册别名 input_proj
        n_mels = int(backbone_config.get("n_mels", 128))
        feature_dim = self.in_channels * n_mels
        self._input_proj: nn.Module = nn.Linear(feature_dim, self.d_model)
        self.add_module("input_proj", self._input_proj)

        self.mamba_layers = nn.ModuleList([
            SelectiveSSMBlock(
                d_model=self.d_model,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand_factor,
            )
            for _ in range(n_layers)
        ])
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(self.d_model) for _ in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(self.d_model)
        self.dropout = nn.Dropout(0.1)
        self.classifier_head = nn.Linear(self.d_model, num_classes)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        batch_size, channels, freq_bins, time_steps = features.shape
        x = features.permute(0, 3, 1, 2).contiguous()
        x = x.view(batch_size, time_steps, channels * freq_bins)
        x = self._input_proj(x)

        for mamba_block, norm in zip(self.mamba_layers, self.layer_norms):
            residual = x
            x = norm(x)
            x = mamba_block(x)
            x = x + residual

        x = self.final_norm(x)
        x = self.dropout(x)
        pooled = x.mean(dim=1)
        return self.classifier_head(pooled)