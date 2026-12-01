# -*- coding: utf-8 -*-
"""
mambabird/backbone/mamba/audio_mamba.py
AudioMamba 骨干网络 - 使用官方 mamba_ssm 库
【V5修复】
  1. 修复 input_proj 懒加载导致的优化器遗漏问题（改为 __init__ 中固定创建）
  2. 移除重复注册的 input_proj，解决 checkpoint 多出 4 个 key 的问题
  3. 确保 forward 中输入维度匹配
"""

from typing import Any, Dict

import torch
import torch.nn as nn

from mambabird.backbone.base_backbone import BaseBackbone
from mamba_ssm import Mamba as SelectiveSSMBlock


class AudioMamba(BaseBackbone):
    def __init__(self, backbone_config: Dict[str, Any]) -> None:
        super().__init__()

        self.d_model = backbone_config["d_model"]
        n_layers = backbone_config["n_layers"]
        d_state = backbone_config.get("d_state", 16)
        d_conv = backbone_config.get("d_conv", 4)
        expand_factor = backbone_config.get("expand_factor", 2)
        num_classes = backbone_config["num_classes"]
        self.in_channels = backbone_config.get("in_channels", 1)
        
        # 你的 LogMel 前端输出是 (B, 1, 128, T)，所以频带数固定是 128
        # 如果未来换成其他前端，可以通过 backbone_config 传入 n_mels
        n_mels = backbone_config.get("n_mels", 128)
        feature_dim = self.in_channels * n_mels

        # 【核心修复】在 __init__ 中就创建好 input_proj，它一定会进入优化器
        self.input_proj = nn.Linear(feature_dim, self.d_model)

        self.mamba_layers = nn.ModuleList(
            [
                SelectiveSSMBlock(
                    d_model=self.d_model,
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=expand_factor,
                )
                for _ in range(n_layers)
            ]
        )

        self.layer_norms = nn.ModuleList(
            [nn.LayerNorm(self.d_model) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(self.d_model)
        self.dropout = nn.Dropout(0.1)
        self.classifier_head = nn.Linear(self.d_model, num_classes)

    def forward(
        self,
        features: torch.Tensor,
        return_embedding: bool = False,
    ) -> torch.Tensor:
        batch_size, channels, freq_bins, time_steps = features.shape

        # features: (B, 1, 128, T) -> (B, T, 128)
        x = features.permute(0, 3, 1, 2).contiguous()
        x = x.view(batch_size, time_steps, channels * freq_bins)

        # 直接调用，不需要再判断 None
        x = self.input_proj(x)

        for mamba_block, norm in zip(self.mamba_layers, self.layer_norms):
            residual = x
            x = norm(x)
            x = mamba_block(x)
            x = x + residual

        x = self.final_norm(x)
        x = self.dropout(x)
        pooled = x.mean(dim=1)

        if return_embedding:
            return pooled

        logits = self.classifier_head(pooled)
        return logits