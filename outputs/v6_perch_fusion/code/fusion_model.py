# -*- coding: utf-8 -*-
"""MambaBird-PerchFusion 与 Perch-MLP 的模型定义（特征级融合，两路编码器冻结）。"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PerchMLP(nn.Module):
    """基线：Perch 1536 维嵌入 → MLP → 182 类。"""

    def __init__(self, in_dim: int = 1536, hidden: int = 512, num_classes: int = 182,
                 dropout: float = 0.3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, perch: torch.Tensor) -> torch.Tensor:
        return self.net(perch)


class PerchFusionHead(nn.Module):
    """MambaBird-PerchFusion：Mamba 特征 + Perch 冻结嵌入，经投影与门控融合后分类。

    - Mamba 分支：V5-FA2 主干 pooled 特征（128 维，编码器冻结，不参与训练）
    - Perch 分支：Perch v2 embedding（1536 维，编码器冻结）
    - 投影：各自 Linear + LayerNorm + GELU → d 维
    - 门控：sigmoid/softmax 学习两路权重（每样本一组权重）
    - 融合：加权和 + 残差投影
    """

    def __init__(self, mamba_dim: int = 128, perch_dim: int = 1536, d: int = 256,
                 num_classes: int = 182, dropout: float = 0.2) -> None:
        super().__init__()
        self.mamba_proj = nn.Sequential(nn.LayerNorm(mamba_dim), nn.Linear(mamba_dim, d), nn.GELU())
        self.perch_proj = nn.Sequential(nn.LayerNorm(perch_dim), nn.Linear(perch_dim, d), nn.GELU())
        self.gate = nn.Sequential(nn.Linear(2 * d, 2), nn.Softmax(dim=-1))
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(d, num_classes)
        self.last_gate: torch.Tensor | None = None

    def forward(self, mamba: torch.Tensor, perch: torch.Tensor) -> torch.Tensor:
        hm = self.mamba_proj(mamba)
        hp = self.perch_proj(perch)
        w = self.gate(torch.cat([hm, hp], dim=-1))          # (B,2)
        z = w[:, 0:1] * hm + w[:, 1:2] * hp
        self.last_gate = w.detach()
        return self.head(self.drop(z))
