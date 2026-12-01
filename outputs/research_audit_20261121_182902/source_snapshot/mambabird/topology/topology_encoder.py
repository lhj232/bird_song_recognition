# -*- coding: utf-8 -*-
"""
mambabird/topology/topology_encoder.py

拓扑特征编码器模块（Topology Feature Encoder）。

将持续图像（Persistence Image）编码为固定维度的拓扑嵌入向量（Topology Embedding），
输出可与声学骨干网络（AudioMamba/ResNet）的输出特征进行拼接或融合，
用于后续的拓扑增强分类实验（V4阶段计划接入训练循环）。

网络架构设计说明：
    输入:  (B, n_dims, resolution, resolution)
           n_dims  = 使用的同调维度数量（如2表示H0和H1）
           resolution = 持续图像边长（如32）

    处理:  小型CNN → 空间特征提取
            ↓
           自适应平均池化 → 尺寸无关的全局特征
            ↓
           全连接层 → 降维到目标嵌入维度
            ↓
           LayerNorm → 稳定后续融合

    输出:  (B, embed_dim) 拓扑嵌入向量

设计原则：
    1. 仅接收持续图像 Tensor 作为输入，不依赖任何音频/声学模块。
    2. 作为独立的 nn.Module，可被优化器正常训练（V4计划接入时直接添加到优化器参数组）。
    3. 网络参数量故意保持轻量级（CNN层+FC层共约200K参数），
       避免拓扑编码器本身引入过多计算开销，保持"拓扑特征辅助增强"的定位。
"""

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """
    基础卷积块：Conv2d → BatchNorm2d → ReLU → MaxPool2d。
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        pool_size: int = 2,
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=kernel_size // 2),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=pool_size, stride=pool_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class TopologyEncoder(nn.Module):
    """
    拓扑特征编码器：将持续图像编码为拓扑嵌入向量。

    输入：  (B, n_homology_dims, image_resolution, image_resolution)
    输出：  (B, embed_dim)
    """

    def __init__(
        self,
        n_homology_dims: int = 2,
        image_resolution: int = 32,
        embed_dim: int = 128,
        hidden_channels: Optional[List[int]] = None,
        dropout_rate: float = 0.1,
    ) -> None:
        """
        参数：
            n_homology_dims: 输入持续图像的通道数，等于使用的同调维度数量
                             （如同时使用H0和H1时，n_homology_dims=2）。
            image_resolution: 持续图像的边长（须与 PersistenceImageConverter 的
                              resolution 参数保持一致）。
            embed_dim: 输出拓扑嵌入向量的维度。
            hidden_channels: CNN各层的输出通道数列表。
                             默认 [32, 64]，表示使用2层卷积块，
                             通道数分别为32和64。
            dropout_rate: 全连接层前的 Dropout 比率，防止过拟合。
        """
        super().__init__()

        self.n_homology_dims = n_homology_dims
        self.image_resolution = image_resolution
        self.embed_dim = embed_dim

        if hidden_channels is None:
            hidden_channels = [32, 64]

        # ── 构建 CNN 特征提取层 ──
        conv_blocks: List[nn.Module] = []
        in_ch = n_homology_dims
        for out_ch in hidden_channels:
            conv_blocks.append(ConvBlock(in_channels=in_ch, out_channels=out_ch))
            in_ch = out_ch
        self.conv_backbone = nn.Sequential(*conv_blocks)

        # ── 自适应平均池化 → 统一到固定尺寸，使网络对 resolution 的轻微变化鲁棒 ──
        # 最终池化到 (in_ch, 4, 4)，无论中间尺寸如何变化
        self.adaptive_pool = nn.AdaptiveAvgPool2d(output_size=(4, 4))

        # ── 计算全连接层的输入维度 ──
        flatten_dim = in_ch * 4 * 4

        # ── 全连接分类头 ──
        self.fc_head = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(flatten_dim, embed_dim * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(embed_dim * 2, embed_dim),
        )

        # ── 最终归一化：LayerNorm 保证嵌入向量各维度量级一致 ──
        self.output_norm = nn.LayerNorm(embed_dim)

        # ── 权重初始化 ──
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """
        使用 Kaiming 初始化卷积权重，Xavier 初始化线性权重，
        保证训练初始阶段梯度信号正常传播。
        """
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, persistence_images: torch.Tensor) -> torch.Tensor:
        """
        前向推理：持续图像 → 拓扑嵌入向量。

        参数：
            persistence_images: 形状为 (B, n_homology_dims, H, W) 的持续图像 Tensor。
                                H 和 W 应与初始化时的 image_resolution 一致，
                                由于存在 AdaptiveAvgPool2d，轻微尺寸偏差也可正常处理。

        返回：
            形状为 (B, embed_dim) 的拓扑嵌入向量。
        """
        # Step 1: CNN特征提取
        # (B, n_dims, H, W) → (B, last_channel, H', W')
        x = self.conv_backbone(persistence_images)

        # Step 2: 自适应池化 → (B, last_channel, 4, 4)
        x = self.adaptive_pool(x)

        # Step 3: 展平 → (B, flatten_dim)
        x = x.flatten(start_dim=1)

        # Step 4: 全连接头 → (B, embed_dim)
        x = self.fc_head(x)

        # Step 5: LayerNorm → (B, embed_dim)
        x = self.output_norm(x)

        return x

    def get_output_dim(self) -> int:
        """返回嵌入向量维度，供下游融合模块使用。"""
        return self.embed_dim

    @torch.no_grad()
    def encode(self, persistence_images: torch.Tensor) -> torch.Tensor:
        """
        推理模式的编码接口（自动进入eval模式，不记录梯度）。
        适合在离线特征提取（非训练阶段）时调用。
        """
        was_training = self.training
        self.eval()
        embedding = self.forward(persistence_images)
        if was_training:
            self.train()
        return embedding