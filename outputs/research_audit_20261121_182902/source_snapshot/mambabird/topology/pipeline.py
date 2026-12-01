# -*- coding: utf-8 -*-
"""
mambabird/topology/pipeline.py

拓扑特征提取完整流水线模块。

将以下三个步骤封装为统一的 TopologyPipeline 类，
提供从 LogMel 频谱图直接到拓扑嵌入向量的端到端接口：

    Step 1: LogMel Spectrogram (B, n_mels, T)
            ↓ persistent_homology.batch_compute_persistence_diagrams()
            Persistence Diagrams: List[Dict[int, ndarray]]（CPU，numpy）

    Step 2: Persistence Diagrams
            ↓ TopologicalRepresentationRegistry.create().convert_batch()
            Persistence Images: (B, n_dims, resolution, resolution)（GPU Tensor）

    Step 3: Persistence Images
            ↓ TopologyEncoder.forward()
            Topology Embeddings: (B, embed_dim)（GPU Tensor）

设计原则：
    - 本模块完全独立于训练流程，仅作为"特征提取工具"使用。
    - 支持单步调用（process()）和分步调用（extract_diagrams / to_images / to_embeddings），
      便于在实验中单独验证每个步骤的正确性和可视化。
    - 统一从配置字典构建，与项目其他模块的"配置驱动"原则保持一致。
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch
import torch.nn as nn

from mambabird.topology.persistent_homology import batch_compute_persistence_diagrams
from mambabird.topology.registry import TopologicalRepresentationRegistry, BaseTopologicalRepresentation
from mambabird.topology.topology_encoder import TopologyEncoder


class TopologyPipeline:
    """
    拓扑特征提取端到端流水线。

    使用示例：
        from mambabird.topology import TopologyPipeline
        from mambabird.utils.config_parser import load_yaml_config

        config = load_yaml_config("configs/topology/topology_v3.yaml")
        pipeline = TopologyPipeline(config["topology"])

        # logmel: (B, n_mels, T) 或 (B, 1, n_mels, T)
        embeddings = pipeline.process(logmel_features)
        # embeddings: (B, embed_dim)
    """

    def __init__(
        self,
        config: Dict[str, Any],
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        """
        参数：
            config: 拓扑模块的配置字典，对应 topology_v3.yaml 中的 topology 字段。
                    必须包含：persistent_homology / representation / topology_encoder 三个子字典。
            device: 推理所用设备（Tensor 计算和 TopologyEncoder 的 forward 在此设备上运行）。
                    若为 None，则自动检测（有 CUDA 则用 CUDA，否则用 CPU）。
        """
        self.config = config

        # 自动设备检测
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        elif isinstance(device, str):
            self.device = torch.device(device)
        else:
            self.device = device

        # ── Step 1 相关配置 ──
        self.ph_config: Dict[str, Any] = config.get("persistent_homology", {})
        self.homology_dims: List[int] = self.ph_config.get("homology_dims", [0, 1])

        # ── Step 2: 构建拓扑表示方式 ──
        repr_config: Dict[str, Any] = config.get("representation", {})
        repr_type: str = repr_config.pop("type", "persistence_image")
        self.representation: BaseTopologicalRepresentation = (
            TopologicalRepresentationRegistry.create(
                name=repr_type,
                config=repr_config,
            )
        )
        # 恢复 type 字段（config 是外部传入的可变字典，不应修改其内容）
        repr_config["type"] = repr_type

        # ── Step 3: 构建 TopologyEncoder ──
        encoder_config: Dict[str, Any] = config.get("topology_encoder", {})
        n_dims = len(self.homology_dims)
        self.encoder = TopologyEncoder(
            n_homology_dims=n_dims,
            image_resolution=repr_config.get("resolution", 32),
            embed_dim=encoder_config.get("embed_dim", 128),
            hidden_channels=encoder_config.get("hidden_channels", [32, 64]),
            dropout_rate=encoder_config.get("dropout_rate", 0.1),
        ).to(self.device)

        self.encoder.eval()  # V3阶段只做特征提取，不参与训练，默认eval模式

    # ──────────────────────────────────────────────────────────────────────────
    # 分步接口（用于调试、可视化、单步验证）
    # ──────────────────────────────────────────────────────────────────────────

    def extract_diagrams(
        self,
        logmel: Union[np.ndarray, torch.Tensor],
        verbose: bool = False,
    ) -> List[Dict[int, np.ndarray]]:
        """
        Step 1: LogMel → Persistence Diagrams。

        参数：
            logmel: 形状为 (B, n_mels, T) 或 (B, 1, n_mels, T) 的 LogMel 特征。
            verbose: 是否打印每个样本的计算进度。

        返回：
            长度为 B 的列表，每个元素为该样本的持续图字典 {dim → (n_bars, 2)}。
        """
        # 处理 (B, 1, n_mels, T) 格式
        if isinstance(logmel, torch.Tensor) and logmel.dim() == 4:
            logmel = logmel.squeeze(1)

        return batch_compute_persistence_diagrams(
            feature_maps=logmel,
            max_homology_dim=self.ph_config.get("max_homology_dim", max(self.homology_dims)),
            max_points=self.ph_config.get("max_points", 150),
            metric=self.ph_config.get("metric", "euclidean"),
            normalize_input=self.ph_config.get("normalize_input", True),
            clip_infinite=self.ph_config.get("clip_infinite", True),
            verbose=verbose,
        )

    def diagrams_to_images(
        self,
        diagrams_batch: List[Dict[int, np.ndarray]],
    ) -> torch.Tensor:
        """
        Step 2: Persistence Diagrams → Persistence Images。

        参数：
            diagrams_batch: extract_diagrams() 的返回值。

        返回：
            形状为 (B, n_dims, resolution, resolution) 的 GPU Tensor。
        """
        return self.representation.convert_batch(
            diagrams_batch=diagrams_batch,
            homology_dims=self.homology_dims,
            device=self.device,
        )

    @torch.no_grad()
    def images_to_embeddings(self, persistence_images: torch.Tensor) -> torch.Tensor:
        """
        Step 3: Persistence Images → Topology Embeddings。

        参数：
            persistence_images: diagrams_to_images() 的返回值，
                                形状为 (B, n_dims, resolution, resolution)。

        返回：
            形状为 (B, embed_dim) 的拓扑嵌入向量。
        """
        return self.encoder(persistence_images)

    # ──────────────────────────────────────────────────────────────────────────
    # 端到端接口（正常使用入口）
    # ──────────────────────────────────────────────────────────────────────────

    @torch.no_grad()
    def process(
        self,
        logmel: Union[np.ndarray, torch.Tensor],
        verbose: bool = False,
    ) -> torch.Tensor:
        """
        端到端流水线：LogMel Spectrogram → Topology Embedding。

        参数：
            logmel: 形状为 (B, n_mels, T) 或 (B, 1, n_mels, T) 的 LogMel 特征。
            verbose: 是否打印中间步骤的处理进度。

        返回：
            形状为 (B, embed_dim) 的拓扑嵌入向量（在 self.device 上）。
        """
        diagrams = self.extract_diagrams(logmel, verbose=verbose)
        images = self.diagrams_to_images(diagrams)
        embeddings = self.images_to_embeddings(images)
        return embeddings

    def save_encoder(self, save_path: Union[str, Path]) -> None:
        """
        保存 TopologyEncoder 的权重（用于预训练后的复用）。
        """
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.encoder.state_dict(), save_path)

    def load_encoder(self, load_path: Union[str, Path]) -> None:
        """
        加载已保存的 TopologyEncoder 权重。
        """
        load_path = Path(load_path)
        state_dict = torch.load(load_path, map_location=self.device)
        self.encoder.load_state_dict(state_dict)
        self.encoder.to(self.device)

    def get_embed_dim(self) -> int:
        """返回拓扑嵌入向量的维度，供下游融合模块使用。"""
        return self.encoder.get_output_dim()