# -*- coding: utf-8 -*-
"""
mambabird/topology/

拓扑特征提取模块包（V3新增，论文核心创新模块）。

本包完全独立，不依赖、不修改以下任何已有模块：
    - mambabird/data/       (Dataset)
    - mambabird/trainer/    (Trainer)
    - mambabird/evaluators/ (Evaluator)
    - mambabird/backbone/   (ResNet / AudioMamba)
    - mambabird/frontend/   (LogMel前端)

完整数据流：
    LogMel Spectrogram (B, n_mels, T)
    → persistent_homology: 持续同调计算 → Persistence Diagrams
    → persistence_image: 拓扑图像化    → Persistence Images (B, n_dims, H, W)
    → topology_encoder: 特征编码       → Topology Embedding (B, embed_dim)

对外暴露的核心接口：
    - compute_persistence_diagram()      : 单样本持续同调计算
    - batch_compute_persistence_diagrams(): 批量持续同调计算
    - PersistenceImageConverter          : Persistence Diagram → 固定尺寸图像
    - TopologyEncoder                    : 图像 → 拓扑嵌入向量（nn.Module）
    - TopologyPipeline                   : 端到端完整流水线
    - TopologicalRepresentationRegistry  : 工厂注册器
"""

from mambabird.topology.persistent_homology import (
    compute_persistence_diagram,
    batch_compute_persistence_diagrams,
)
from mambabird.topology.persistence_image import PersistenceImageConverter
from mambabird.topology.topology_encoder import TopologyEncoder
from mambabird.topology.registry import TopologicalRepresentationRegistry
from mambabird.topology.pipeline import TopologyPipeline

__all__ = [
    "compute_persistence_diagram",
    "batch_compute_persistence_diagrams",
    "PersistenceImageConverter",
    "TopologyEncoder",
    "TopologicalRepresentationRegistry",
    "TopologyPipeline",
]