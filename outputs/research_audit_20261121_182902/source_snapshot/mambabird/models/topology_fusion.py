# -*- coding: utf-8 -*-
"""
mambabird/models/topology_fusion.py

V4 核心模型：Topology Feature Fusion Model（V4新增）。

完整数据流：
    waveform (B, num_samples)
        ↓
    LogMelFrontend → (B, 1, n_mels, T)
        ↓
    AudioMamba(return_embedding=True) → (B, audio_embed_dim=256)
        │
        │   topology_embedding (B, topology_dim=128)
        │   由 Trainer 从 TopologyCache 读取后传入 forward()
        │
        └────────── Concatenate → (B, 384)
                         ↓
                     FusionMLP
                         ↓
                    (B, num_classes)

接口设计原则（用户确认）：
    - forward(waveform, topology_embedding=None)
    - Model 不持有 TopologyCache，不知道 filename、cache_dir 等数据层细节
    - Trainer 负责读取 cache 并传入 topology_embedding
    - use_topology=False 时完全等价于 V2 AudioMamba，topology_embedding 参数被忽略

实验模式：
    A. use_topology=False: AudioMamba → classifier_head（等价V2）
    B. use_topology=True:  AudioMamba embedding + topology embedding → FusionMLP
"""

from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from mambabird.backbone.mamba.audio_mamba import AudioMamba
from mambabird.frontend.base_frontend import BaseFrontend
from mambabird.frontend.registry import build_frontend
from mambabird.backbone.registry import build_backbone
from mambabird.utils.logger import get_logger

logger = get_logger(__name__)


class FusionMLP(nn.Module):
    """
    特征融合 MLP：将 audio embedding + topology embedding 的拼接向量映射到类别 logits。

    结构：
        Linear(audio_dim + topology_dim, hidden_dim)
        → GELU
        → Dropout
        → Linear(hidden_dim, num_classes)
    """

    def __init__(
        self,
        audio_dim: int,
        topology_dim: int,
        hidden_dim: int,
        num_classes: int,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()

        fusion_input_dim = audio_dim + topology_dim

        self.mlp = nn.Sequential(
            nn.Linear(fusion_input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, num_classes),
        )

        # 权重初始化
        for m in self.mlp.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, audio_emb: torch.Tensor, topo_emb: torch.Tensor) -> torch.Tensor:
        """
        参数：
            audio_emb: (B, audio_dim)
            topo_emb:  (B, topology_dim)

        返回：
            (B, num_classes) logits
        """
        fused = torch.cat([audio_emb, topo_emb], dim=1)  # (B, audio_dim + topology_dim)
        return self.mlp(fused)


class TopologyFusionModel(nn.Module):
    """
    V4 核心模型：AudioMamba + TopologyEmbedding 特征级融合。

    对外接口（与 BirdSoundClassifier 兼容）：
        forward(waveform, topology_embedding=None) → logits
    """

    def __init__(
        self,
        frontend: BaseFrontend,
        audio_encoder: AudioMamba,
        num_classes: int,
        audio_embed_dim: int,
        topology_dim: int,
        fusion_hidden_dim: int,
        fusion_dropout: float,
        use_topology: bool = True,
    ) -> None:
        """
        参数：
            frontend:         已构建的声学前端（LogMelFrontend等）
            audio_encoder:    已构建的 AudioMamba 实例
            num_classes:      分类类别数
            audio_embed_dim:  AudioMamba 输出的 embedding 维度（d_model，通常为256）
            topology_dim:     Topology embedding 维度（通常为128）
            fusion_hidden_dim:FusionMLP 中间层维度
            fusion_dropout:   FusionMLP Dropout 比率
            use_topology:     是否启用拓扑融合
                - False: 等价于V2 AudioMamba（直接用audio_encoder内置classifier_head）
                - True:  AudioMamba embedding + topology embedding → FusionMLP
        """
        super().__init__()

        self.frontend = frontend
        self.audio_encoder = audio_encoder
        self.use_topology = use_topology
        self.audio_embed_dim = audio_embed_dim
        self.topology_dim = topology_dim
        self.num_classes = num_classes

        if use_topology:
            # V4分支：FusionMLP 替代 AudioMamba 内置的 classifier_head
            self.fusion_mlp = FusionMLP(
                audio_dim=audio_embed_dim,
                topology_dim=topology_dim,
                hidden_dim=fusion_hidden_dim,
                num_classes=num_classes,
                dropout=fusion_dropout,
            )
            logger.info(
                f"TopologyFusionModel 初始化完成 [use_topology=True]\n"
                f"  audio_embed_dim : {audio_embed_dim}\n"
                f"  topology_dim    : {topology_dim}\n"
                f"  fusion_input    : {audio_embed_dim + topology_dim}\n"
                f"  fusion_hidden   : {fusion_hidden_dim}\n"
                f"  num_classes     : {num_classes}"
            )
        else:
            # V2等价分支：不需要 FusionMLP
            self.fusion_mlp = None
            logger.info(
                f"TopologyFusionModel 初始化完成 [use_topology=False，等价V2]\n"
                f"  audio_embed_dim : {audio_embed_dim}\n"
                f"  num_classes     : {num_classes}"
            )

    def forward(
        self,
        waveform: torch.Tensor,
        topology_embedding: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        前向推理。

        参数：
            waveform: (B, num_samples) 原始波形张量。
            topology_embedding: 【V4参数，Trainer从cache读取后传入】
                - use_topology=True 时必须提供: (B, topology_dim) Tensor
                - use_topology=False 时忽略此参数（传 None 即可）

        返回：
            (B, num_classes) logits
        """
        # Step 1: 声学特征提取
        acoustic_features = self.frontend(waveform)  # (B, 1, n_mels, T)

        # Step 2: 根据 use_topology 选择分支
        if not self.use_topology:
            # ── V2等价分支：直接用 AudioMamba 内置 classifier_head ──
            logits = self.audio_encoder(acoustic_features, return_embedding=False)
            return logits

        # ── V4融合分支 ──
        if topology_embedding is None:
            raise ValueError(
                "use_topology=True 时，forward() 必须传入 topology_embedding 参数。\n"
                "请在 TopologyFusionTrainer 的 train_one_epoch() 中，\n"
                "通过 TopologyCache.get_batch(filenames) 获取后传入。"
            )

        # Step 3: 获取 AudioMamba 中间 embedding（B, audio_embed_dim）
        audio_emb = self.audio_encoder(acoustic_features, return_embedding=True)

        # Step 4: 确保 topology_embedding 在正确的设备上
        if topology_embedding.device != audio_emb.device:
            topology_embedding = topology_embedding.to(audio_emb.device)

        # Step 5: FusionMLP → (B, num_classes)
        logits = self.fusion_mlp(audio_emb, topology_embedding)
        return logits

    def get_audio_embedding(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        获取纯音频 embedding（不含拓扑），用于可视化/分析。
        返回: (B, audio_embed_dim)
        """
        acoustic_features = self.frontend(waveform)
        return self.audio_encoder(acoustic_features, return_embedding=True)


def build_topology_fusion_model(
    config: Dict[str, Any],
    num_classes: int,
) -> TopologyFusionModel:
    """
    从配置字典构建 TopologyFusionModel 的工厂函数。

    参数：
        config: 完整实验配置字典（v4_topology_fusion.yaml）
        num_classes: 由数据集动态解析的类别数

    返回：
        TopologyFusionModel 实例
    """
    frontend_cfg = config["frontend"]
    backbone_cfg = config["backbone"]
    model_cfg    = config["model"]
    train_cfg    = config["train"]

    data_cfg    = config["data"]
    sample_rate = data_cfg["sample_rate"]

    use_topology   = model_cfg.get("use_topology", True)
    audio_embed_dim = model_cfg.get("audio_embed_dim", 256)
    topology_dim    = model_cfg.get("topology_dim", 128)
    fusion_cfg      = model_cfg.get("fusion", {})
    fusion_hidden   = fusion_cfg.get("hidden_dim", 256)
    fusion_dropout  = fusion_cfg.get("dropout", 0.2)

    # 注入 num_classes 到 backbone 配置
    backbone_cfg = dict(backbone_cfg)  # 不修改原始 config
    backbone_cfg["num_classes"] = num_classes

    # 构建前端
    frontend = build_frontend(frontend_cfg, sample_rate=sample_rate)

    # 构建 AudioMamba（通过现有注册器，保证与V2完全一致）
    audio_encoder = build_backbone(backbone_cfg)

    # 可选：加载 V2 预训练权重
    v2_checkpoint_path = model_cfg.get("v2_checkpoint_path", None)
    if v2_checkpoint_path is not None:
        v2_ckpt_path = Path(v2_checkpoint_path)
        if v2_ckpt_path.exists():
            logger.info(f"正在从 V2 checkpoint 加载 AudioMamba 权重: {v2_ckpt_path}")
            checkpoint = torch.load(v2_ckpt_path, map_location="cpu")

            # V2 checkpoint 中 model_state_dict 来自 BirdSoundClassifier，
            # 其中 backbone 对应的 key 前缀为 "backbone."
            state_dict = checkpoint.get("model_state_dict", checkpoint)
            backbone_state = {
                k.replace("backbone.", "", 1): v
                for k, v in state_dict.items()
                if k.startswith("backbone.")
            }
            if backbone_state:
                missing, unexpected = audio_encoder.load_state_dict(
                    backbone_state, strict=False
                )
                logger.info(
                    f"AudioMamba 权重加载完成。\n"
                    f"  缺失 key: {len(missing)}\n"
                    f"  多余 key: {len(unexpected)}"
                )
            else:
                logger.warning(
                    "V2 checkpoint 中未找到 'backbone.' 前缀的 key，"
                    "AudioMamba 将使用随机初始化权重。"
                )
        else:
            logger.warning(
                f"V2 checkpoint 路径不存在: {v2_ckpt_path}，"
                f"AudioMamba 将使用随机初始化权重。"
            )

    model = TopologyFusionModel(
        frontend=frontend,
        audio_encoder=audio_encoder,
        num_classes=num_classes,
        audio_embed_dim=audio_embed_dim,
        topology_dim=topology_dim,
        fusion_hidden_dim=fusion_hidden,
        fusion_dropout=fusion_dropout,
        use_topology=use_topology,
    )

    return model