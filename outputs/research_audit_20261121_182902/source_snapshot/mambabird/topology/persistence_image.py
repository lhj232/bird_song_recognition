# -*- coding: utf-8 -*-
"""
mambabird/topology/persistence_image.py

持续图像转换模块（Persistence Image）。

将 Persistence Diagram（出生-死亡点对集合）转换为固定尺寸的二维图像，
使得拓扑信息可以作为标准的 Tensor 输入后续神经网络编码器。

算法说明（Adams et al. 2017）：
    1. 坐标变换：(birth, death) → (birth, persistence)，其中 persistence = death - birth
       持续时间（persistence）越大的拓扑特征，越可能是信号本质结构而非噪声。
    2. 权重函数：w(p) = p（线性权重，给持续时间更长的特征赋予更大权重），
       也支持常数权重（w=1）和平方根权重（w=√p）。
    3. 高斯核：以每个 (birth, persistence) 点为中心放置 2D 高斯函数，
       在固定尺寸的网格上叠加所有高斯响应，得到连续的二维图像。
    4. 归一化（可选）：对图像除以最大值，使图像值域归一化到 [0, 1]。

输出格式：
    单样本单维度: (resolution, resolution) torch.Tensor
    批量多维度:   (B, n_dims, resolution, resolution) torch.Tensor，可直接输入CNN
"""

from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch


class PersistenceImageConverter:
    """
    Persistence Diagram → Persistence Image 转换器。

    该类不含可学习参数（非 nn.Module），作为纯数值计算工具，
    在 CPU 上完成计算后输出 torch.Tensor，支持手动指定目标 device。
    """

    _SUPPORTED_WEIGHT_TYPES = {"linear", "constant", "sqrt", "quadratic"}

    def __init__(
        self,
        resolution: int = 32,
        sigma: float = 0.15,
        birth_min: float = -2.5,
        birth_max: float = 2.5,
        persistence_min: float = 0.0,
        persistence_max: float = 3.5,
        weight_type: str = "linear",
        normalize_image: bool = True,
        eps: float = 1e-8,
    ) -> None:
        """
        参数：
            resolution: 输出图像的边长（输出形状为 resolution × resolution）。
            sigma: 高斯核的标准差。建议设置为网格步长的 1~2 倍，
                   即 sigma ≈ (birth_max - birth_min) / resolution * 1.5。
            birth_min / birth_max: 出生值（birth）的覆盖范围。
                   标准化点云后，birth 值通常分布在 [-2.5, 2.5] 区间内。
            persistence_min / persistence_max: 持续时间（persistence）的覆盖范围。
                   注意：persistence ≥ 0，超出上限的点会被计入边界网格格子。
            weight_type: 权重函数类型：
                   "linear"    → w(p) = p / persistence_max（线性，默认）
                   "constant"  → w(p) = 1
                   "sqrt"      → w(p) = √(p / persistence_max)
                   "quadratic" → w(p) = (p / persistence_max)²
            normalize_image: 是否将输出图像归一化到 [0, 1]。
            eps: 归一化时的数值稳定项，防止除零。
        """
        if weight_type not in self._SUPPORTED_WEIGHT_TYPES:
            raise ValueError(
                f"不支持的权重类型: {weight_type}，"
                f"可选: {self._SUPPORTED_WEIGHT_TYPES}"
            )

        self.resolution = resolution
        self.sigma = sigma
        self.birth_min = birth_min
        self.birth_max = birth_max
        self.persistence_min = persistence_min
        self.persistence_max = persistence_max
        self.weight_type = weight_type
        self.normalize_image = normalize_image
        self.eps = eps

        # 预计算固定网格（形状均为 (resolution,)）
        # X轴：出生值 (birth) 的离散化网格
        # Y轴：持续时间 (persistence) 的离散化网格
        self._birth_grid = np.linspace(birth_min, birth_max, resolution)
        self._persistence_grid = np.linspace(persistence_min, persistence_max, resolution)

        # 预计算高斯核归一化系数（2π σ²）
        self._gaussian_norm = 2.0 * np.pi * (sigma ** 2)

    # ──────────────────────────────────────────────────────────────────────────
    # 内部工具方法
    # ──────────────────────────────────────────────────────────────────────────

    def _weight_function(self, persistences: np.ndarray) -> np.ndarray:
        """
        计算每个持续同调 bar 的权重。
        持续时间越长的 bar，其对应的拓扑特征越可能是真实信号结构而非噪声。
        """
        p_norm = np.clip(persistences / max(self.persistence_max, self.eps), 0.0, 1.0)
        if self.weight_type == "linear":
            return p_norm
        elif self.weight_type == "constant":
            return np.ones_like(persistences)
        elif self.weight_type == "sqrt":
            return np.sqrt(p_norm)
        elif self.weight_type == "quadratic":
            return p_norm ** 2
        return p_norm  # fallback

    def _compute_image_numpy(self, diagram: np.ndarray) -> np.ndarray:
        """
        核心计算：将单个维度的持续图（n_bars, 2）转换为 (resolution, resolution) numpy 数组。

        参数：
            diagram: 已裁剪无穷值的 (n_bars, 2) birth-death 数组。

        返回：
            形状为 (resolution, resolution) 的持续图像。
        """
        image = np.zeros((self.resolution, self.resolution), dtype=np.float64)

        if len(diagram) == 0:
            return image

        # 过滤退化 bar（birth >= death）
        valid = diagram[:, 1] > diagram[:, 0]
        if not valid.any():
            return image
        diagram = diagram[valid]

        births = diagram[:, 0]               # (n_bars,)
        deaths = diagram[:, 1]               # (n_bars,)
        persistences = deaths - births        # (n_bars,)  ≥ 0

        # 权重向量：(n_bars,)
        weights = self._weight_function(persistences)

        # ── 向量化计算所有 bar 的 2D 高斯贡献 ──
        # birth_grid:       (resolution, 1)
        # births:           (1, n_bars)
        # diff_b^2:         (resolution, n_bars)
        diff_b_sq = (self._birth_grid[:, None] - births[None, :]) ** 2
        diff_p_sq = (self._persistence_grid[:, None] - persistences[None, :]) ** 2

        # gaussian_b: (resolution, n_bars), gaussian_p: (resolution, n_bars)
        gaussian_b = np.exp(-diff_b_sq / (2.0 * self.sigma ** 2))
        gaussian_p = np.exp(-diff_p_sq / (2.0 * self.sigma ** 2))

        # 外积 → (resolution, resolution, n_bars)
        # [birth_dim, persistence_dim, bar_idx]
        gaussian_2d = gaussian_b[:, None, :] * gaussian_p[None, :, :]

        # 加权求和 → (resolution, resolution)
        # weights: (n_bars,) → broadcast 到最后一维
        image = (gaussian_2d * weights[None, None, :]).sum(axis=-1)

        return image  # (resolution, resolution)

    # ──────────────────────────────────────────────────────────────────────────
    # 公开接口
    # ──────────────────────────────────────────────────────────────────────────

    def convert(
        self,
        diagram: np.ndarray,
        device: Union[torch.device, str] = "cpu",
    ) -> torch.Tensor:
        """
        将单维度持续图转换为持续图像 Tensor。

        参数：
            diagram: (n_bars, 2) 的 birth-death 数组（来自持续同调计算结果）。
            device: 输出 Tensor 所在的设备（"cpu" 或 "cuda"）。

        返回：
            形状为 (resolution, resolution) 的 torch.FloatTensor。
        """
        if isinstance(device, str):
            device = torch.device(device)

        image_np = self._compute_image_numpy(diagram)

        if self.normalize_image and image_np.max() > self.eps:
            image_np = image_np / image_np.max()

        return torch.tensor(image_np, dtype=torch.float32, device=device)

    def convert_multi_dim(
        self,
        diagram_dict: Dict[int, np.ndarray],
        homology_dims: List[int],
        device: Union[torch.device, str] = "cpu",
    ) -> torch.Tensor:
        """
        将多个同调维度的持续图转换为多通道持续图像 Tensor。

        参数：
            diagram_dict: {同调维度 → (n_bars, 2)} 字典，来自 compute_persistence_diagram()。
            homology_dims: 需要转换的同调维度列表（如 [0, 1] 表示 H0 和 H1）。
            device: 输出 Tensor 所在的设备。

        返回：
            形状为 (n_dims, resolution, resolution) 的 Tensor。
            第0个通道对应 homology_dims[0]，依此类推。
        """
        if isinstance(device, str):
            device = torch.device(device)

        n_dims = len(homology_dims)
        images = torch.zeros(n_dims, self.resolution, self.resolution, device=device)

        for dim_idx, dim in enumerate(homology_dims):
            diagram = diagram_dict.get(dim, np.zeros((0, 2), dtype=np.float64))
            images[dim_idx] = self.convert(diagram, device=device)

        return images  # (n_dims, resolution, resolution)

    def convert_batch(
        self,
        diagrams_batch: List[Dict[int, np.ndarray]],
        homology_dims: List[int],
        device: Union[torch.device, str] = "cpu",
    ) -> torch.Tensor:
        """
        批量将持续图转换为持续图像 Tensor（完整的批量接口）。

        参数：
            diagrams_batch: 长度为 B 的列表，每个元素为 {dim → (n_bars, 2)} 字典，
                            来自 batch_compute_persistence_diagrams() 的返回值。
            homology_dims: 需要转换的同调维度列表。
            device: 输出 Tensor 所在的设备。

        返回：
            形状为 (B, n_dims, resolution, resolution) 的 Tensor。
            可直接作为 TopologyEncoder.forward() 的输入。
        """
        if isinstance(device, str):
            device = torch.device(device)

        batch_size = len(diagrams_batch)
        n_dims = len(homology_dims)
        batch_images = torch.zeros(
            batch_size, n_dims, self.resolution, self.resolution, device=device
        )

        for b_idx, diagram_dict in enumerate(diagrams_batch):
            batch_images[b_idx] = self.convert_multi_dim(
                diagram_dict=diagram_dict,
                homology_dims=homology_dims,
                device=device,
            )

        return batch_images  # (B, n_dims, resolution, resolution)

    def get_output_shape(self, n_dims: int) -> Tuple[int, ...]:
        """
        返回输出 Tensor 的形状（不含 batch 维度），供外部模块（如 TopologyEncoder）
        在构建网络结构时推算各层尺寸。

        参数：
            n_dims: 使用的同调维度数量（即 len(homology_dims)）。

        返回：
            (n_dims, resolution, resolution)
        """
        return (n_dims, self.resolution, self.resolution)