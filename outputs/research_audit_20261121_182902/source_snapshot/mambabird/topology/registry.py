# -*- coding: utf-8 -*-
"""
mambabird/topology/registry.py

拓扑表示方式注册器模块（工厂模式）。

本模块定义了所有拓扑表示方式的抽象基类（BaseTopologicalRepresentation），
以及工厂类（TopologicalRepresentationRegistry）。

目前已实现：
    "persistence_image" → PersistenceImageRepresentation（基于 PersistenceImageConverter）

预留（未来版本实现）：
    "persistence_landscape" → PersistenceLandscapeRepresentation
        将持续图转换为持续景观（Persistence Landscape）：
        一组分段线性函数，对各 bar 进行排序后叠加，
        优势：对噪声更鲁棒，有良好的统计性质（支持均值/方差计算）。
    "persistence_entropy" → PersistenceEntropyRepresentation
        将持续图转换为持续熵（Persistence Entropy）：
        基于 Shannon 熵度量拓扑复杂度，输出标量，
        优势：极度紧凑，适合作为额外特征融合到分类损失中。
    "silhouette" → SilhouetteRepresentation
        将持续图转换为持续轮廓（Silhouette）：
        各 bar 的权重平均轮廓函数，介于PI和PL之间，
        优势：对 outlier bar 不敏感。

扩展方法（新增拓扑表示时只需两步）：
    1. 继承 BaseTopologicalRepresentation 实现 convert() 和 get_output_shape()。
    2. 调用 TopologicalRepresentationRegistry.register("your_name", YourClass)。
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple, Type

import numpy as np
import torch

from mambabird.topology.persistence_image import PersistenceImageConverter


# ─────────────────────────────────────────────────────────────────────────────
# 抽象基类
# ─────────────────────────────────────────────────────────────────────────────

class BaseTopologicalRepresentation(ABC):
    """
    拓扑表示方式抽象基类。

    所有将 Persistence Diagram 转换为固定尺寸 Tensor 的表示方式
    （Persistence Image / Landscape / Entropy / Silhouette 等）
    都必须继承该基类并实现以下两个方法。
    """

    @abstractmethod
    def convert(
        self,
        diagram_dict: Dict[int, np.ndarray],
        homology_dims: List[int],
        device: torch.device,
    ) -> torch.Tensor:
        """
        将持续图字典转换为固定尺寸的 Tensor。

        参数：
            diagram_dict: {同调维度 → (n_bars, 2) birth-death 数组} 字典，
                          来自 compute_persistence_diagram() 的返回值。
            homology_dims: 需要转换的同调维度列表（如 [0, 1]）。
            device: 输出 Tensor 所在设备。

        返回：
            固定尺寸的 Tensor（具体形状由各子类实现决定）。
        """
        raise NotImplementedError

    @abstractmethod
    def convert_batch(
        self,
        diagrams_batch: List[Dict[int, np.ndarray]],
        homology_dims: List[int],
        device: torch.device,
    ) -> torch.Tensor:
        """
        批量将持续图字典列表转换为批量 Tensor。

        参数：
            diagrams_batch: 长度为 B 的列表，每个元素为 {dim → (n_bars, 2)} 字典。
            homology_dims: 需要转换的同调维度列表。
            device: 输出 Tensor 所在设备。

        返回：
            形状为 (B, ...) 的批量 Tensor。
        """
        raise NotImplementedError

    @abstractmethod
    def get_output_shape(self, n_dims: int) -> Tuple[int, ...]:
        """
        返回输出 Tensor 的形状（不含 batch 维度）。
        供 TopologyEncoder 在初始化时推算全连接层的输入维度。
        """
        raise NotImplementedError

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "BaseTopologicalRepresentation":
        """从配置字典构建实例（子类可选择覆盖实现，工厂默认调用此方法）。"""
        return cls(**config)


# ─────────────────────────────────────────────────────────────────────────────
# 已实现的拓扑表示：Persistence Image
# ─────────────────────────────────────────────────────────────────────────────

class PersistenceImageRepresentation(BaseTopologicalRepresentation):
    """
    基于 PersistenceImageConverter 的持续图像表示方式。
    将 Persistence Diagram 转换为固定尺寸的 2D 图像 Tensor。
    """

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
    ) -> None:
        self._converter = PersistenceImageConverter(
            resolution=resolution,
            sigma=sigma,
            birth_min=birth_min,
            birth_max=birth_max,
            persistence_min=persistence_min,
            persistence_max=persistence_max,
            weight_type=weight_type,
            normalize_image=normalize_image,
        )

    def convert(
        self,
        diagram_dict: Dict[int, np.ndarray],
        homology_dims: List[int],
        device: torch.device,
    ) -> torch.Tensor:
        """
        返回: (n_dims, resolution, resolution)
        """
        return self._converter.convert_multi_dim(
            diagram_dict=diagram_dict,
            homology_dims=homology_dims,
            device=device,
        )

    def convert_batch(
        self,
        diagrams_batch: List[Dict[int, np.ndarray]],
        homology_dims: List[int],
        device: torch.device,
    ) -> torch.Tensor:
        """
        返回: (B, n_dims, resolution, resolution)
        """
        return self._converter.convert_batch(
            diagrams_batch=diagrams_batch,
            homology_dims=homology_dims,
            device=device,
        )

    def get_output_shape(self, n_dims: int) -> Tuple[int, ...]:
        return self._converter.get_output_shape(n_dims)


# ─────────────────────────────────────────────────────────────────────────────
# 预留拓扑表示（Stub，尚未实现，调用时抛出 NotImplementedError 并给出提示）
# ─────────────────────────────────────────────────────────────────────────────

class PersistenceLandscapeRepresentation(BaseTopologicalRepresentation):
    """
    持续景观（Persistence Landscape）表示方式（预留，V4实现）。
    输出形状: (n_dims, n_landscapes, resolution)
    """

    def __init__(self, **kwargs: Any) -> None:
        raise NotImplementedError(
            "PersistenceLandscapeRepresentation 尚未实现，计划在 V4 版本中接入。"
            "如需使用，请先实现该类或使用 'persistence_image' 表示方式。"
        )

    def convert(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        raise NotImplementedError

    def convert_batch(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        raise NotImplementedError

    def get_output_shape(self, n_dims: int) -> Tuple[int, ...]:
        raise NotImplementedError


class PersistenceEntropyRepresentation(BaseTopologicalRepresentation):
    """
    持续熵（Persistence Entropy）表示方式（预留，V4实现）。
    输出形状: (n_dims,) — 每个维度一个标量熵值
    """

    def __init__(self, **kwargs: Any) -> None:
        raise NotImplementedError(
            "PersistenceEntropyRepresentation 尚未实现，计划在 V4 版本中接入。"
        )

    def convert(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        raise NotImplementedError

    def convert_batch(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        raise NotImplementedError

    def get_output_shape(self, n_dims: int) -> Tuple[int, ...]:
        raise NotImplementedError


class SilhouetteRepresentation(BaseTopologicalRepresentation):
    """
    持续轮廓（Silhouette）表示方式（预留，V4实现）。
    输出形状: (n_dims, resolution)
    """

    def __init__(self, **kwargs: Any) -> None:
        raise NotImplementedError(
            "SilhouetteRepresentation 尚未实现，计划在 V4 版本中接入。"
        )

    def convert(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        raise NotImplementedError

    def convert_batch(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        raise NotImplementedError

    def get_output_shape(self, n_dims: int) -> Tuple[int, ...]:
        raise NotImplementedError


# ─────────────────────────────────────────────────────────────────────────────
# 工厂注册器
# ─────────────────────────────────────────────────────────────────────────────

class TopologicalRepresentationRegistry:
    """
    拓扑表示方式工厂注册器。

    使用方式：
        # 创建已注册的表示方式实例
        repr_inst = TopologicalRepresentationRegistry.create(
            name="persistence_image",
            config={"resolution": 32, "sigma": 0.15, ...}
        )

        # 注册新的表示方式（扩展时使用）
        TopologicalRepresentationRegistry.register("my_repr", MyRepresentation)

        # 查看已注册类型
        print(TopologicalRepresentationRegistry.available())
    """

    # 类型名 → 表示方式类 的注册表
    _registry: Dict[str, Type[BaseTopologicalRepresentation]] = {
        "persistence_image": PersistenceImageRepresentation,
        # 下面三项已注册但实例化时会抛出 NotImplementedError，
        # 保留注册信息是为了让 available() 显示完整的可扩展性
        "persistence_landscape": PersistenceLandscapeRepresentation,
        "persistence_entropy": PersistenceEntropyRepresentation,
        "silhouette": SilhouetteRepresentation,
    }

    @classmethod
    def register(
        cls,
        name: str,
        representation_cls: Type[BaseTopologicalRepresentation],
    ) -> None:
        """
        注册新的拓扑表示方式。

        参数：
            name: 表示方式名称（字符串，不区分大小写）。
            representation_cls: BaseTopologicalRepresentation 的子类。
        """
        name_lower = name.lower()
        if name_lower in cls._registry:
            import warnings
            warnings.warn(
                f"拓扑表示方式 '{name_lower}' 已存在，将被覆盖。",
                UserWarning,
                stacklevel=2,
            )
        cls._registry[name_lower] = representation_cls

    @classmethod
    def create(
        cls,
        name: str,
        config: Optional[Dict[str, Any]] = None,
    ) -> BaseTopologicalRepresentation:
        """
        根据名称和配置字典，构建对应的拓扑表示方式实例。

        参数：
            name: 表示方式名称（如 "persistence_image"）。
            config: 传给对应类构造函数的关键字参数字典（若为 None 则使用默认参数）。

        返回：
            对应的 BaseTopologicalRepresentation 子类实例。

        异常：
            KeyError: 当 name 未在注册表中时抛出。
        """
        name_lower = name.lower()
        if name_lower not in cls._registry:
            raise KeyError(
                f"未知的拓扑表示方式: '{name}'，"
                f"当前已注册（含预留）: {cls.available()}"
            )

        representation_cls = cls._registry[name_lower]
        cfg = config or {}
        return representation_cls(**cfg)

    @classmethod
    def available(cls) -> List[str]:
        """返回所有已注册的拓扑表示方式名称列表（含预留项）。"""
        return list(cls._registry.keys())

    @classmethod
    def available_implemented(cls) -> List[str]:
        """返回当前已完整实现（可直接使用）的拓扑表示方式名称列表。"""
        implemented = []
        for name, cls_ in cls._registry.items():
            try:
                # 尝试用空参数实例化，若抛出 NotImplementedError 则跳过
                cls_()
                implemented.append(name)
            except NotImplementedError:
                pass
            except Exception:
                # 其他异常（如参数缺失）说明类本身存在但需要参数，视为已实现
                implemented.append(name)
        return implemented