# -*- coding: utf-8 -*-
"""
mambabird/topology/persistent_homology.py

持续同调计算模块（Persistent Homology）。
使用 Ripser 库计算 Vietoris-Rips 复形的持续同调，
将声学特征图转化为拓扑描述子（Persistence Diagram）。

核心思想：
    将 LogMel 频谱图的每一个时间帧视为 n_mels 维空间中的一个点，
    构成点云（Point Cloud）：
        频谱图 (n_mels, T) → 点云 (T', n_mels)，其中 T' ≤ max_points
    在点云上计算 Vietoris-Rips 持续同调，得到：
        H0: 连通分量的"出生-消亡"对（刻画频谱在时间维度的聚类结构）
        H1: 拓扑环的"出生-消亡"对（刻画频谱在时间维度的循环/周期结构）
    这两类拓扑不变量对环境噪声具有天然的几何鲁棒性，
    是本项目"拓扑特征增强"的数学基础。

依赖：
    ripser >= 0.6.4
    numpy  >= 1.24.0
    scikit-learn（StandardScaler，用于点云归一化）
"""

import warnings
from typing import Dict, List, Optional, Union

import numpy as np
import torch

try:
    from ripser import ripser as _ripser_fn
    _RIPSER_AVAILABLE = True
except ImportError:
    _RIPSER_AVAILABLE = False
    warnings.warn(
        "ripser 未安装。请执行 `pip install ripser` 以使用拓扑特征提取功能。"
        "在 ripser 安装前，compute_persistence_diagram 将返回空图。",
        ImportWarning,
        stacklevel=2,
    )

try:
    from sklearn.preprocessing import StandardScaler
    _SKLEARN_AVAILABLE = True
except ImportError:
    _SKLEARN_AVAILABLE = False


# ─────────────────────────────────────────────────────────────────────────────
# 内部工具函数
# ─────────────────────────────────────────────────────────────────────────────

def _to_numpy_2d(feature_map: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
    """
    将输入特征图统一转换为 2D numpy 数组 (n_mels, T)。
    支持以下输入格式：
        - torch.Tensor: (n_mels, T) / (1, n_mels, T) / (T, n_mels)（自动推断）
        - np.ndarray:   同上格式
    """
    if isinstance(feature_map, torch.Tensor):
        arr = feature_map.detach().cpu().numpy().astype(np.float64)
    else:
        arr = np.asarray(feature_map, dtype=np.float64)

    # 处理带通道维度的输入: (1, n_mels, T) → (n_mels, T)
    if arr.ndim == 3:
        if arr.shape[0] == 1:
            arr = arr.squeeze(0)
        else:
            raise ValueError(
                f"不支持的特征图形状: {arr.shape}，"
                f"期望 (n_mels, T) 或 (1, n_mels, T)"
            )

    if arr.ndim != 2:
        raise ValueError(
            f"特征图必须为 2D 数组，实际形状: {arr.shape}"
        )

    return arr


def _spectrogram_to_point_cloud(
    feature_map_2d: np.ndarray,
    max_points: int,
    n_pca_components: int = 15,  # ← 新增参数
) -> np.ndarray:
    """
    将频谱图转换为点云，用于 Vietoris-Rips 持续同调计算。
    """
    # (n_mels, T) → (T, n_mels)，每个时间帧是一个点
    point_cloud = feature_map_2d.T  # (T, n_mels)
    n_time_frames = point_cloud.shape[0]

    if n_time_frames > max_points:
        indices = np.linspace(0, n_time_frames - 1, max_points, dtype=int)
        point_cloud = point_cloud[indices]

    # ← 新增：PCA降维
    if point_cloud.shape[1] > n_pca_components:
        try:
            from sklearn.decomposition import PCA
            pca = PCA(n_components=n_pca_components)
            point_cloud = pca.fit_transform(point_cloud)
        except ImportError:
            pass  # 如果没有sklearn，跳过降维

    return point_cloud

def _normalize_point_cloud(point_cloud: np.ndarray) -> np.ndarray:
    """
    对点云进行标准化（零均值单位方差），
    保证不同音频样本之间的持续同调在相同尺度上可比较。

    参数：
        point_cloud: (N, d) 点云数组。

    返回：
        标准化后的 (N, d) 点云数组。若 sklearn 不可用，则直接返回原始点云。
    """
    if not _SKLEARN_AVAILABLE or point_cloud.shape[0] <= 1:
        return point_cloud

    scaler = StandardScaler()
    return scaler.fit_transform(point_cloud)


def _clip_infinite_death_values(
    diagram: np.ndarray,
    clip_value: Optional[float] = None,
) -> np.ndarray:
    """
    将持续同调图中"永不消亡"的拓扑特征（death = +∞）替换为有限值，
    以便后续持续图像计算中的高斯核能正常计算。

    处理策略：
        - 若存在有限死亡值：将无穷死亡值替换为 max(有限死亡值) * 1.1
        - 若全部为无穷死亡值：将其替换为 max(出生值) + 1.0
        - 若 clip_value 显式指定：直接使用该值

    参数：
        diagram: (n_points, 2) 的出生-死亡数组，死亡值可能含 np.inf。
        clip_value: 显式指定的有限死亡值上限（Optional）。

    返回：
        处理后的 (n_points, 2) 数组，不含 np.inf。
    """
    if len(diagram) == 0:
        return diagram

    clipped = diagram.copy()
    infinite_mask = ~np.isfinite(clipped[:, 1])

    if not infinite_mask.any():
        return clipped  # 无无穷死亡值，直接返回

    if clip_value is not None:
        clipped[infinite_mask, 1] = clip_value
        return clipped

    finite_death_mask = np.isfinite(clipped[:, 1])
    if finite_death_mask.any():
        max_finite_death = clipped[finite_death_mask, 1].max()
        clipped[infinite_mask, 1] = max_finite_death * 1.1
    else:
        # 所有 bar 均为无穷：使用出生值范围估计一个合理的上限
        max_birth = clipped[:, 0].max()
        clipped[infinite_mask, 1] = max_birth + 1.0

    return clipped


def _make_empty_diagrams(max_homology_dim: int) -> Dict[int, np.ndarray]:
    """生成空持续图字典（作为计算失败时的兜底返回值）。"""
    return {
        dim: np.zeros((0, 2), dtype=np.float64)
        for dim in range(max_homology_dim + 1)
    }


# ─────────────────────────────────────────────────────────────────────────────
# 核心公开接口
# ─────────────────────────────────────────────────────────────────────────────

def compute_persistence_diagram(
    feature_map: Union[np.ndarray, torch.Tensor],
    max_homology_dim: int = 1,
    max_points: int = 150,
    metric: str = "euclidean",
    normalize_input: bool = True,
    clip_infinite: bool = True,
    clip_value: Optional[float] = None,
) -> Dict[int, np.ndarray]:
    """
    计算单个声学特征图的持续同调图（Persistence Diagram）。

    参数：
        feature_map: 形状为 (n_mels, T) 或 (1, n_mels, T) 的声学特征图。
                     通常为 LogMel 频谱图的单样本，支持 numpy.ndarray 与 torch.Tensor。
        max_homology_dim: 计算同调的最大维度（0=H0连通分量，1=H1拓扑环）。
                          维度越高计算越慢，建议不超过2。
        max_points: 点云降采样后的最大点数。Ripser 的时间复杂度与点数高度相关，
                    建议在 100~200 之间，超过300在CPU上会明显变慢。
        metric: Ripser 使用的距离度量（"euclidean" 或 "cosine"）。
        normalize_input: 是否对点云进行标准化（强烈建议True，保证尺度不变性）。
        clip_infinite: 是否将无穷死亡值替换为有限值（必须为True才能计算持续图像）。
        clip_value: 显式指定的无穷死亡值替换上限（若为None则自动估计）。

    返回：
        Dict[int, np.ndarray]: 以同调维度为键的字典，
        每个值为形状 (n_bars, 2) 的出生-死亡数组。
        例如：{0: array([[0.0, 0.5], ...]), 1: array([[0.3, 1.2], ...])}

    异常：
        ImportError: 若 ripser 未安装，返回空图并发出警告（不抛出异常，保证流程不中断）。
    """
    if not _RIPSER_AVAILABLE:
        return _make_empty_diagrams(max_homology_dim)

    try:
        # Step 1: 统一转换为 2D numpy 数组
        arr_2d = _to_numpy_2d(feature_map)

        # Step 2: 转换为点云
        point_cloud = _spectrogram_to_point_cloud(
            arr_2d, 
            max_points=max_points,
            n_pca_components=15,  # ← 添加这行
        )

        # Step 3: 归一化
        if normalize_input:
            point_cloud = _normalize_point_cloud(point_cloud)

        # Step 4: 调用 Ripser 计算持续同调
        ripser_result = _ripser_fn(
            point_cloud,
            maxdim=max_homology_dim,
            metric=metric,
        )
        raw_diagrams: List[np.ndarray] = ripser_result["dgms"]

        # Step 5: 封装结果字典，处理无穷死亡值
        persistence_dict: Dict[int, np.ndarray] = {}
        for dim, diagram in enumerate(raw_diagrams):
            if len(diagram) == 0:
                persistence_dict[dim] = np.zeros((0, 2), dtype=np.float64)
                continue

            # 过滤退化 bar（出生 ≥ 死亡）
            valid_mask = diagram[:, 1] > diagram[:, 0]
            diagram = diagram[valid_mask]

            if clip_infinite and len(diagram) > 0:
                diagram = _clip_infinite_death_values(diagram, clip_value=clip_value)

            persistence_dict[dim] = diagram.astype(np.float64)

        return persistence_dict

    except Exception as exc:  # noqa: BLE001
        warnings.warn(
            f"持续同调计算失败，已返回空图。错误信息: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        return _make_empty_diagrams(max_homology_dim)


def batch_compute_persistence_diagrams(
    feature_maps: Union[np.ndarray, torch.Tensor],
    max_homology_dim: int = 1,
    max_points: int = 150,
    metric: str = "euclidean",
    normalize_input: bool = True,
    clip_infinite: bool = True,
    clip_value: Optional[float] = None,
    verbose: bool = False,
) -> List[Dict[int, np.ndarray]]:
    """
    批量计算持续同调图。

    参数：
        feature_maps: 形状为 (B, n_mels, T) 或 (B, 1, n_mels, T) 的批量特征图。
        其余参数同 compute_persistence_diagram()。
        verbose: 是否打印每个样本的处理进度（适合离线预处理时的进度追踪）。

    返回：
        List[Dict[int, np.ndarray]]: 长度为 B 的列表，每个元素为一个样本的持续图字典。
    """
    if isinstance(feature_maps, torch.Tensor):
        arr = feature_maps.detach().cpu().numpy()
    else:
        arr = np.asarray(feature_maps)

    # 处理 (B, 1, n_mels, T) → (B, n_mels, T)
    if arr.ndim == 4 and arr.shape[1] == 1:
        arr = arr.squeeze(1)

    if arr.ndim != 3:
        raise ValueError(
            f"批量特征图维度应为 3（B, n_mels, T），实际: {arr.ndim}，形状: {arr.shape}"
        )

    batch_size = arr.shape[0]
    results: List[Dict[int, np.ndarray]] = []

    for i in range(batch_size):
        if verbose:
            print(f"  [拓扑计算] 样本 {i + 1}/{batch_size} ...", flush=True)

        diagram = compute_persistence_diagram(
            feature_map=arr[i],
            max_homology_dim=max_homology_dim,
            max_points=max_points,
            metric=metric,
            normalize_input=normalize_input,
            clip_infinite=clip_infinite,
            clip_value=clip_value,
        )
        results.append(diagram)

    return results


def get_persistence_statistics(diagram_dict: Dict[int, np.ndarray]) -> Dict[str, float]:
    """
    从持续图字典中提取简单统计量，用于调试和数据探查，不参与主流程。

    返回：
        包含各维度 bar 数量、最大持续时间、平均持续时间等统计量的字典。
    """
    stats: Dict[str, float] = {}
    for dim, diagram in diagram_dict.items():
        prefix = f"H{dim}"
        stats[f"{prefix}_num_bars"] = float(len(diagram))
        if len(diagram) > 0:
            persistences = diagram[:, 1] - diagram[:, 0]
            stats[f"{prefix}_max_persistence"] = float(persistences.max())
            stats[f"{prefix}_mean_persistence"] = float(persistences.mean())
            stats[f"{prefix}_total_persistence"] = float(persistences.sum())
        else:
            stats[f"{prefix}_max_persistence"] = 0.0
            stats[f"{prefix}_mean_persistence"] = 0.0
            stats[f"{prefix}_total_persistence"] = 0.0
    return stats