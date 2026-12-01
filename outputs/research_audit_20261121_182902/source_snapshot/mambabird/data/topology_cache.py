# -*- coding: utf-8 -*-
"""
mambabird/data/topology_cache.py

Topology Embedding Cache 模块（V4新增）。

职责：
    - 读取预计算的 topology cache（embeddings.npy + filename_to_idx.json）
    - 按 filename 字符串严格索引，禁止按位置索引，防止数据错位
    - 供 TopologyFusionTrainer 在每个训练 step 中查询

文件格式：
    outputs/topology_cache/
    ├── embeddings.npy          # (N, embed_dim) float32，按 idx 排列
    └── filename_to_idx.json    # {"species/XC12345.ogg": 0, ...}

使用示例（在Trainer中）：
    cache = TopologyCache("outputs/topology_cache")
    topo_emb = cache.get_batch(["gargan/XC649121.ogg", "vehpar1/XC497099.ogg"])
    # topo_emb: torch.Tensor (2, 128)
"""

import json
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import torch

from mambabird.utils.logger import get_logger

logger = get_logger(__name__)


class TopologyCache:
    """
    Topology Embedding Cache 读取器。

    严格使用 filename → idx → embedding 的三层映射，
    禁止使用 dataset position 直接对应 embedding，
    保证在 shuffle/split/metadata重排 等场景下不发生数据错位。
    """

    def __init__(self, cache_dir: Union[str, Path]) -> None:
        """
        参数：
            cache_dir: cache 目录路径，必须包含
                       embeddings.npy 和 filename_to_idx.json
        """
        self.cache_dir = Path(cache_dir)
        self._embeddings: Optional[np.ndarray] = None
        self._filename_to_idx: Dict[str, int] = {}
        self._loaded = False

        self._try_load()

    def _try_load(self) -> None:
        """尝试加载 cache，若文件不存在则静默跳过（允许先构建模型再计算cache）。"""
        emb_path  = self.cache_dir / "embeddings.npy"
        idx_path  = self.cache_dir / "filename_to_idx.json"

        if not emb_path.exists() or not idx_path.exists():
            logger.warning(
                f"Topology cache 文件不完整，将在需要时返回零向量。\n"
                f"  embeddings.npy  : {'存在' if emb_path.exists() else '缺失'}\n"
                f"  filename_to_idx : {'存在' if idx_path.exists() else '缺失'}\n"
                f"  cache_dir       : {self.cache_dir}\n"
                f"  请先运行: python scripts/cache_topology_features.py"
            )
            return

        try:
            self._embeddings = np.load(emb_path, mmap_mode="r")  # 内存映射，不全量加载
            with open(idx_path, "r", encoding="utf-8") as f:
                self._filename_to_idx = json.load(f)
            self._loaded = True
            logger.info(
                f"Topology cache 已加载: {len(self._filename_to_idx)} 个样本，"
                f"embedding shape = {self._embeddings.shape}"
            )
        except Exception as exc:
            logger.error(f"Topology cache 加载失败: {exc}")
            self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def embed_dim(self) -> int:
        if self._embeddings is not None:
            return self._embeddings.shape[1]
        return 0

    def __len__(self) -> int:
        return len(self._filename_to_idx)

    def __contains__(self, filename: str) -> bool:
        return filename in self._filename_to_idx

    def get(self, filename: str, fail_fast: bool = True) -> Optional[np.ndarray]:
        """
        [P5修复] 默认 fail_fast=True，缺失 filename 直接抛 KeyError，
        避免上游用 None 判断时漏掉错误。
        fail_fast=False 保留旧行为（返回 None），仅供 validate 等诊断调用。
        """
        if not self._loaded:
            if fail_fast:
                raise RuntimeError(f"TopologyCache 未加载: {self.cache_dir}")
            return None

        idx = self._filename_to_idx.get(filename, None)
        if idx is None:
            if fail_fast:
                raise KeyError(
                    f"filename 不在 topology cache 中: {filename}\n"
                    f"  cache_dir: {self.cache_dir}\n"
                    f"  请检查: (1) 缓存是否已构建；(2) filename 是否与 CSV 完全一致"
                    f"（含路径分隔符/大小写）；(3) 是否用了错误的数据划分。"
                )
            return None
        return self._embeddings[idx].copy()

    def get_batch(
        self,
        filenames: List[str],
        device: Union[torch.device, str] = "cpu",
        fail_fast: bool = True,        # [P5修复] 默认 fail-fast
    ) -> torch.Tensor:
        """
        [P5修复] 默认 fail_fast=True：任一 filename 缺失即抛 KeyError。
        旧的 warn_on_missing/填零行为已删除——静默填零会掩盖映射错误，
        让训练在"部分样本拓扑信息全零"的情况下悄悄继续，污染实验结论。
        """
        if isinstance(device, str):
            device = torch.device(device)

        if not self._loaded or self._embeddings is None:
            raise RuntimeError(
                f"TopologyCache 未加载，无法 get_batch。cache_dir={self.cache_dir}\n"
                f"  请先运行: python scripts/cache_topology_features.py"
            )

        batch_size = len(filenames)
        embed_dim = self._embeddings.shape[1]

        missing = [f for f in filenames if f not in self._filename_to_idx]
        if missing and fail_fast:
            raise KeyError(
                f"batch 中有 {len(missing)} 个 filename 不在 topology cache 中"
                f"（共 {batch_size} 个）:\n"
                + "\n".join(f"  - {f}" for f in missing[:10])
                + ("\n  ..." if len(missing) > 10 else "")
                + f"\n  cache_dir: {self.cache_dir}"
            )

        result = np.zeros((batch_size, embed_dim), dtype=np.float32)
        for i, fname in enumerate(filenames):
            idx = self._filename_to_idx.get(fname)
            if idx is not None:
                result[i] = self._embeddings[idx]

        return torch.from_numpy(result).to(device)

    def validate(self, sample_filenames: Optional[List[str]] = None) -> Dict[str, object]:
        """
        验证 cache 完整性，供 cache 构建脚本和单元测试使用。

        参数：
            sample_filenames: 若指定，验证这些 filename 都能正确取回非零 embedding。

        返回：
            验证结果字典。
        """
        result = {
            "loaded":          self._loaded,
            "num_embeddings":  len(self._filename_to_idx),
            "embed_dim":       self.embed_dim,
            "has_nan":         False,
            "has_inf":         False,
            "all_zero":        False,
            "sample_check_ok": True,
            "errors":          [],
        }

        if not self._loaded or self._embeddings is None:
            result["errors"].append("cache 未加载")
            return result

        emb_arr = self._embeddings[:]  # 全量读取用于检查（仅在 validate 时）
        result["has_nan"]  = bool(np.isnan(emb_arr).any())
        result["has_inf"]  = bool(np.isinf(emb_arr).any())
        result["all_zero"] = bool(np.abs(emb_arr).max() < 1e-8)

        if result["has_nan"]:
            result["errors"].append("embeddings 中含 NaN")
        if result["has_inf"]:
            result["errors"].append("embeddings 中含 Inf")
        if result["all_zero"]:
            result["errors"].append("embeddings 全部为零")

        # 随机抽取 filename 验证取回正确性
        if sample_filenames:
            for fname in sample_filenames:
                try:
                    emb = self.get(fname, fail_fast=False)
                except Exception as exc:
                    result["sample_check_ok"] = False
                    result["errors"].append(f"取回 {fname} 失败: {exc}")
                    continue
                if emb is None:
                    result["sample_check_ok"] = False
                    result["errors"].append(f"filename 不在 cache 中: {fname}")
                elif np.abs(emb).max() < 1e-8:
                    result["errors"].append(f"filename 对应 embedding 全零（疑似计算失败）: {fname}")

        return result


# ─────────────────────────────────────────────────────────────────────────────
# Cache 构建工具函数（供 cache_topology_features.py 调用）
# ─────────────────────────────────────────────────────────────────────────────

class TopologyCacheBuilder:
    """
    Topology Cache 增量构建器，支持断点续传。

    使用方式（在 cache_topology_features.py 中）：
        builder = TopologyCacheBuilder(cache_dir="outputs/topology_cache")
        builder.add(filename="gargan/XC649121.ogg", embedding=np.array([...]))
        ...
        builder.save()
    """

    def __init__(self, cache_dir: Union[str, Path]) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # 加载已有 cache（断点续传）
        self._embeddings_list: List[np.ndarray] = []
        self._filename_to_idx: Dict[str, int] = {}

        idx_path = self.cache_dir / "filename_to_idx.json"
        emb_path = self.cache_dir / "embeddings.npy"

        if idx_path.exists() and emb_path.exists():
            try:
                with open(idx_path, "r", encoding="utf-8") as f:
                    self._filename_to_idx = json.load(f)
                existing_emb = np.load(emb_path)
                self._embeddings_list = [existing_emb[i] for i in range(len(existing_emb))]
                logger.info(
                    f"断点续传：已加载 {len(self._filename_to_idx)} 个已有 cache 条目"
                )
            except Exception as exc:
                logger.warning(f"无法加载已有 cache，从头开始：{exc}")
                self._embeddings_list = []
                self._filename_to_idx = {}

    def already_cached(self, filename: str) -> bool:
        """判断某个 filename 是否已在 cache 中（用于跳过已计算样本）。"""
        return filename in self._filename_to_idx

    def add(self, filename: str, embedding: np.ndarray) -> None:
        """
        添加单个样本的 topology embedding。

        参数：
            filename: 音频相对路径字符串。
            embedding: (embed_dim,) float32 ndarray。
        """
        if filename in self._filename_to_idx:
            logger.debug(f"跳过已存在的 cache 条目: {filename}")
            return

        idx = len(self._embeddings_list)
        self._filename_to_idx[filename] = idx
        self._embeddings_list.append(embedding.astype(np.float32))

    def add_batch(self, filenames: List[str], embeddings: np.ndarray) -> None:
        """
        批量添加 topology embeddings。

        参数：
            filenames: 长度为 B 的 filename 列表。
            embeddings: (B, embed_dim) float32 ndarray。
        """
        for fname, emb in zip(filenames, embeddings):
            self.add(fname, emb)

    def save(self) -> None:
        """将当前累积的所有 embeddings 保存到磁盘（原子写入）。"""
        if not self._embeddings_list:
            logger.warning("没有 embedding 需要保存")
            return

        emb_array = np.stack(self._embeddings_list, axis=0)  # (N, embed_dim)

        # 原子写入：先写临时文件，再重命名，避免写一半时被读取
        emb_path_tmp  = self.cache_dir / "embeddings_tmp.npy"      
        idx_path_tmp  = self.cache_dir / "filename_to_idx_tmp.json" 
        emb_path      = self.cache_dir / "embeddings.npy"
        idx_path      = self.cache_dir / "filename_to_idx.json"

        np.save(emb_path_tmp, emb_array)
        with open(idx_path_tmp, "w", encoding="utf-8") as f:
            json.dump(self._filename_to_idx, f, ensure_ascii=False)

        emb_path_tmp.replace(emb_path)
        idx_path_tmp.replace(idx_path)

        logger.info(
            f"Cache 已保存: {len(self._filename_to_idx)} 个样本，"
            f"shape={emb_array.shape}，"
            f"路径={self.cache_dir}"
        )

    def __len__(self) -> int:
        return len(self._filename_to_idx)