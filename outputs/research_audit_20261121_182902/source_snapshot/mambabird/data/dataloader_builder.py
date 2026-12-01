# -*- coding: utf-8 -*-
"""
mambabird/data/dataloader_builder.py

统一 DataLoader 构建入口模块。

【V4修改说明】
    增加 return_filename=False 参数并透传到 BirdCLEFDataset：
      - return_filename=False（默认）：V1/V2行为零改变
      - return_filename=True（V4）：每个 batch 的样本携带 filename 字符串，
        供 TopologyFusionTrainer 查询 topology cache
    其余修复（drop_last/pin_memory/persistent_workers）保持不变。
"""

from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd
import torch
from torch.utils.data import DataLoader

from mambabird.data.datasets.birdclef_dataset import BirdCLEFDataset, split_metadata
from mambabird.data.preprocessing.label_parser import build_label_mapping


def build_dataloaders(
    data_config: Dict[str, Any],
    return_filename: bool = False,    # 【V4新增，默认False保证V1/V2零改变】
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, int], Dict[int, str]]:
    """
    根据数据配置字典，构建训练/验证/测试三个 DataLoader。

    参数：
        data_config: 来自实验YAML中 "data" 字段的配置字典。
        return_filename: 【V4新增】是否让 DataLoader 每个样本携带 filename 字符串。
                         V1/V2 调用时不传此参数（默认False），行为完全不变。

    返回：
        train_loader, val_loader, test_loader, label_to_idx, idx_to_label
    """
    raw_data_dir = Path(data_config["raw_data_dir"])
    metadata_csv = Path(data_config["metadata_csv"])
    audio_root_dir = raw_data_dir / data_config["audio_subdir"]

    filename_column = data_config["filename_column"]
    label_column = data_config["label_column"]

    sample_rate = data_config["sample_rate"]
    clip_duration = data_config["clip_duration"]

    split_cfg = data_config["split"]
    loader_cfg = data_config["dataloader"]

    # CUDA可用性检测，自动修正pin_memory
    cuda_available = torch.cuda.is_available()
    effective_pin_memory = bool(loader_cfg.get("pin_memory", True)) and cuda_available

    num_workers = int(loader_cfg.get("num_workers", 4))
    use_persistent_workers = num_workers > 0

    # 1. 构建标签映射
    label_to_idx, idx_to_label = build_label_mapping(
        metadata_csv=metadata_csv,
        label_column=label_column,
    )

    # 2. 加载元数据并划分
    metadata_df = pd.read_csv(metadata_csv)
    train_df, val_df, test_df = split_metadata(
        metadata_df=metadata_df,
        train_ratio=split_cfg["train_ratio"],
        val_ratio=split_cfg["val_ratio"],
        test_ratio=split_cfg["test_ratio"],
        random_seed=split_cfg["random_seed"],
    )

    # 3. 构建Dataset（透传 return_filename）
    common_kwargs = dict(
        audio_root_dir=audio_root_dir,
        filename_column=filename_column,
        label_column=label_column,
        label_to_idx=label_to_idx,
        sample_rate=sample_rate,
        clip_duration=clip_duration,
        return_filename=return_filename,   # 【V4新增透传】
    )

    train_dataset = BirdCLEFDataset(metadata_df=train_df, is_train=True, **common_kwargs)
    val_dataset   = BirdCLEFDataset(metadata_df=val_df, is_train=False, **common_kwargs)
    test_dataset  = BirdCLEFDataset(metadata_df=test_df, is_train=False, **common_kwargs)

    # 4. 封装DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=loader_cfg["batch_size"],
        shuffle=loader_cfg.get("shuffle_train", True),
        num_workers=num_workers,
        pin_memory=effective_pin_memory,
        persistent_workers=use_persistent_workers,
        drop_last=True,    # 防止BatchNorm batch_size=1报错
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=loader_cfg["batch_size"],
        shuffle=False,
        num_workers=num_workers,
        pin_memory=effective_pin_memory,
        persistent_workers=use_persistent_workers,
        drop_last=False,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=loader_cfg["batch_size"],
        shuffle=False,
        num_workers=num_workers,
        pin_memory=effective_pin_memory,
        persistent_workers=use_persistent_workers,
        drop_last=False,
    )

    return train_loader, val_loader, test_loader, label_to_idx, idx_to_label