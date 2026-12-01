# -*- coding: utf-8 -*-
"""
mambabird/data/datasets/birdclef_dataset.py

BirdCLEF2024 数据集类定义模块。

【历史修复】
    真实BirdCLEF数据集中存在少量损坏、超短、非标准编码的音频文件，
    若不做容错处理，DataLoader worker一旦加载到坏文件会导致整个训练进程崩溃。
    已为 __getitem__ 增加 try/except 容错：
        - 加载失败时记录warning日志，并自动改用同一数据集中的下一个样本重试，
          最多重试若干次后兜底返回静音波形，保证训练流程不会因个别坏文件中断。

【V2 修复（2026-11-21）】
    1. 新增 train_random_crop 参数。
       背景：原 docstring 声称 is_train 控制随机裁剪，但代码实际硬编码
       random_crop=False，导致训练集也固定取前 clip_duration 秒。
       而 20260622 那轮 V2 训练时（数据集样本中位时长约 20.5 秒、
       97.7% 时长超过 5 秒）大概率使用的是随机裁剪。
       现改为 random_crop = is_train and train_random_crop，默认 True，
       以保持旧 V2 的数据增强行为；可通过 data.train_random_crop 显式覆盖。
    2. ⚠ 若启用拓扑融合（use_topology=True），train_random_crop 必须为 False，
       且必须与 scripts/cache_topology_features.py 的裁剪方式一致，
       否则拓扑向量描述的是与输入音频不同的片段（对应审计项 P6）。
       验证/测试集恒为固定裁剪，保证评估可复现。
"""

from pathlib import Path
from typing import Dict, Tuple, Union

import pandas as pd
import torch
from torch.utils.data import Dataset

from mambabird.data.preprocessing.audio_cleaning import fix_length, load_and_resample
from mambabird.utils.logger import get_logger

logger = get_logger(__name__)

# 单个样本加载失败时的最大重试次数（改用其他样本重试，避免死循环）
_MAX_LOAD_RETRY = 3


class BirdCLEFDataset(Dataset):
    """
    BirdCLEF2024 数据集类。

    每个样本返回：
        waveform: 形状为 (num_samples,) 的定长单通道波形张量
        label_idx: 整数标签索引
        filename（可选）: 音频文件相对路径字符串
    """

    def __init__(
        self,
        metadata_df: pd.DataFrame,
        audio_root_dir: Union[str, Path],
        filename_column: str,
        label_column: str,
        label_to_idx: Dict[str, int],
        sample_rate: int,
        clip_duration: float,
        is_train: bool = True,
        return_filename: bool = False,   # 【V4新增，默认False保证V1/V2行为不变】
        train_random_crop: bool = True,  # 【V2修复新增】训练集是否随机裁剪起点
    ) -> None:
        """
        参数：
            metadata_df:      已完成训练/验证/测试划分的元数据子集（DataFrame）。
            audio_root_dir:   音频文件根目录（即 raw_data_dir/audio_subdir）。
            filename_column:  元数据中音频文件名所在列名。
            label_column:     元数据中标签所在列名。
            label_to_idx:     标签字符串到整数索引的映射字典。
            sample_rate:      目标采样率（Hz）。
            clip_duration:    每段音频切片时长（秒）。
            is_train:         是否为训练集。
            return_filename:  是否在返回值中附带 filename（V4 拓扑缓存对齐所需）。
            train_random_crop:【V2修复新增】训练集是否随机选择裁剪起点。
                              True  = 随机起点（数据增强，旧 V2 行为）
                              False = 固定取前 clip_duration 秒
                              ⚠ 仅当 is_train=True 时生效；验证/测试集恒为固定裁剪。
                              ⚠ 启用 use_topology=True 时必须与缓存构建方式一致。
        """
        self.metadata_df = metadata_df.reset_index(drop=True)
        self.audio_root_dir = Path(audio_root_dir)
        self.filename_column = filename_column
        self.label_column = label_column
        self.label_to_idx = label_to_idx
        self.sample_rate = sample_rate
        self.target_num_samples = int(sample_rate * clip_duration)
        self.is_train = is_train
        self.return_filename = return_filename         # 【V4新增】
        self.train_random_crop = train_random_crop     # 【V2修复新增】

    def __len__(self) -> int:
        return len(self.metadata_df)

    def _load_single_sample(self, index: int) -> Tuple[torch.Tensor, int, str]:
        """
        加载单个样本的原始逻辑（不含容错），供 __getitem__ 在 try/except 中调用。

        返回：
            (waveform, label_idx, filename_str)
        """
        row = self.metadata_df.iloc[index]
        filename_str = str(row[self.filename_column])
        audio_path = self.audio_root_dir / filename_str
        label_str = str(row[self.label_column])
        label_idx = self.label_to_idx[label_str]

        waveform = load_and_resample(audio_path, target_sample_rate=self.sample_rate)

        # 【V2修复】显式化裁剪策略：
        #   训练集 + train_random_crop=True → 随机起点（数据增强）
        #   其余情况（验证/测试、或显式关闭）→ 固定取前 target_num_samples 点
        random_crop = bool(self.is_train and self.train_random_crop)
        waveform = fix_length(
            waveform,
            target_num_samples=self.target_num_samples,
            random_crop=random_crop,
        )
        return waveform, label_idx, filename_str

    def __getitem__(self, index: int):
        """
        【容错版】加载样本。

        返回（取决于 return_filename）：
            return_filename=False（默认）: (waveform, label_idx)
            return_filename=True（V4）:   (waveform, label_idx, filename_str)
        """
        current_index = index

        for retry_count in range(_MAX_LOAD_RETRY):
            try:
                waveform, label_idx, filename_str = self._load_single_sample(current_index)

                # ── 返回值分支 ──
                if self.return_filename:
                    return waveform, label_idx, filename_str   # V4分支
                return waveform, label_idx                      # V1/V2默认分支

            except Exception as exc:
                row = self.metadata_df.iloc[current_index]
                bad_filename = row[self.filename_column]
                logger.warning(
                    f"音频加载失败（第{retry_count + 1}次重试），"
                    f"文件: {bad_filename}，错误: {exc}"
                )
                current_index = (current_index + 1) % len(self.metadata_df)

        # 兜底：返回静音波形
        logger.error(
            f"样本index={index} 经{_MAX_LOAD_RETRY}次重试仍加载失败，"
            f"已使用静音波形兜底，请检查该文件是否损坏。"
        )
        fallback_row = self.metadata_df.iloc[index]
        fallback_label_str = str(fallback_row[self.label_column])
        fallback_label_idx = self.label_to_idx[fallback_label_str]
        fallback_filename_str = str(fallback_row[self.filename_column])
        silent_waveform = torch.zeros(self.target_num_samples)

        if self.return_filename:
            return silent_waveform, fallback_label_idx, fallback_filename_str
        return silent_waveform, fallback_label_idx


def split_metadata(
    metadata_df: pd.DataFrame,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    random_seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    将元数据按比例随机划分为训练/验证/测试三个子集。
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "train_ratio + val_ratio + test_ratio 必须等于1.0"

    shuffled_df = metadata_df.sample(frac=1.0, random_state=random_seed).reset_index(drop=True)

    num_samples = len(shuffled_df)
    train_end = int(num_samples * train_ratio)
    val_end = train_end + int(num_samples * val_ratio)

    train_df = shuffled_df.iloc[:train_end]
    val_df = shuffled_df.iloc[train_end:val_end]
    test_df = shuffled_df.iloc[val_end:]

    return train_df, val_df, test_df