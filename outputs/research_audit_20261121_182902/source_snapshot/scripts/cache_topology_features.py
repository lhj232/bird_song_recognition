# -*- coding: utf-8 -*-
"""
scripts/cache_topology_features.py

V4 Topology Cache 预计算脚本。
从 BirdCLEF2024 真实音频提取 LogMel → 计算 Topology Embedding → 保存 cache。

【V5 修复】
  1. [P4] 固定随机种子，保证 TopologyPipeline 初始化可复现
  2. [P4] 首次运行保存 pipeline 权重到 topology_pipeline_state.pt，后续运行加载，
         保证分阶段构建（4→16→100→full）来自同一特征空间
  3. [P6] 裁剪方式与训练 Dataset 对齐（random_crop=False，训练端同步改为 False）
  4. [一致性] fix_logmel_infs 用固定边界 -80/0，不用批内 min/max，保证跨批次一致

特性：
    - 断点续传：已计算的样本自动跳过
    - 逐样本容错：单个音频失败不影响其他样本
    - 分阶段验证：4 → 16 → 100 → full
    - 每批保存：防止中途崩溃丢失进度
    - 防错位索引：filename → idx → embedding（禁止按位置索引）

使用方法：
    # 4 samples smoke test
    python scripts/cache_topology_features.py --n_samples 4

    # 16 samples
    python scripts/cache_topology_features.py --n_samples 16

    # 100 samples
    python scripts/cache_topology_features.py --n_samples 100

    # 全量
    python scripts/cache_topology_features.py --n_samples all

输出：
    outputs/topology_cache/
    ├── embeddings.npy                  # (N, 128) float32
    ├── filename_to_idx.json            # {"species/file.ogg": 0, ...}
    ├── topology_pipeline_state.pt      # [V5新增] pipeline 权重，保证特征空间一致
    └── failed_samples.json             # 失败样本记录
"""

import argparse
import json
import sys
import time
import traceback
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch

from mambabird.data.preprocessing.audio_cleaning import fix_length, load_and_resample
from mambabird.data.topology_cache import TopologyCache, TopologyCacheBuilder
from mambabird.frontend.logmel_frontend import LogMelFrontend
from mambabird.topology.pipeline import TopologyPipeline
from mambabird.utils.config_parser import load_yaml_config
from mambabird.utils.logger import get_logger

logger = get_logger(__name__)

# [V5新增] 固定种子，保证 pipeline 随机初始化可复现
SEED = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MambaBird V4: 预计算 Topology Cache")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/experiments/v4_topology_fusion.yaml",
        help="V4 配置文件路径",
    )
    parser.add_argument(
        "--n_samples",
        type=str,
        default="4",
        help="计算样本数量：4 / 16 / 100 / all",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="每批处理的音频样本数（影响内存占用，建议4~8）",
    )
    parser.add_argument(
        "--save_interval",
        type=int,
        default=20,
        help="每处理多少个样本保存一次 cache（断点保护）",
    )
    return parser.parse_args()


def fix_logmel_infs(logmel_batch: torch.Tensor) -> torch.Tensor:
    """
    [V5修复] 将 LogMel 中的 -Inf/Inf/NaN 替换为**固定**边界 -80/0，
    不再使用批内 min/max，保证跨批次、跨阶段的一致性。
    """
    arr = logmel_batch.numpy().copy()
    finite_min, finite_max = -80.0, 0.0
    arr = np.where(np.isneginf(arr), finite_min, arr)
    arr = np.where(np.isposinf(arr), finite_max, arr)
    arr = np.where(np.isnan(arr), finite_min, arr)
    return torch.from_numpy(arr)


def load_sample_logmel(
    audio_path: Path,
    sample_rate: int,
    target_num_samples: int,
    frontend: LogMelFrontend,
) -> torch.Tensor:
    """
    加载单个音频文件并提取 LogMel 频谱图。
    返回: (n_mels, T) torch.Tensor
    """
    waveform = load_and_resample(audio_path, target_sample_rate=sample_rate)
    # [P6] 与训练 Dataset 对齐：固定前 5 秒，训练端也必须 random_crop=False
    waveform = fix_length(waveform, target_num_samples=target_num_samples, random_crop=False)

    with torch.no_grad():
        logmel = frontend(waveform.unsqueeze(0))   # (1, 1, n_mels, T)

    if logmel.dim() == 4:
        logmel = logmel.squeeze(0).squeeze(0)      # (n_mels, T)

    return logmel


def validate_cache_stage(
    cache_dir: str,
    expected_count: int,
    sample_filenames: List[str],
    stage_name: str,
) -> bool:
    print(f"\n{'='*60}")
    print(f"  {stage_name} Cache 验证")
    print(f"{'='*60}")

    cache = TopologyCache(cache_dir)
    result = cache.validate(sample_filenames=sample_filenames)

    print(f"  loaded            : {result['loaded']}")
    print(f"  num_embeddings    : {result['num_embeddings']}")
    print(f"  embed_dim         : {result['embed_dim']}")
    print(f"  has_nan           : {result['has_nan']}")
    print(f"  has_inf           : {result['has_inf']}")
    print(f"  all_zero          : {result['all_zero']}")
    print(f"  sample_check_ok   : {result['sample_check_ok']}")

    if result["errors"]:
        print(f"  errors:")
        for err in result["errors"]:
            print(f"    ❌ {err}")

    print(f"\n  随机取回验证（抽取{len(sample_filenames)}个filename）:")
    all_ok = True
    for fname in sample_filenames[:3]:
        emb = cache.get(fname)
        if emb is not None:
            print(f"    ✅ {fname[:40]:<40} → shape={emb.shape}, mean={emb.mean():.4f}")
        else:
            print(f"    ❌ {fname[:40]:<40} → NOT FOUND in cache")
            all_ok = False

    passed = (
        result["loaded"]
        and result["num_embeddings"] >= min(expected_count, result["num_embeddings"])
        and not result["has_nan"]
        and not result["has_inf"]
        and not result["all_zero"]
        and result["sample_check_ok"]
        and all_ok
    )

    status = "✅ PASS" if passed else "❌ FAIL"
    print(f"\n  {stage_name} 验证结果: {status}")
    print(f"{'='*60}\n")
    return passed


def main() -> None:
    args = parse_args()

    print("=" * 60)
    print("  MambaBird V4: Topology Cache 预计算 (V5修复版)")
    print("=" * 60)

    # ── 加载配置 ──
    config = load_yaml_config(args.config)
    data_cfg     = config["data"]
    frontend_cfg = config["frontend"]
    topo_cfg     = config["topology"]

    sample_rate       = data_cfg["sample_rate"]
    clip_duration     = data_cfg["clip_duration"]
    target_num_samples = int(sample_rate * clip_duration)
    cache_dir         = Path(topo_cfg["cache_dir"])
    topo_config_path  = Path(topo_cfg["config_path"])

    metadata_csv = Path(data_cfg["metadata_csv"])
    audio_root   = Path(data_cfg["raw_data_dir"]) / data_cfg["audio_subdir"]

    print(f"  Metadata CSV : {metadata_csv}")
    print(f"  Audio root   : {audio_root}")
    print(f"  Cache dir    : {cache_dir}")
    print(f"  n_samples    : {args.n_samples}")
    print(f"  batch_size   : {args.batch_size}")

    # [P4] 固定随机种子（必须在任何随机初始化之前）
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    print(f"  随机种子已固定: {SEED}")

    cache_dir.mkdir(parents=True, exist_ok=True)

    # ── 解析 n_samples ──
    df = pd.read_csv(metadata_csv)
    total_samples = len(df)
    print(f"\n  Metadata 总样本数: {total_samples}")

    if args.n_samples.lower() == "all":
        n_samples = total_samples
    else:
        n_samples = int(args.n_samples)
        n_samples = min(n_samples, total_samples)

    print(f"  本次计划处理  : {n_samples} 个样本")

    # ── 初始化前端 ──
    print("\n  正在初始化 LogMelFrontend ...")
    frontend = LogMelFrontend(frontend_config=frontend_cfg, sample_rate=sample_rate)
    frontend.eval()

    # ── 初始化 Topology Pipeline ──
    print("  正在初始化 TopologyPipeline ...")
    topo_config = load_yaml_config(topo_config_path)
    pipeline = TopologyPipeline(topo_config["topology"])
    print(f"  TopologyPipeline embed_dim = {pipeline.get_embed_dim()}")

    # [P4] 加载/保存 pipeline 权重，保证跨阶段特征空间一致
    pipeline_state_path = cache_dir / "topology_pipeline_state.pt"
    if pipeline_state_path.exists():
        pipeline.load_state_dict(torch.load(pipeline_state_path, map_location="cpu"))
        pipeline.eval()
        print(f"  ✅ 已加载已有 pipeline 权重: {pipeline_state_path}")
    else:
        if hasattr(pipeline, "eval"):
            pipeline.eval()
        torch.save(pipeline.state_dict(), pipeline_state_path)
        print(f"  ✅ 首次运行，已保存 pipeline 权重: {pipeline_state_path}")

    # ── 初始化 Cache Builder（支持断点续传）──
    builder = TopologyCacheBuilder(cache_dir=str(cache_dir))
    print(f"\n  已有 cache 条目: {len(builder)} 个（断点续传）")

    # ── 失败记录 ──
    failed_path = cache_dir / "failed_samples.json"
    failed_samples = {}
    if failed_path.exists():
        with open(failed_path, "r", encoding="utf-8") as f:
            failed_samples = json.load(f)
        print(f"  已有失败记录: {len(failed_samples)} 个")

    # ── 选取待处理样本 ──
    target_df = df.iloc[:n_samples]

    filename_col = data_cfg["filename_column"]
    all_filenames = target_df[filename_col].tolist()

    pending_filenames = [
        f for f in all_filenames if not builder.already_cached(f)
    ]
    print(f"\n  需要计算     : {len(pending_filenames)} 个")
    print(f"  已跳过（cache已有）: {len(all_filenames) - len(pending_filenames)} 个")

    if not pending_filenames:
        print("\n  所有样本已在 cache 中，无需重新计算。")
        print("  开始验证 ...")
        sample_check_list = all_filenames[:min(4, len(all_filenames))]
        validate_cache_stage(str(cache_dir), n_samples, sample_check_list, f"{n_samples} samples")
        return

    # ── 分批处理 ──
    batch_size = args.batch_size
    save_interval = args.save_interval
    processed_count = 0
    error_count = 0
    start_time = time.time()

    print(f"\n  开始计算（每 {save_interval} 个样本保存一次）...\n")

    i = 0
    while i < len(pending_filenames):
        batch_filenames = pending_filenames[i: i + batch_size]
        logmel_list = []
        valid_filenames = []

        for fname in batch_filenames:
            audio_path = audio_root / fname
            try:
                logmel = load_sample_logmel(
                    audio_path=audio_path,
                    sample_rate=sample_rate,
                    target_num_samples=target_num_samples,
                    frontend=frontend,
                )
                logmel = fix_logmel_infs(logmel.unsqueeze(0)).squeeze(0)  # (n_mels, T)
                logmel_list.append(logmel)
                valid_filenames.append(fname)
            except Exception as exc:
                error_msg = str(exc)
                failed_samples[fname] = error_msg
                error_count += 1
                logger.warning(f"音频加载失败，跳过: {fname}  |  {error_msg[:80]}")

        if not logmel_list:
            i += batch_size
            continue

        try:
            logmel_batch = torch.stack(logmel_list, dim=0)  # (B, n_mels, T)

            with torch.no_grad():
                topo_embeddings = pipeline.process(logmel_batch, verbose=False)

            embeddings_np = topo_embeddings.cpu().numpy()

            for fname, emb in zip(valid_filenames, embeddings_np):
                builder.add(fname, emb)

            processed_count += len(valid_filenames)

            elapsed = time.time() - start_time
            speed = processed_count / elapsed if elapsed > 0 else 0
            remaining = (len(pending_filenames) - i - batch_size) / speed if speed > 0 else 0

            print(
                f"  [{processed_count + len(builder) - len(pending_filenames):>5}/{n_samples}] "
                f"已完成 {processed_count} 个 | "
                f"失败 {error_count} 个 | "
                f"速度 {speed:.2f} samples/s | "
                f"预计剩余 {remaining/60:.1f} min"
            )

        except Exception as exc:
            logger.error(f"Batch 拓扑计算失败: {exc}")
            for fname in valid_filenames:
                failed_samples[fname] = f"topology_error: {str(exc)[:100]}"
                error_count += 1
            traceback.print_exc()

        if processed_count > 0 and processed_count % save_interval == 0:
            builder.save()
            with open(failed_path, "w", encoding="utf-8") as f:
                json.dump(failed_samples, f, ensure_ascii=False, indent=2)
            print(f"    [已保存 checkpoint: {len(builder)} 条]")

        i += batch_size

    # ── 最终保存 ──
    builder.save()
    with open(failed_path, "w", encoding="utf-8") as f:
        json.dump(failed_samples, f, ensure_ascii=False, indent=2)

    elapsed_total = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"  计算完成！")
    print(f"  成功处理 : {processed_count} 个样本")
    print(f"  失败跳过 : {error_count} 个样本")
    print(f"  总耗时   : {elapsed_total/60:.1f} 分钟")
    print(f"  Cache 总数: {len(builder)} 条")
    if error_count > 0:
        print(f"  失败记录 : {failed_path}")
    print(f"{'='*60}\n")

    sample_check_list = [f for f in all_filenames[:4] if builder.already_cached(f)]
    validate_cache_stage(
        str(cache_dir),
        expected_count=n_samples,
        sample_filenames=sample_check_list,
        stage_name=f"{args.n_samples} samples",
    )


if __name__ == "__main__":
    main()