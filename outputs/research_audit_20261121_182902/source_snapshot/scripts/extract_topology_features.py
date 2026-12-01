# -*- coding: utf-8 -*-
"""
scripts/extract_topology_features.py

V3 拓扑特征提取演示脚本。

功能：
    验证从 LogMel 频谱图到拓扑嵌入向量的完整流水线是否正确运行，
    并在终端打印每个步骤的输出形状与拓扑统计摘要，
    同时将持续图像可视化结果保存为本地图片，便于直观确认拓扑特征质量。

使用方法：
    # 使用合成数据快速验证流水线（无需真实数据集）
    python scripts/extract_topology_features.py --mode synthetic

    # 使用真实BirdCLEF样本
    python scripts/extract_topology_features.py --mode real \
        --config configs/experiments/v2_logmel_audiomamba.yaml \
        --topo_config configs/topology/topology_v3.yaml

输出：
    终端打印：各步骤 Tensor 形状 + 拓扑统计摘要
    本地保存：topology_feature_visualization/ 目录下的持续图像热力图
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import json
import numpy as np
import torch

from mambabird.topology.persistent_homology import (
    compute_persistence_diagram,
    batch_compute_persistence_diagrams,
    get_persistence_statistics,
)
from mambabird.topology.persistence_image import PersistenceImageConverter
from mambabird.topology.registry import TopologicalRepresentationRegistry
from mambabird.topology.topology_encoder import TopologyEncoder
from mambabird.topology.pipeline import TopologyPipeline
from mambabird.utils.config_parser import load_yaml_config
from mambabird.utils.logger import get_logger

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MambaBird V3 拓扑特征提取演示脚本")
    parser.add_argument(
        "--mode",
        type=str,
        default="synthetic",
        choices=["synthetic", "real"],
        help="数据来源模式：synthetic（合成数据，用于快速验证）/ real（真实BirdCLEF数据）",
    )
    parser.add_argument(
        "--topo_config",
        type=str,
        default="configs/topology/topology_v3.yaml",
        help="拓扑模块配置文件路径",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/experiments/v2_logmel_audiomamba.yaml",
        help="主实验配置文件路径（仅在 --mode real 时使用）",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="演示用批次大小（synthetic模式）",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default="topology_feature_visualization",
        help="持续图像可视化结果的保存目录",
    )
    return parser.parse_args()


def make_synthetic_logmel(
    batch_size: int,
    n_mels: int = 128,
    n_time_frames: int = 313,  # 5秒 @ 32kHz, hop=320
) -> torch.Tensor:
    """
    生成合成 LogMel 频谱图（正态分布随机数 + 模拟鸟鸣的周期性结构）。
    用于在无真实数据情况下快速验证拓扑流水线的输入输出形状。
    """
    base_noise = torch.randn(batch_size, n_mels, n_time_frames)

    # 为每个样本叠加1~3个模拟谐波结构（让拓扑特征更有意义）
    for b in range(batch_size):
        n_harmonics = np.random.randint(1, 4)
        for _ in range(n_harmonics):
            center_freq = np.random.randint(10, n_mels - 10)
            freq_width = np.random.randint(3, 10)
            amplitude = np.random.uniform(1.5, 3.0)
            freq_slice = slice(center_freq - freq_width, center_freq + freq_width)
            base_noise[b, freq_slice, :] += amplitude

    return base_noise


def print_separator(title: str) -> None:
    width = 60
    print("\n" + "=" * width)
    print(f" {title}")
    print("=" * width)


def save_persistence_image_visualization(
    persistence_images: torch.Tensor,
    save_dir: Path,
    homology_dims: list,
) -> None:
    """
    将持续图像保存为热力图（需要matplotlib）。
    """
    try:
        import matplotlib.pyplot as plt
        import matplotlib

        matplotlib.use("Agg")
    except ImportError:
        logger.warning("matplotlib 未安装，跳过持续图像可视化保存。")
        return

    save_dir.mkdir(parents=True, exist_ok=True)
    images_np = persistence_images.detach().cpu().numpy()  # (B, n_dims, H, W)
    batch_size = images_np.shape[0]

    n_dims = len(homology_dims)
    fig, axes = plt.subplots(
        batch_size, n_dims,
        figsize=(n_dims * 4, batch_size * 4),
        squeeze=False,
    )

    for b in range(batch_size):
        for dim_idx, dim in enumerate(homology_dims):
            ax = axes[b][dim_idx]
            im = ax.imshow(images_np[b, dim_idx], cmap="viridis", origin="lower")
            ax.set_title(f"样本{b} H{dim} 持续图像", fontsize=10)
            ax.set_xlabel("Birth")
            ax.set_ylabel("Persistence")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("V3 Persistence Images 可视化", fontsize=14)
    fig.tight_layout()

    save_path = save_dir / "persistence_images_visualization.png"
    fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"持续图像可视化已保存: {save_path}")


def run_synthetic_demo(args: argparse.Namespace) -> None:
    """使用合成数据演示完整流水线。"""

    print_separator("V3 拓扑特征提取演示（合成数据模式）")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"使用设备: {device}")

    # 加载配置
    topo_config = load_yaml_config(args.topo_config)
    topology_cfg = topo_config["topology"]
    homology_dims: list = topology_cfg["persistent_homology"]["homology_dims"]

    # ── 生成合成 LogMel 数据 ──
    print_separator("Step 0: 生成合成 LogMel 数据")
    logmel = make_synthetic_logmel(batch_size=args.batch_size)
    logger.info(f"合成 LogMel 形状: {tuple(logmel.shape)}  (B, n_mels, T)")

    # ── Step 1: 持续同调计算 ──
    print_separator("Step 1: 持续同调计算（Ripser）")
    ph_cfg = topology_cfg["persistent_homology"]
    logger.info(
        f"参数: max_points={ph_cfg['max_points']}, "
        f"max_homology_dim={ph_cfg['max_homology_dim']}, "
        f"homology_dims={homology_dims}"
    )

    diagrams_batch = batch_compute_persistence_diagrams(
        feature_maps=logmel,
        max_homology_dim=ph_cfg["max_homology_dim"],
        max_points=ph_cfg["max_points"],
        metric=ph_cfg["metric"],
        normalize_input=ph_cfg["normalize_input"],
        clip_infinite=ph_cfg["clip_infinite"],
        verbose=True,
    )

    # 打印第一个样本的拓扑统计
    stats = get_persistence_statistics(diagrams_batch[0])
    logger.info("样本0 拓扑统计摘要:")
    for key, value in stats.items():
        logger.info(f"    {key}: {value:.4f}")

    # ── Step 2: 持续图像转换 ──
    print_separator("Step 2: Persistence Diagram → Persistence Image")
    repr_config_raw = topology_cfg["representation"].copy()
    repr_type = repr_config_raw.pop("type", "persistence_image")
    representation = TopologicalRepresentationRegistry.create(
        name=repr_type, config=repr_config_raw
    )

    persistence_images = representation.convert_batch(
        diagrams_batch=diagrams_batch,
        homology_dims=homology_dims,
        device=device,
    )
    logger.info(
        f"持续图像 Tensor 形状: {tuple(persistence_images.shape)}"
        f"  (B, n_dims={len(homology_dims)}, H={repr_config_raw.get('resolution', 32)}, W)"
    )
    logger.info(
        f"图像值域: [{persistence_images.min():.4f}, {persistence_images.max():.4f}]"
    )

    # 保存持续图像可视化
    save_dir = Path(args.save_dir)
    save_persistence_image_visualization(persistence_images, save_dir, homology_dims)

    # ── Step 3: 拓扑编码 ──
    print_separator("Step 3: Persistence Image → Topology Embedding（TopologyEncoder）")
    encoder_cfg = topology_cfg["topology_encoder"]
    encoder = TopologyEncoder(
        n_homology_dims=len(homology_dims),
        image_resolution=repr_config_raw.get("resolution", 32),
        embed_dim=encoder_cfg["embed_dim"],
        hidden_channels=encoder_cfg["hidden_channels"],
        dropout_rate=encoder_cfg["dropout_rate"],
    ).to(device)

    total_params = sum(p.numel() for p in encoder.parameters())
    logger.info(f"TopologyEncoder 参数量: {total_params:,}")

    with torch.no_grad():
        topology_embeddings = encoder(persistence_images)

    logger.info(
        f"拓扑嵌入向量形状: {tuple(topology_embeddings.shape)}  (B, embed_dim)"
    )
    logger.info(
        f"嵌入值域: [{topology_embeddings.min():.4f}, {topology_embeddings.max():.4f}]"
    )

    # ── 端到端流水线验证 ──
    print_separator("端到端验证：TopologyPipeline.process()")
    pipeline = TopologyPipeline(topology_cfg, device=device)
    embeddings_e2e = pipeline.process(logmel, verbose=False)
    logger.info(
        f"TopologyPipeline 输出形状: {tuple(embeddings_e2e.shape)}  (B, embed_dim)"
    )

    # ── 打印已注册的拓扑表示方式 ──
    print_separator("当前注册的拓扑表示方式（工厂注册器状态）")
    available = TopologicalRepresentationRegistry.available()
    for name in available:
        logger.info(f"    {name}")

    print_separator("V3 流水线验证完成")
    logger.info(
        "全部步骤均成功执行。\n"
        "下一步：将 TopologyPipeline 接入 V4 的双模态训练循环，"
        "实现拓扑嵌入与声学嵌入的特征融合与拓扑损失监督。"
    )


def main() -> None:
    args = parse_args()

    if args.mode == "synthetic":
        run_synthetic_demo(args)
    else:
        # real 模式：从实际 BirdCLEF 数据集加载一个 batch 的 LogMel 特征
        logger.info("real 模式：从 BirdCLEF2024 加载数据...")
        try:
            from mambabird.data.dataloader_builder import build_dataloaders
            from mambabird.frontend.registry import build_frontend

            main_config = load_yaml_config(args.config)
            train_loader, _, _, _, _ = build_dataloaders(main_config["data"])
            frontend = build_frontend(
                main_config["frontend"],
                sample_rate=main_config["data"]["sample_rate"]
            )

            waveform_batch, _ = next(iter(train_loader))
            with torch.no_grad():
                logmel_batch = frontend(waveform_batch)
                if logmel_batch.dim() == 4:
                    logmel_batch = logmel_batch.squeeze(1)

            logger.info(f"真实 LogMel 形状: {tuple(logmel_batch.shape)}")

            # 仅取前 args.batch_size 个样本
            logmel_batch = logmel_batch[: args.batch_size]

            topo_config = load_yaml_config(args.topo_config)
            pipeline = TopologyPipeline(topo_config["topology"])
            embeddings = pipeline.process(logmel_batch, verbose=True)
            logger.info(f"拓扑嵌入向量形状: {tuple(embeddings.shape)}")

        except Exception as exc:
            logger.error(f"real 模式执行失败: {exc}")
            logger.info("请尝试使用 --mode synthetic 进行快速验证。")
            raise


if __name__ == "__main__":
    main()