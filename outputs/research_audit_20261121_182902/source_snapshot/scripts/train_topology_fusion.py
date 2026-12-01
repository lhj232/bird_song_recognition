# -*- coding: utf-8 -*-
"""
scripts/train_topology_fusion.py

V4 训练入口脚本：AudioMamba + Topology Feature Fusion。

支持两种实验模式（通过 --use_topology 命令行参数或配置文件控制）：
    Experiment A (baseline): --use_topology false  → 等价V2 AudioMamba
    Experiment B (fusion):   --use_topology true   → AudioMamba + TopologyEmbedding

使用方法：
    # Experiment A：V2 baseline（结果与V2应一致）
    python scripts/train_topology_fusion.py \
        --config configs/experiments/v4_topology_fusion.yaml \
        --use_topology false

    # Experiment B：V4 topology fusion
    python scripts/train_topology_fusion.py \
        --config configs/experiments/v4_topology_fusion.yaml \
        --use_topology true

    # Smoke test（4个样本，快速验证forward/backward）
    python scripts/train_topology_fusion.py \
        --config configs/experiments/v4_topology_fusion.yaml \
        --smoke_test \
        --n_samples 4
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch

from mambabird.data.dataloader_builder import build_dataloaders
from mambabird.data.topology_cache import TopologyCache
from mambabird.evaluators.classification_evaluator import ClassificationEvaluator
from mambabird.evaluators.confusion_matrix_visualizer import plot_confusion_matrix
from mambabird.models.topology_fusion import build_topology_fusion_model
from mambabird.trainer.reproducibility import save_git_commit_hash, set_seed
from mambabird.trainer.topology_fusion_trainer import TopologyFusionTrainer
from mambabird.utils.config_parser import load_yaml_config, save_yaml_config
from mambabird.utils.logger import get_logger

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MambaBird V4: Topology Fusion Training")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/experiments/v4_topology_fusion.yaml",
        help="V4 配置文件路径",
    )
    parser.add_argument(
        "--use_topology",
        type=str,
        default=None,
        choices=["true", "false"],
        help="覆盖配置文件中的 use_topology（true=V4融合，false=V2baseline）",
    )
    parser.add_argument(
        "--smoke_test",
        action="store_true",
        help="smoke test 模式：仅验证 forward/backward 是否正常，不进行完整训练",
    )
    parser.add_argument(
        "--n_samples",
        type=int,
        default=4,
        help="smoke test 模式下使用的样本数",
    )
    return parser.parse_args()


def prepare_experiment_dir(config: dict) -> Path:
    """创建实验产物目录并保存配置快照。"""
    exp_cfg     = config["experiment"]
    exp_name    = exp_cfg["name"]
    output_root = Path(exp_cfg.get("output_root", "experiments"))

    use_topology = config["model"].get("use_topology", True)
    suffix = "topology_fusion" if use_topology else "baseline"

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_dir = output_root / f"{exp_name}_{suffix}_{timestamp}"
    experiment_dir.mkdir(parents=True, exist_ok=True)

    save_yaml_config(config, experiment_dir / "config_snapshot.yaml")
    save_git_commit_hash(experiment_dir / "git_commit.txt")
    logger.info(f"实验产物目录: {experiment_dir}")
    return experiment_dir


def run_smoke_test(
    model,
    train_loader,
    topology_cache: TopologyCache,
    use_topology: bool,
    device: torch.device,
    num_classes: int,
) -> None:
    """
    Smoke test：验证 forward/backward/shape/loss 是否正常。
    不进行完整训练。
    """
    print("\n" + "="*60)
    print("  V4 Smoke Test")
    print("="*60)

    model.train()
    model.to(device)
    criterion = torch.nn.CrossEntropyLoss()

    batch = next(iter(train_loader))

    if use_topology and len(batch) == 3:
        waveform, label, filenames = batch
        filenames = list(filenames)
    else:
        waveform, label = batch[0], batch[1]
        filenames = None

    waveform = waveform.to(device)
    label    = label.to(device)

    print(f"\n  Test 1: waveform shape = {tuple(waveform.shape)}")
    assert waveform.dim() == 2, f"期望 (B, T)，实际 {waveform.shape}"
    print("  ✅ waveform shape 正确")

    # Test 2: Topology embedding shape
    if use_topology:
        topo_emb = topology_cache.get_batch(filenames or [], device=device)
        print(f"\n  Test 2: topology_embedding shape = {tuple(topo_emb.shape)}")
        assert topo_emb.shape[1] == 128, f"期望 (B,128)，实际 {topo_emb.shape}"
        print("  ✅ topology_embedding shape 正确")
    else:
        topo_emb = None
        print("\n  Test 2: use_topology=False，跳过 topology shape 检查")
        print("  ✅ OK")

    # Test 3: Forward + logits shape
    with torch.no_grad():
        logits = model(waveform, topology_embedding=topo_emb)
    print(f"\n  Test 3: logits shape = {tuple(logits.shape)}")
    assert logits.shape == (waveform.shape[0], num_classes), \
        f"期望 ({waveform.shape[0]}, {num_classes})，实际 {logits.shape}"
    print("  ✅ logits shape 正确")

    # Test 4: Loss backward
    model.train()
    logits = model(waveform, topology_embedding=topo_emb)
    loss = criterion(logits, label)
    print(f"\n  Test 4: loss = {loss.item():.4f}")
    assert not torch.isnan(loss), "❌ loss 为 NaN！"
    assert not torch.isinf(loss), "❌ loss 为 Inf！"
    loss.backward()
    print("  ✅ loss.backward() 成功，loss 非 NaN/Inf")

    # Test 5: use_topology=False 分支
    if use_topology:
        print(f"\n  Test 5: 验证 use_topology=False 分支...")
        from mambabird.models.topology_fusion import TopologyFusionModel
        # 临时切换开关（不重建模型，只测试接口）
        model.use_topology = False
        with torch.no_grad():
            logits_baseline = model(waveform, topology_embedding=None)
        model.use_topology = True
        print(f"  use_topology=False 输出 shape: {tuple(logits_baseline.shape)}")
        assert logits_baseline.shape == (waveform.shape[0], num_classes)
        print("  ✅ use_topology=False 分支正常")

    # Test 6: use_topology=True 分支（在此 model 已是 True）
    if use_topology:
        print(f"\n  Test 6: 验证 use_topology=True 分支...")
        with torch.no_grad():
            logits_fusion = model(waveform, topology_embedding=topo_emb)
        print(f"  use_topology=True 输出 shape: {tuple(logits_fusion.shape)}")
        assert logits_fusion.shape == (waveform.shape[0], num_classes)
        print("  ✅ use_topology=True 分支正常")

    print("\n" + "="*60)
    print("  V4 Smoke Test: ALL PASS ✅")
    print("="*60 + "\n")


def main() -> None:
    args = parse_args()

    # ── 加载配置 ──
    config = load_yaml_config(args.config)

    # 命令行参数覆盖配置文件
    if args.use_topology is not None:
        config["model"]["use_topology"] = (args.use_topology.lower() == "true")

    use_topology = config["model"].get("use_topology", True)
    mode_str = "Experiment B: V4 Topology Fusion" if use_topology else "Experiment A: V2 Baseline"

    logger.info(f"训练模式: {mode_str}")
    logger.info(f"use_topology = {use_topology}")

    # ── 固定随机种子（保证A/B数据划分完全一致）──
    random_seed = config["experiment"].get("random_seed", 42)
    set_seed(random_seed, deterministic=True)
    logger.info(f"随机种子: {random_seed}")

    # ── 创建实验目录 ──
    experiment_dir = prepare_experiment_dir(config)

    # ── 构建 DataLoader ──
    logger.info("正在构建 DataLoader ...")
    train_loader, val_loader, test_loader, label_to_idx, idx_to_label = build_dataloaders(
        data_config=config["data"],
        return_filename=use_topology,   # V4需要filename，V2不需要
    )
    num_classes = len(label_to_idx)
    logger.info(f"类别数: {num_classes}")
    logger.info(f"训练集: {len(train_loader.dataset)} | 验证集: {len(val_loader.dataset)}")

    # Smoke test：截断 DataLoader（只测少量样本）
    if args.smoke_test:
        logger.info(f"Smoke test 模式：仅使用 {args.n_samples} 个样本")
        # 注：DataLoader 没有内置截断，通过 itertools 在 Trainer 外部控制
        # 这里直接进入 smoke_test 流程，不调用 trainer.fit()

    # ── 注入 num_classes ──
    config["model"]["num_classes"] = num_classes
    config["backbone"]["num_classes"] = num_classes

    # ── 加载 Topology Cache ──
    topology_cache = None
    if use_topology:
        cache_dir = config["topology"]["cache_dir"]
        logger.info(f"正在加载 Topology Cache: {cache_dir}")
        topology_cache = TopologyCache(cache_dir=cache_dir)
        logger.info(f"Cache 状态: loaded={topology_cache.is_loaded}, count={len(topology_cache)}")

        if not topology_cache.is_loaded:
            logger.warning(
                "⚠ Topology Cache 未加载！\n"
                "  smoke test 阶段会使用零向量，正式训练前请先运行：\n"
                "  python scripts/cache_topology_features.py --n_samples all"
            )

    # ── 构建模型 ──
    logger.info("正在构建 TopologyFusionModel ...")
    model = build_topology_fusion_model(config=config, num_classes=num_classes)

    # 自动搜索 V2 checkpoint（若未在配置中指定）
    v2_ckpt_path = config["model"].get("v2_checkpoint_path", None)
    if v2_ckpt_path is None and use_topology:
        search_dirs = [
            PROJECT_ROOT / "outputs",
            PROJECT_ROOT / "experiments",
            PROJECT_ROOT / "checkpoints",
            PROJECT_ROOT / "saved_models",
        ]
        found_ckpts = []
        for d in search_dirs:
            if d.exists():
                found_ckpts.extend(d.rglob("best.pt"))
        if found_ckpts:
            logger.info("发现以下已有 checkpoint（可在配置中指定 v2_checkpoint_path 加载）：")
            for p in found_ckpts[:5]:
                logger.info(f"  {p}")
        else:
            logger.info("未发现已有 checkpoint，使用随机初始化权重。")

    # ── 设备 ──
    train_cfg = config["train"]
    requested_device = train_cfg.get("device", "cpu")
    if requested_device.startswith("cuda") and not torch.cuda.is_available():
        logger.warning("CUDA 不可用，自动回退到 CPU")
        requested_device = "cpu"
    device = torch.device(requested_device)

    # ── Smoke Test 模式 ──
    if args.smoke_test:
        run_smoke_test(
            model=model,
            train_loader=train_loader,
            topology_cache=topology_cache,
            use_topology=use_topology,
            device=device,
            num_classes=num_classes,
        )
        logger.info("Smoke test 完成。若需完整训练，去掉 --smoke_test 参数重新运行。")
        return

    # ── 构建 Trainer ──
    trainer = TopologyFusionTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        train_config=train_cfg,
        experiment_dir=experiment_dir,
        topology_cache=topology_cache,
        use_topology=use_topology,
        device=requested_device,
    )

    # ── 开始训练 ──
    logger.info(f"开始训练: {mode_str}")
    trainer.fit()
    logger.info(f"训练完成。最优验证集准确率: {trainer.best_val_accuracy:.4f}")

    # ── 最终评估 ──
    best_ckpt = experiment_dir / "checkpoints" / "best.pt"
    if best_ckpt.exists():
        logger.info("正在用 best.pt 进行最终评估 ...")
        checkpoint = torch.load(best_ckpt, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        model.eval()

        label_names = [idx_to_label[i] for i in range(num_classes)]
        evaluator = ClassificationEvaluator(num_classes=num_classes)

        y_true, y_pred = [], []
        with torch.no_grad():
            for batch in val_loader:
                waveform, label, filenames = (
                    (batch[0], batch[1], list(batch[2])) if use_topology and len(batch) == 3
                    else (batch[0], batch[1], None)
                )
                waveform = waveform.to(device)
                topo_emb = topology_cache.get_batch(filenames, device=device) if (
                    use_topology and filenames is not None and topology_cache is not None
                ) else None
                logits = model(waveform, topology_embedding=topo_emb)
                preds  = torch.argmax(logits, dim=1)
                y_pred.extend(preds.cpu().tolist())
                y_true.extend(label.tolist())

        result = evaluator.evaluate(y_true=y_true, y_pred=y_pred, label_names=label_names)
        result.print_report()

        # 保存评估结果
        output_dir = experiment_dir / "eval_val"
        output_dir.mkdir(exist_ok=True)
        with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(result.to_summary_dict(), f, ensure_ascii=False, indent=2)
        plot_confusion_matrix(
            confusion_matrix=result.confusion_matrix,
            label_names=label_names,
            normalize=True,
            figure_title=f"Confusion Matrix ({mode_str})",
            save_path=output_dir / "confusion_matrix.png",
        )
        logger.info(f"评估结果已保存: {output_dir}")

    logger.info(f"V4 训练与评估完成。实验产物: {experiment_dir}")


if __name__ == "__main__":
    main()