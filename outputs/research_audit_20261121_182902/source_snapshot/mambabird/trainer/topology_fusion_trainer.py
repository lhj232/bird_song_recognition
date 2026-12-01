# -*- coding: utf-8 -*-
"""
mambabird/trainer/topology_fusion_trainer.py

V4 拓扑融合训练器（V4新增，继承 BaseTrainer）。

与 BaseTrainer 的唯一区别：
    1. train_one_epoch() 中的 batch 解包：
       - use_topology=False: batch = (waveform, label)           → 等价V2
       - use_topology=True:  batch = (waveform, label, filename) → 多解包一个 filename
    2. use_topology=True 时，从 TopologyCache 读取 topology_embedding，
       然后调用 model.forward(waveform, topology_embedding=topo_emb)
    3. validate() 同理

所有 checkpoint 保存、TensorBoard 记录、调度器更新、
梯度裁剪、AMP、try/finally 等逻辑全部继承自 BaseTrainer，不重写。
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from mambabird.data.topology_cache import TopologyCache
from mambabird.metrics.classification_metrics import compute_classification_metrics
from mambabird.trainer.base_trainer import BaseTrainer
from mambabird.utils.logger import get_logger

logger = get_logger(__name__)


class TopologyFusionTrainer(BaseTrainer):
    """
    V4 拓扑融合训练器。

    继承 BaseTrainer，仅覆盖：
        - train_one_epoch()：增加 topology_embedding 获取与传入逻辑
        - validate()：增加 topology_embedding 获取与传入逻辑

    其余方法（fit / save_checkpoint / _build_optimizer / _build_scheduler）
    全部继承自 BaseTrainer，不重写。
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        train_config: Dict[str, Any],
        experiment_dir: Union[str, Path],
        topology_cache: Optional[TopologyCache],
        use_topology: bool,
        device: Optional[str] = None,
    ) -> None:
        """
        参数：
            model:           TopologyFusionModel 实例
            train_loader:    训练集 DataLoader（use_topology=True时需return_filename=True）
            val_loader:      验证集 DataLoader（同上）
            train_config:    训练超参配置字典
            experiment_dir:  实验产物目录
            topology_cache:  TopologyCache 实例（use_topology=False时可传None）
            use_topology:    是否启用拓扑融合
            device:          计算设备
        """
        super().__init__(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            train_config=train_config,
            experiment_dir=experiment_dir,
            device=device,
        )
        self.topology_cache = topology_cache
        self.use_topology = use_topology

        if use_topology and topology_cache is None:
            logger.warning(
                "use_topology=True 但 topology_cache 为 None，"
                "训练时将使用零向量填充 topology embedding。"
            )

        if use_topology and topology_cache is not None and not topology_cache.is_loaded:
            logger.warning(
                "topology_cache 未能成功加载，"
                "请确认已运行 scripts/cache_topology_features.py。"
            )

    def _unpack_batch(self, batch):
        """
        解包 DataLoader batch，处理两种格式：
            - use_topology=False: (waveform, label)           → 2-tuple
            - use_topology=True:  (waveform, label, filename) → 3-tuple
        """
        if self.use_topology:
            if len(batch) == 3:
                waveform, label, filenames = batch
                return waveform, label, list(filenames)
            else:
                logger.warning(
                    "use_topology=True 但 batch 只有2个元素，"
                    "请确认 DataLoader 的 return_filename=True。"
                    "本 step 将使用零向量填充 topology embedding。"
                )
                waveform, label = batch
                return waveform, label, None
        else:
            waveform, label = batch[0], batch[1]
            return waveform, label, None

    def _get_topology_embedding(
        self,
        filenames: Optional[List[str]],
        batch_size: int,
    ) -> Optional[torch.Tensor]:
        """
        从 cache 读取 topology embedding。

        返回：
            use_topology=True:  (B, topology_dim) Tensor（在CPU上，forward时会移到正确device）
            use_topology=False: None（model.forward不需要）
        """
        if not self.use_topology:
            return None

        if self.topology_cache is None or filenames is None:
            # cache 不可用：返回零向量（不中断训练，但会影响效果）
            embed_dim = getattr(self.topology_cache, "embed_dim", 128) or 128
            return torch.zeros(batch_size, embed_dim, dtype=torch.float32)

        return self.topology_cache.get_batch(filenames, device="cpu")

    def train_one_epoch(self, epoch: int) -> Dict[str, float]:
        """
        覆盖 BaseTrainer.train_one_epoch()，增加 topology cache 查询逻辑。
        其余（梯度裁剪/AMP/TensorBoard记录/调度器）全部保持与 BaseTrainer 一致。
        """
        self.model.train()

        log_interval = self.train_config.get("log_interval_steps", 10)
        grad_clip_norm = self.train_config.get("gradient_clip_norm", None)

        total_loss = 0.0
        num_batches = 0

        for batch_idx, batch in enumerate(self.train_loader):
            # ── 解包 batch ──
            waveform, label, filenames = self._unpack_batch(batch)
            waveform = waveform.to(self.device, non_blocking=self._non_blocking)
            label    = label.to(self.device, non_blocking=self._non_blocking)

            # ── 获取 topology embedding（若 use_topology=True）──
            topo_emb = self._get_topology_embedding(filenames, batch_size=waveform.shape[0])

            self.optimizer.zero_grad()

            with torch.amp.autocast("cuda", enabled=self.use_amp):
                # ── 前向（TopologyFusionModel 接口）──
                logits = self.model(waveform, topology_embedding=topo_emb)
                loss   = self.criterion(logits, label)

            self.grad_scaler.scale(loss).backward()

            if grad_clip_norm is not None:
                self.grad_scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip_norm)

            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()

            total_loss    += loss.item()
            num_batches   += 1
            self.global_step += 1

            if (batch_idx + 1) % log_interval == 0:
                self.tb_logger.log_scalar("train/loss_step", loss.item(), self.global_step)
                logger.info(
                    f"[Epoch {epoch}] [Step {batch_idx + 1}/{len(self.train_loader)}] "
                    f"loss={loss.item():.4f}"
                    f"{' [topo]' if self.use_topology else ''}"
                )

        if self.scheduler is not None:
            self.scheduler.step()

        avg_loss = total_loss / max(num_batches, 1)
        self.tb_logger.log_scalar("train/loss_epoch", avg_loss, epoch)

        return {"train_loss": avg_loss}

    @torch.no_grad()
    def validate(self, epoch: int) -> Dict[str, float]:
        """
        覆盖 BaseTrainer.validate()，增加 topology cache 查询逻辑。
        """
        self.model.eval()

        total_loss   = 0.0
        num_batches  = 0
        all_predictions = []
        all_labels      = []

        for batch in self.val_loader:
            waveform, label, filenames = self._unpack_batch(batch)
            waveform = waveform.to(self.device, non_blocking=self._non_blocking)
            label    = label.to(self.device, non_blocking=self._non_blocking)

            topo_emb = self._get_topology_embedding(filenames, batch_size=waveform.shape[0])

            with torch.amp.autocast("cuda", enabled=self.use_amp):
                logits = self.model(waveform, topology_embedding=topo_emb)
                loss   = self.criterion(logits, label)

            total_loss  += loss.item()
            num_batches += 1

            predictions = torch.argmax(logits, dim=1)
            all_predictions.extend(predictions.cpu().tolist())
            all_labels.extend(label.cpu().tolist())

        avg_loss = total_loss / max(num_batches, 1)
        metrics  = compute_classification_metrics(all_labels, all_predictions)
        metrics["val_loss"] = avg_loss

        self.tb_logger.log_scalars(
            {
                "val/loss_epoch": avg_loss,
                "val/accuracy":   metrics["accuracy"],
                "val/f1_macro":   metrics["f1_macro"],
            },
            step=epoch,
        )

        return metrics