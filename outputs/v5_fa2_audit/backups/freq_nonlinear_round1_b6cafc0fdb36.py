# -*- coding: utf-8 -*-
"""
mambabird/v5/freq_nonlinear.py

FA-2 / LNRF：Local Nonlinear Residual Filter（频率局部非线性残差滤波）

    U = GELU( Conv2d(1 → C, kernel=(k,1), padding=(k//2,0)) (X) )        (B, C, 128, T)
    R = Conv2d(C → 1, kernel=(1,1)) (U)                                  (B, 1, 128, T)   ← 零初始化
    X' = X + beta * R
    Y  = input_proj( flatten(X') )                                       ← 原 input_proj 不变

- 卷积只沿 Mel 频率轴（H=128），时间轴 kernel=1、padding=0 → 时间维不动
- `Conv2d(C→1)` 权重与 bias 零初始化 ⇒ R ≡ 0 ⇒ X' = X ⇒ 与 M0 **逐位相同**
- beta 可学习标量，init=1.0（**不能为 0**：若 beta=0 且输出层零初始化，两支互相锁死）
- 可选 `norm`（仅分支内部，不影响主路径）：`none`（设计规格）或 `layernorm`（诊断用，
  因为 LogMel 是未归一化的 dB 值，默认 init 下 GELU 的预激活可能过大/过小）
"""
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from mambabird.v5.specaugment import SpecAugModel


class LocalNonlinearResidual(nn.Module):
    def __init__(self, channels: int = 8, kernel: int = 5, beta_init: float = 1.0,
                 norm: str = "none", n_mels: int = 128) -> None:
        super().__init__()
        if kernel % 2 != 1:
            raise ValueError(f"kernel 必须为奇数，收到 {kernel}")
        if norm not in ("none", "layernorm"):
            raise ValueError("norm 只能是 none / layernorm")
        self.channels = int(channels)
        self.kernel = int(kernel)
        self.norm = norm
        self.local = nn.Conv2d(1, self.channels, kernel_size=(self.kernel, 1),
                               padding=(self.kernel // 2, 0), bias=True)
        self.out = nn.Conv2d(self.channels, 1, kernel_size=(1, 1), bias=True)
        nn.init.zeros_(self.out.weight)      # 零初始化 → 分支输出恒为 0
        nn.init.zeros_(self.out.bias)
        self.beta = nn.Parameter(torch.tensor(float(beta_init)))
        if norm == "layernorm":
            self.ln = nn.LayerNorm(n_mels)   # 沿 mel 维（每帧独立）
        else:
            self.ln = None

    def branch_output(self, x: torch.Tensor) -> torch.Tensor:
        """返回 beta * R（不叠加到 x），供数值诊断。"""
        z = x
        if self.ln is not None:
            b, c, m, t = x.shape
            z = self.ln(x.squeeze(1).transpose(1, 2)).transpose(1, 2).unsqueeze(1)  # (B,1,M,T)
        u = F.gelu(self.local(z))
        r = self.out(u)
        return self.beta * r

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.branch_output(x)

    def extra_repr(self) -> str:
        return f"channels={self.channels}, kernel={self.kernel}, norm={self.norm}"


class M0LNRFModel(SpecAugModel):
    """M0 + LNRF。除插入一个零初始化频率分支外，与 SpecAugModel(M0) 完全一致。"""

    def __init__(self, cfg: Dict[str, Any], num_classes: int) -> None:
        super().__init__(cfg, num_classes)
        if self.model_type != "m0":
            raise ValueError("M0LNRFModel 只支持 model_type='m0'")
        fa = (cfg.get("model", {}) or {}).get("fa2", {}) or {}
        self.lnrf = LocalNonlinearResidual(
            channels=int(fa.get("channels", 8)),
            kernel=int(fa.get("kernel", 5)),
            beta_init=float(fa.get("beta_init", 1.0)),
            norm=str(fa.get("norm", "none")),
            n_mels=int(cfg["frontend"].get("n_mels", 128)),
        )

    def forward(self, waveform: torch.Tensor, topo: Optional[torch.Tensor] = None) -> torch.Tensor:
        feats = self.frontend(waveform)                        # (B,1,128,T)
        if self.specaugment is not None and self.specaugment.enabled and self.training:
            feats = self.specaugment(feats)                    # 仅训练阶段
        feats = self.lnrf(feats)                               # FA-2：初始化时恒等
        return self.backbone(feats)
