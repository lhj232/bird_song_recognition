# -*- coding: utf-8 -*-
"""
mambabird/v5/freq_nonlinear.py   （round-2 修正版）

FA-2 / LNRF：Local Nonlinear Residual Filter（频率局部非线性残差滤波）

    U = GELU( Conv2d(1 → C, kernel=(k,1), padding=(k//2,0)) ( Zn(X) ) )     (B, C, 128, T)
    R = Conv2d(C → 1, kernel=(1,1)) (U)                                      (B, 1, 128, T)  ← 零初始化
    X' = X + beta * R
    Y  = input_proj( flatten(X') )                                           ← 原 input_proj 不变

round-2 的两处修正（均在**分支内部**，主路径 LogMel / SpecAugment / 主干 / 分类头都不变）：

1. `Zn`（分支输入归一化，解决 LogMel 未归一化导致 GELU 失效）：
     norm="none"      : Zn(x) = x                                  （round-1 规格，仅作对照）
     norm="fixed"     : Zn(x) = (x - MU) / SIG                     （**推荐**；MU/SIG 来自训练集统计）
     norm="layernorm" : Zn(x) = per-frame LayerNorm over 128 mel   （无仿射参数；带内统计依赖）
   `fixed` 是**全局仿射变换**，等价于对局部卷积权重做一个固定缩放 → 不改变函数类，
   只把 GELU 的工作点移到有效区间；`layernorm` 则引入 per-frame 的全频带统计依赖（非线性），
   使分支对逐帧响度不变，但会新增一个不属于原设计的非线性算子。
   两种方案都**不增加可训练参数**（LN 无仿射参数；MU/SIG 是 persistent buffer，随 checkpoint 保存、可精确恢复）。

2. `pad_mode`（mel 边界填充）：
     "zeros"     : 在 dB 空间补 0（0 dB 不是中性的，会在 mel 两端造出人工台阶）
     "replicate" : 复制边界 mel 值（**推荐**）；时间维 padding=0，仍然完全不碰时间轴

参数：C·k + C（局部卷积） + C + 1（输出卷积） + 1（beta） = 7C + 2；C=8,k=5 → **58**。
初始化：输出卷积零初始化 → R ≡ 0 → X' = X → 与 M0 逐位相同。
"""
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from mambabird.v5.specaugment import SpecAugModel

# 训练集 LogMel 全局统计（仅 train split；固定 seed 抽样 6000 条，覆盖 181/182 类
# 见 outputs/v5_fa2_audit/train_logmel_stats_sample6k.json；存为 persistent buffer，随 checkpoint 保存）
TRAIN_LOGMEL_MEAN = -23.422598
TRAIN_LOGMEL_STD = 20.915640


class LocalNonlinearResidual(nn.Module):
    def __init__(self, channels: int = 8, kernel: int = 5, beta_init: float = 1.0,
                 norm: str = "fixed", pad_mode: str = "replicate", n_mels: int = 128,
                 logmel_mean: float = TRAIN_LOGMEL_MEAN, logmel_std: float = TRAIN_LOGMEL_STD) -> None:
        super().__init__()
        if kernel % 2 != 1:
            raise ValueError(f"kernel 必须为奇数，收到 {kernel}")
        if norm not in ("none", "fixed", "layernorm"):
            raise ValueError("norm 只能是 none / fixed / layernorm")
        if pad_mode not in ("zeros", "replicate"):
            raise ValueError("pad_mode 只能是 zeros / replicate")
        self.channels, self.kernel = int(channels), int(kernel)
        self.norm, self.pad_mode = norm, pad_mode
        self.local = nn.Conv2d(1, self.channels, kernel_size=(self.kernel, 1),
                               padding=(self.kernel // 2, 0), bias=True,
                               padding_mode=self.pad_mode)
        self.out = nn.Conv2d(self.channels, 1, kernel_size=(1, 1), bias=True)
        nn.init.zeros_(self.out.weight)          # 零初始化 → 分支输出恒为 0
        nn.init.zeros_(self.out.bias)
        self.beta = nn.Parameter(torch.tensor(float(beta_init)))
        if norm == "layernorm":
            self.ln = nn.LayerNorm(n_mels, elementwise_affine=False)   # 无仿射参数
        else:
            self.ln = None
        if norm == "fixed":
            self.register_buffer("mu", torch.tensor(float(logmel_mean)), persistent=True)
            self.register_buffer("sig", torch.tensor(float(logmel_std)), persistent=True)
        else:
            self.mu = self.sig = None

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        if self.norm == "none":
            return x
        if self.norm == "fixed":
            return (x - self.mu) / self.sig
        b, c, m, t = x.shape
        return self.ln(x.squeeze(1).transpose(1, 2)).transpose(1, 2).unsqueeze(1)

    def branch_output(self, x: torch.Tensor) -> torch.Tensor:
        """返回 beta * R（不叠加到 x），供数值诊断。"""
        return self.beta * self.out(F.gelu(self.local(self.normalize(x))))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.branch_output(x)

    def extra_repr(self) -> str:
        return (f"channels={self.channels}, kernel={self.kernel}, "
                f"norm={self.norm}, pad_mode={self.pad_mode}")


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
            norm=str(fa.get("norm", "fixed")),
            pad_mode=str(fa.get("pad_mode", "replicate")),
            n_mels=int(cfg["frontend"].get("n_mels", 128)),
            logmel_mean=float(fa.get("logmel_mean", TRAIN_LOGMEL_MEAN)),
            logmel_std=float(fa.get("logmel_std", TRAIN_LOGMEL_STD)),
        )

    def forward(self, waveform: torch.Tensor, topo: Optional[torch.Tensor] = None) -> torch.Tensor:
        feats = self.frontend(waveform)                        # (B,1,128,T)
        if self.specaugment is not None and self.specaugment.enabled and self.training:
            feats = self.specaugment(feats)                    # 仅训练阶段
        feats = self.lnrf(feats)                               # FA-2：初始化时恒等
        return self.backbone(feats)

