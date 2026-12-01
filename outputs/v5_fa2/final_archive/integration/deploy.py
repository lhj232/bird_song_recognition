# -*- coding: utf-8 -*-
"""
mambabird/v5/deploy.py

FA-2 / LNRF 的**部署适配层**（纯新增文件，不修改任何既有模型/服务代码）。

设计目标：
  * 不改变系统既有的 `BirdSoundClassifier` / `LegacyAudioMambaBackbone` /
    `build_topology_fusion_model` 接口；
  * 只提供"按配置构建 + 加载 checkpoint + 取 softmax 概率"三个函数；
  * 把 LNRF 的推理约束（μ/σ buffer、固定头部训练裁剪、LogMel 参数）显式记录在
    `FA2_INFERENCE_SPEC` 里，避免部署时依赖训练脚本。

典型用法（服务层）：
    from mambabird.v5.deploy import build_fa2_model
    model = build_fa2_model(config_yaml_path, num_classes=182)
    model.load_state_dict(torch.load(ckpt)["model_state_dict"])   # 严格加载
"""
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn as nn
import yaml

from mambabird.v5.freq_nonlinear import (TRAIN_LOGMEL_MEAN, TRAIN_LOGMEL_STD,
                                         M0LNRFModel, LocalNonlinearResidual)

# 部署规格（记录版本、映射与推理配置，便于服务层暴露与审计）
FA2_INFERENCE_SPEC: Dict[str, Any] = {
    "arch": "m0+lnrf",
    "version": "v5-fa2",
    "num_classes": 182,
    "params": 507248,
    "param_breakdown": {"m0": 507190, "lnrf": 58},
    "lnrf": {"channels": 8, "kernel": 5, "norm": "fixed", "pad_mode": "replicate",
             "beta_init": 1.0},
    "logmel": {"type": "logmel", "n_mels": 128, "n_fft": 1024, "hop_length": 320,
               "win_length": 1024, "fmin": 0, "fmax": 16000, "sample_rate": 32000},
    "standardization": {"mean": TRAIN_LOGMEL_MEAN, "std": TRAIN_LOGMEL_STD,
                        "note": "存在 persistent buffer 中，随 checkpoint 保存；加载后以 checkpoint 内数值为准"},
    "training_crop": "head",          # 训练与验证均为固定头部 5 秒
    "clip_seconds": 5.0,
    "sample_rate": 32000,
    "device_requirement": "cuda",     # mamba_ssm 1.1.3 的 causal_conv1d/selective_scan 仅支持 CUDA
    "checkpoint_format": "v5（含 'model_state_dict'；LNRF 参数与 μ/σ buffer 都在其中）",
    "evaluation_protocol": "五窗口等间隔（0/25/50/75/100%）softmax 概率平均",
}


def build_fa2_model(config_path: Union[str, "os.PathLike"], num_classes: int = 182,
                    device: Optional[Union[str, torch.device]] = None) -> nn.Module:
    """按实验配置快照构建 M0+LNRF 模型（不加载权重、不改变训练侧的类）。"""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if "model" not in cfg:
        raise KeyError(f"配置缺少 'model' 段（FA-2 需要 config_snapshot.yaml）: {config_path}")
    cfg["model"].setdefault("type", "m0")
    cfg["model"].setdefault("topo_control", "none")
    cfg["model"].setdefault("fa2", {"channels": 8, "kernel": 5, "beta_init": 1.0,
                                    "norm": "fixed", "pad_mode": "replicate"})
    n_mels = int((cfg.get("frontend") or {}).get("n_mels", 128))
    if n_mels != 128:
        raise ValueError(f"FA-2 训练时 n_mels=128，配置为 {n_mels}，不兼容")
    model = M0LNRFModel(cfg, num_classes=num_classes)
    if device is not None:
        model = model.to(device)
    model.eval()
    return model


def load_fa2_checkpoint(model: nn.Module, ckpt_path: Union[str, "os.PathLike"],
                        device: Optional[Union[str, torch.device]] = None,
                        strict: bool = True) -> Dict[str, Any]:
    """严格加载 FA-2 checkpoint，并校验 LNRF 的 μ/σ 是否随 checkpoint 恢复。"""
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if "model_state_dict" not in ck:
        raise KeyError(f"checkpoint 缺少 'model_state_dict': {ckpt_path}")
    missing, unexpected = model.load_state_dict(ck["model_state_dict"], strict=strict)
    if device is not None:
        model = model.to(device)
    model.eval()
    ln = getattr(model, "lnrf", None)
    meta = {"epoch": int(ck.get("epoch", -1)), "keys": len(ck["model_state_dict"]),
            "missing": list(missing), "unexpected": list(unexpected),
            "mu": float(ln.mu) if ln is not None else None,
            "sig": float(ln.sig) if ln is not None else None}
    if ln is not None:
        if abs(meta["mu"] - TRAIN_LOGMEL_MEAN) > 1e-5 or abs(meta["sig"] - TRAIN_LOGMEL_STD) > 1e-5:
            raise ValueError(f"checkpoint 中的标准化统计量与训练常量不一致: "
                             f"μ={meta['mu']:.6f} σ={meta['sig']:.6f}")
    return meta


@torch.no_grad()
def predict_probs(model: nn.Module, segments: Union[np.ndarray, Sequence[np.ndarray]],
                  device: Union[str, torch.device] = "cuda", batch_size: int = 16) -> np.ndarray:
    """对一批 5 秒片段（每个 (160000,)）输出 softmax 概率，形状 (N, 182)。"""
    if isinstance(segments, np.ndarray) and segments.ndim == 1:
        segments = [segments]
    arr = np.stack([np.asarray(s, dtype=np.float32) for s in segments], axis=0)
    outs: List[np.ndarray] = []
    for i in range(0, len(arr), batch_size):
        xb = torch.from_numpy(arr[i:i + batch_size]).to(device)
        outs.append(torch.softmax(model(xb, None).float(), dim=1).cpu().numpy())
    return np.concatenate(outs, axis=0)


def make_windows(wav: np.ndarray, sample_rate: int = 32000,
                 window_seconds: float = 5.0, hop_seconds: float = 2.5) -> List[np.ndarray]:
    """与现有服务层一致的滑窗规则（不足一窗则补零到一窗）。"""
    win = int(round(window_seconds * sample_rate))
    hop = int(round(hop_seconds * sample_rate))
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    if len(wav) <= win:
        out = wav[:win] if len(wav) >= win else np.concatenate([wav, np.zeros(win - len(wav), np.float32)])
        return [out]
    starts = list(range(0, len(wav) - win + 1, hop))
    if starts[-1] != len(wav) - win:
        starts.append(len(wav) - win)
    return [wav[s:s + win] for s in starts]


def predict_audio(model: nn.Module, wav: np.ndarray, sample_rate: int = 32000,
                  device: Union[str, torch.device] = "cuda",
                  head_only: bool = False) -> Dict[str, Any]:
    """整段音频推理：返回逐窗概率与概率平均（与系统 `predict()` 的聚合方式一致）。

    head_only=True 时只取开头 5 秒（与 FA-2 训练/验证的裁剪一致）。
    """
    if sample_rate != FA2_INFERENCE_SPEC["sample_rate"]:
        raise ValueError(f"需要 {FA2_INFERENCE_SPEC['sample_rate']} Hz，收到 {sample_rate} Hz")
    segs = make_windows(wav, sample_rate)
    if head_only:
        segs = segs[:1]
    probs = predict_probs(model, segs, device=device)
    return {"window_probs": probs, "agg_probs": probs.mean(axis=0), "num_windows": len(segs)}
