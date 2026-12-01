# -*- coding: utf-8 -*-
"""
backend/services/model_features.py

【新增文件】V5 模型中间特征提取（仅供可视化，不改变推理）。

提取内容（全部来自真实 forward，且**不修改任何模型代码**——只调用模型已有的子模块）：

V5-M0-SpecAug（SpecAugModel / AudioMamba）
    LogMel (B,1,128,501)
      → input_proj                      (B,501,128)
      → 4 × [LayerNorm → SelectiveSSMBlock → 残差相加]   逐层输出可提取
      → final_norm → mean(dim=1) → classifier_head
    本模块返回：最后一层残差和之后的 (B,501,128) 时序特征（pooled 之前的主干输出），
    以及逐层通道能量画像；并对 logits 做**逐位一致性校验**（与 model(w) 比对）。

V5-FA2-LNRF（M0LNRFModel）
    X  = LogMel（SpecAugment 之后，进入 LNRF 之前）
    Z  = (X − μ)/σ
    U  = GELU(Conv2d(1→8, k=(5,1), pad=(2,0), replicate)(Z))
    R  = Conv2d(8→1, k=(1,1))(U)
    X' = X + β·R
    本模块返回：X（原始）、R（未乘 β 的分支输出）、β·R（**残差贡献**）、X'（增强后），
    以及 β / μ / σ 与残差统计；同样做 logits 一致性校验（用 X' 走主干）。

安全约定：eval() + torch.no_grad()，SpecAugment 不生效；所有张量先转 CPU 再转 list；
不缓存、不写盘；不做任何参数更新。
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from backend.services.audio_spectra import to_jsonable

import numpy as np
import torch
import torch.nn.functional as F

MAX_COLS = 160          # 时间方向池化上限（控制 JSON 体积）
MAX_CHANNELS = 128


def _to_numpy(t: torch.Tensor) -> np.ndarray:
    return t.detach().float().cpu().numpy()


def _pool_time(mat: np.ndarray, max_cols: int = MAX_COLS, mode: str = "max") -> tuple[np.ndarray, int]:
    """(rows, T) 沿时间方向块池化；dB/激活用 max，签名量（残差）用 mean。"""
    r, c = mat.shape
    cs = max(1, math.ceil(c / max_cols))
    out = np.empty((r, math.ceil(c / cs)), dtype=np.float32)
    for j in range(out.shape[1]):
        blk = mat[:, j * cs:(j + 1) * cs]
        out[:, j] = (np.max(blk, axis=1) if mode == "max" else np.mean(blk, axis=1))
    return out, cs


def _round_list(a: np.ndarray, digits: int = 4) -> List[List[float]]:
    return np.round(a.astype(np.float64), digits).tolist()


def _model_by_name(name: str):
    from backend.services.model_service import model_service

    m = model_service.models.get(name)
    if m is None:
        raise KeyError(f"未知模型: {name}（可用: {list(model_service.models)}）")
    if not m.loaded:
        if not m.load():
            raise RuntimeError(f"模型 {name} 加载失败: {m.load_error}")
    return m


def available_models() -> List[Dict[str, Any]]:
    from backend.services.model_service import model_service

    out = []
    for name, m in model_service.models.items():
        kind = "fa2" if name.startswith("v5_fa2") else ("m0" if name.startswith("v5_m0") else "other")
        if kind == "other":
            continue
        out.append({"name": name, "display_name": m.display_name, "kind": kind,
                    "loaded": bool(m.loaded), "num_classes": m.num_classes})
    return out


def _prepare_window(model, y: np.ndarray, sample_rate: int, start_s: float, dur_s: float):
    """切出与识别服务一致的 5 s 窗口（浮点秒 → 采样点），返回 (B, N) 张量。"""
    import torchaudio

    sr_model = 32000
    w = torch.from_numpy(np.asarray(y, dtype=np.float32)).reshape(1, -1)
    if int(sample_rate) != sr_model:
        w = torchaudio.functional.resample(w, int(sample_rate), sr_model)
        sample_rate = sr_model
    n = int(round(dur_s * sample_rate))
    s0 = int(round(start_s * sample_rate))
    seg = w[0, s0:s0 + n]
    if seg.numel() < n:
        seg = F.pad(seg, (0, n - seg.numel()))
    dev = next(model.parameters()).device
    return seg.reshape(1, -1).to(dev), n / sample_rate


@torch.no_grad()
def extract_m0(model, y: np.ndarray, sample_rate: int, start_s: float, dur_s: float) -> Dict[str, Any]:
    """M0：提取 Mamba 主干末端时序特征（pooled 之前），并校验与 logits 一致。"""
    was_training = model.training
    model.eval()
    try:
        xb, real_dur = _prepare_window(model, y, sample_rate, start_s, dur_s)
        bb = model.backbone
        feats = model.frontend(xb)                                   # (1,1,128,T)
        b, c, m_, t = feats.shape
        x = feats.permute(0, 3, 1, 2).contiguous().view(b, t, c * m_)
        x = bb.input_proj(x)
        layer_maps = []
        for blk, norm in zip(bb.mamba_layers, bb.layer_norms):
            yblk = blk(norm(x))
            x = x + yblk
            layer_maps.append(_to_numpy(x)[0])                       # (T,128)
        x = bb.final_norm(x)
        pooled = x.mean(dim=1)
        logits_recomputed = bb.classifier_head(pooled)
        logits_model = model(xb, None)
        max_diff = float((logits_recomputed - logits_model).abs().max())

        feat = _to_numpy(x)[0]                                       # (T,128) 主干末端特征
        mat = feat.T                                                 # (128,T) 通道×时间
        pooled_mat, cs = _pool_time(mat, MAX_COLS, mode="max")
        # 通道画像
        ch_mean = mat.mean(axis=1)
        ch_std = mat.std(axis=1)
        tprof = mat.mean(axis=0)
        top_ch = np.argsort(-np.abs(ch_mean))[:12].astype(int).tolist()
        times = (np.arange(mat.shape[1]) * 320 / 32000.0)
        return to_jsonable({
            "kind": "m0",
            "model": "V5-M0-SpecAug",
            "source": "AudioMamba 主干：4×[LayerNorm→SSM→残差] 之后、final_norm 之后、mean 池化之前",
            "layer": "backbone.mamba_layers[3] 的残差和 → backbone.final_norm",
            "map": _round_list(pooled_mat),                        # (128, ≤160) 通道×时间
            "map_shape_raw": [int(mat.shape[0]), int(mat.shape[1])],
            "col_stride": int(cs),
            "time_axis_s": np.round(times[::cs], 4).tolist(),
            "channel_mean": np.round(ch_mean, 4).tolist(),
            "channel_std": np.round(ch_std, 4).tolist(),
            "time_profile": np.round(tprof[::cs], 4).tolist(),
            "top_channels": top_ch,
            "normalization": "无（原始激活值）；前端可按通道 z-score 显示，面板会注明",
            "stats": {"feat_mean": float(mat.mean()), "feat_std": float(mat.std()),
                      "feat_abs_max": float(np.abs(mat).max())},
            "layers_available": len(layer_maps),
            "consistency": {"logits_max_abs_diff_vs_model": max_diff,
                            "passed": bool(max_diff < 1e-4)},
            "window": {"start_s": float(start_s), "end_s": float(start_s + real_dur),
                       "duration_s": float(real_dur)},
        })
    finally:
        model.train(was_training)


@torch.no_grad()
def extract_fa2(model, y: np.ndarray, sample_rate: int, start_s: float, dur_s: float) -> Dict[str, Any]:
    """FA2：提取 LNRF 的 X / R / β·R / X'，并校验残差公式与 logits 一致。"""
    was_training = model.training
    model.eval()
    try:
        xb, real_dur = _prepare_window(model, y, sample_rate, start_s, dur_s)
        ln = getattr(model, "lnrf", None)
        if ln is None:
            raise RuntimeError("该模型没有 lnrf 模块")
        bb = model.backbone
        X = model.frontend(xb)                                       # (1,1,128,T)
        Z = ln.normalize(X)
        U = F.gelu(ln.local(Z))
        R = ln.out(U)                                                # (1,1,128,T)
        beta = ln.beta.detach()
        contrib = beta * R
        Xp = X + contrib

        # 用 X' 走主干，校验与 model(xb) 一致（同时验证 X' = X + β·R 的公式成立）
        b, c, m_, t = Xp.shape
        h = Xp.permute(0, 3, 1, 2).contiguous().view(b, t, c * m_)
        h = bb.input_proj(h)
        for blk, norm in zip(bb.mamba_layers, bb.layer_norms):
            h = h + blk(norm(h))
        h = bb.final_norm(h)
        logits_re = bb.classifier_head(h.mean(dim=1))
        logits_model = model(xb, None)
        max_diff = float((logits_re - logits_model).abs().max())

        Xn = _to_numpy(X)[0, 0]          # (128,T)
        Rn = _to_numpy(R)[0, 0]
        Cn = _to_numpy(contrib)[0, 0]
        Pn = _to_numpy(Xp)[0, 0]
        pooled_X, cs = _pool_time(Xn, MAX_COLS, "max")
        pooled_C, _ = _pool_time(Cn, MAX_COLS, "mean")
        pooled_P, _ = _pool_time(Pn, MAX_COLS, "max")
        # 残差的对称色标范围（正负分别取 P99，避免极端值压扁色带）
        pos = float(np.percentile(Cn[Cn > 0], 99)) if (Cn > 0).any() else 0.0
        neg = float(np.percentile(Cn[Cn < 0], 1)) if (Cn < 0).any() else 0.0
        ratio = float(np.linalg.norm(Cn) / (np.linalg.norm(Xn) + 1e-12))
        times = np.arange(Xn.shape[1]) * 320 / 32000.0
        return to_jsonable({
            "kind": "fa2",
            "model": "V5-FA2-LNRF",
            "source": "LNRF 分支：Z=(X−μ)/σ → Conv2d(1→8,k=(5,1)) → GELU → Conv2d(8→1) → ×β → 残差",
            "layer": "model.lnrf（local/out/beta）与 model.frontend 输出",
            "map_logmel": _round_list(pooled_X),
            "map_residual": _round_list(pooled_C),
            "map_enhanced": _round_list(pooled_P),
            "map_shape_raw": [int(Xn.shape[0]), int(Xn.shape[1])],
            "col_stride": int(cs),
            "time_axis_s": np.round(times[::cs], 4).tolist(),
            "residual_range": {"neg": neg, "pos": pos, "abs_max": float(np.abs(Cn).max())},
            "lnrf_params": {"beta": float(beta), "mu": float(ln.mu), "sigma": float(ln.sig),
                            "channels": int(ln.channels), "kernel": int(ln.kernel),
                            "norm": str(ln.norm), "pad_mode": str(ln.pad_mode)},
            "stats": {
                "lnrf_response_mean": float(Rn.mean()), "lnrf_response_std": float(Rn.std()),
                "residual_mean": float(Cn.mean()), "residual_std": float(Cn.std()),
                "residual_rms": float(np.sqrt((Cn ** 2).mean())),
                "input_rms": float(np.sqrt((Xn ** 2).mean())),
                "residual_to_input_ratio": ratio,
                "residual_to_input_rms_ratio": float(np.sqrt((Cn ** 2).mean()) /
                                                     (np.sqrt((Xn ** 2).mean()) + 1e-12)),
            },
            "consistency": {"logits_max_abs_diff_vs_model": max_diff,
                            "residual_formula": "X' = X + β·R（已用 X' 重跑主干并与 model(xb) 比对）",
                            "passed": bool(max_diff < 1e-4)},
            "window": {"start_s": float(start_s), "end_s": float(start_s + real_dur),
                       "duration_s": float(real_dur)},
            "caveat": "LNRF 响应强不等于该时频区域对最终分类有因果贡献；本图不是注意力图/因果解释图。",
        })
    finally:
        model.train(was_training)


def windows_for(duration: float, win: float = 5.0, hop: float = 2.5) -> List[Dict[str, Any]]:
    """与识别服务一致的窗口划分（5 s 窗 / 2.5 s 步长，末尾不足一窗补最后一个窗口）。"""
    if duration <= win:
        return [{"index": 0, "start": 0.0, "end": round(duration, 3)}]
    starts = []
    s = 0.0
    while s + win <= duration + 1e-6:
        starts.append(s)
        s += hop
    if not starts or abs(starts[-1] + win - duration) > 1e-6:
        starts.append(max(0.0, duration - win))
    return [{"index": i, "start": round(s0, 3), "end": round(s0 + win, 3)} for i, s0 in enumerate(starts)]


def run_extraction(y, sr: int, model_name: str, window_idx: int = 0,
                   win: float = 5.0, hop: float = 2.5,
                   record: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """统一入口：按模型类型提取特征，并附带窗口列表与记录信息（供两个路由共用）。"""
    from backend.services.model_service import model_service

    sm = model_service.models.get(model_name)
    if sm is None:
        raise KeyError(f"未知模型: {model_name}（可用: {list(model_service.models)}）")
    if not sm.loaded and not sm.load():
        raise RuntimeError(f"模型未加载: {sm.load_error}")
    wins = windows_for(len(y) / sr, win, hop)
    idx = max(0, min(int(window_idx), len(wins) - 1))
    w = wins[idx]
    if model_name.startswith("v5_fa2"):
        payload = extract_fa2(sm.model, y, sr, w["start"], win)
    else:
        payload = extract_m0(sm.model, y, sr, w["start"], win)
    payload["windows"] = wins
    payload["window_index"] = idx
    payload["record"] = record or {}
    payload["models_available"] = available_models()
    return to_jsonable(payload)
