# -*- coding: utf-8 -*-
"""模型元数据只读接口：五条路线的结构、参数、评测口径与冻结信息。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter

from backend.services.model_service import _model_cfg, model_service

router = APIRouter(prefix="/api/models", tags=["models"])

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_WABAD = _PROJECT_ROOT / "outputs/external_validation/wabad_final_report_v2/bootstrap_percentile_bca.csv"

_ROLE = {
    "v5_m0_specaug": "M0-SpecAug：AudioMamba 基础对照（无 LNRF）",
    "v5_fa2_lnrf": "FA2-HeadCrop A42：随机裁剪消融的固定头部对照组",
    "v6_fa2_randomcrop": "FA2-RandomCrop B42：最终推荐模型（系统默认）",
    "perch_mlp_s42": "Perch-MLP seed42：Perch 2.0 冻结编码器 + 本项目 MLP 头（对照）",
    "perch_fusion_s42": "Mamba(A42)+Perch 融合 seed42：融合对照（未证明稳定增益）",
}


def _model_block(name: str, cfg: dict, info: dict) -> dict[str, Any]:
    extra = cfg.get("extra") or {}
    return {
        "id": name,
        "display_name": cfg.get("display_name", name),
        "display_name_cn": cfg.get("display_name_cn", cfg.get("display_name", name)),
        "family": cfg.get("family", ""),
        "role": _ROLE.get(name, cfg.get("role", "")),
        "n_params": cfg.get("n_params"),
        "size_mb": cfg.get("size_mb"),
        "sha256": cfg.get("expected_sha256"),
        "checkpoint": str(cfg.get("checkpoint", "")),
        "lazy": bool(cfg.get("lazy", False)),
        "ai_device": info.get("device"),
        "input": ("raw waveform 32 kHz, 5 s (160000 samples) → model-internal LogMel"
                  if cfg.get("family") == "mamba"
                  else "raw waveform 32 kHz, 5 s → Perch ONNX 1536-d"),
        "test_metrics": cfg.get("test_metrics") or {},
        "has_test_result": bool(cfg.get("has_test_result", False)),
        "notes": extra.get("license_note") or extra.get("device_note") or "",
    }


@router.get("/metadata", summary="五条模型路线的结构与评测元数据（只读）")
async def models_metadata() -> dict[str, Any]:
    info_by_name = {m["name"]: m for m in model_service.get_model_info()["models"]}
    models = [_model_block(name, cfg, info_by_name.get(name, {}))
              for name, cfg in _model_cfg.MODELS.items()]
    return {
        "default_model": _model_cfg.DEFAULT_MODEL,
        "models": models,
        "system_protocol": {
            "window_seconds": _model_cfg.WINDOW_SECONDS,
            "hop_seconds": _model_cfg.HOP_SECONDS,
            "aggregation": "per-window softmax averaged over sliding windows",
            "note": "该系统协议与研究报告的五等间隔窗口评估协议不同；"
                    "报告中的 Macro-F1 不是本系统实时识别准确率。",
        },
        "research_protocol": {
            "windowing": "5 equally spaced windows at 0/25/50/75/100%",
            "note": "仅用于 BirdCLEF 测试集与 WABAD 外部验证的离线评估",
        },
        "not_in_selection": {
            "fa2_randomcrop_b43": "同架构不同随机种子（仅实验记录，不进入模型下拉）",
            "fa2_randomcrop_b44": "同架构不同随机种子（仅实验记录，不进入模型下拉）",
        },
        "wabad": {
            "available": _WABAD.is_file(),
            "endpoint": "/api/wabad/summary",
            "note": "外部验证为跨域 cmAP/AUROC，不可与 BirdCLEF Macro-F1 比较",
        },
    }
