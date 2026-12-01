"""系统状态与信息接口（PostgreSQL async 版）。"""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.config import KNOWN_PROJECT_INFO, SUPPORTED_FORMATS
from backend.database import get_session
from backend.models import RecognitionRecord
from backend.services.class_service import class_map
from backend.services.model_service import _model_cfg, model_service

router = APIRouter(prefix="/api/system", tags=["system"])


def _torch_version() -> str | None:
    try:
        import torch
        return torch.__version__
    except Exception:
        return None


def _reported_accuracy() -> dict:
    try:
        from pathlib import Path
        import importlib.util
        cfg = Path(__file__).resolve().parent.parent.parent / "model_config.py"
        spec = importlib.util.spec_from_file_location("model_config_sys", cfg)
        if spec and spec.loader:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return dict(getattr(mod, "REPORTED_VAL_ACCURACY", {}))
    except Exception:
        pass
    return {}


@router.get("/status")
async def get_status(session: AsyncSession = Depends(get_session)) -> dict[str, Any]:
    info = model_service.get_model_info()
    loaded_any = any(m["loaded"] for m in info["models"])
    total = (
        await session.execute(select(func.count()).select_from(RecognitionRecord))
    ).scalar_one()
    return {
        "model_loaded": loaded_any,
        "model_name": info["default_model"],
        "device": next((m["device"] for m in info["models"] if m["loaded"]), "cpu"),
        "message": "至少一个模型已加载" if loaded_any else "所有模型均未加载",
        "supported_classes": KNOWN_PROJECT_INFO["num_classes"],
        "total_recognitions": int(total),
    }


@router.get("/models")
async def get_models() -> dict[str, Any]:
    info = model_service.get_model_info()
    acc = _reported_accuracy()
    for m in info["models"]:
        m["reported_metrics"] = acc.get(
            m["name"], {"accuracy": None, "f1_macro": None}
        )
    # ---- 阶段3：补充默认模型、协议与计数（向后兼容新增字段）----
    info["default_model"] = model_service.get_model_info().get("default_model")
    info["n_models"] = len(info["models"])
    info["n_loaded"] = sum(1 for m in info["models"] if m["loaded"])
    info["system_protocol"] = {
        "window_seconds": float(__import__("backend.services.model_service", fromlist=["_model_cfg"])._model_cfg.WINDOW_SECONDS),
        "hop_seconds": float(__import__("backend.services.model_service", fromlist=["_model_cfg"])._model_cfg.HOP_SECONDS),
        "note": "系统滑窗协议与研究报告的五等间隔窗口协议不同；"
                "报告的 Macro-F1 不是系统实时准确率",
    }
    return info


@router.get("/info")
async def get_info() -> dict[str, Any]:
    info = model_service.get_model_info()
    return {
        "project_name": KNOWN_PROJECT_INFO["project_name"],
        "dataset": KNOWN_PROJECT_INFO["dataset"],
        "num_classes": KNOWN_PROJECT_INFO["num_classes"],
        "models": info["models"],
        "torch_version": _torch_version(),
        "supported_formats": SUPPORTED_FORMATS,
        "metadata_loaded": class_map.loaded,
        "metadata_source": class_map.source,
    }


@router.get("/debug/metadata")
async def debug_metadata() -> dict[str, Any]:
    return {
        "loaded": class_map.loaded,
        "source": class_map.source,
        "columns": getattr(class_map, "columns", []),
        "num_common_names": len(getattr(class_map, "label_to_common", {})),
        "num_scientific_names": len(getattr(class_map, "label_to_scientific", {})),
        "sample_labels": list(getattr(class_map, "label_to_common", {}).keys())[:5],
    }