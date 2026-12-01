# -*- coding: utf-8 -*-
"""
backend/routers/audio_features_api.py

【新增文件】"上传文件即取特征"的接口（识别页没有数据库记录 ID，无法用 /api/recognition/{id}/features）。

    POST /api/audio/features   (multipart: file, model, window)

- 与 `/api/audio/analyze` 同级、同样免登录；只做推理侧的前向特征提取，不写数据库。
- eval 模式 + torch.no_grad；SpecAugment 不生效；不改变任何模型参数与识别结果。
- 返回体与 `/api/recognition/{id}/features` 完全一致（同一 `model_features.run_extraction`）。
"""
from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from backend.services import audio_service, model_features
from backend.services.audio_spectra import to_jsonable

router = APIRouter(prefix="/api/audio", tags=["audio-features"])


def _window_cfg() -> tuple[float, float]:
    win, hop = 5.0, 2.5
    try:
        cfg = Path(__file__).resolve().parents[2] / "model_config.py"
        spec = importlib.util.spec_from_file_location("_mc_win_audio", cfg)
        mod = importlib.util.module_from_spec(spec)      # type: ignore[arg-type]
        spec.loader.exec_module(mod)                      # type: ignore[union-attr]
        win = float(getattr(mod, "WINDOW_SECONDS", win))
        hop = float(getattr(mod, "HOP_SECONDS", hop))
    except Exception:  # noqa: BLE001
        pass
    return win, hop


@router.post("/features", summary="对上传音频提取 V5 模型中间特征（M0 Mamba / FA2 LNRF）")
async def audio_features(
    file: UploadFile = File(...),
    model: str = Form("v5_fa2_lnrf"),
    window: int = Form(0),
) -> dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="缺少文件名")
    content = await file.read()
    try:
        path = audio_service.save_upload(file.filename, content)
    except audio_service.AudioError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    def _run() -> dict[str, Any]:
        y, sr = audio_service.load_audio(path)
        win, hop = _window_cfg()
        return model_features.run_extraction(
            y, sr, model, window, win, hop,
            record={"id": None, "filename": file.filename,
                    "duration": round(len(y) / sr, 3), "sample_rate": sr},
        )

    try:
        return await asyncio.to_thread(_run)
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"特征提取失败: {exc}") from exc
