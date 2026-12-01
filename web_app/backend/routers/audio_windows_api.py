# -*- coding: utf-8 -*-
"""
backend/routers/audio_windows_api.py

【新增】逐窗口识别结果接口（免登录，与 /api/audio/analyze 同级）。

    POST /api/audio/windows   (multipart: file, models)

返回与识别接口一致的窗口结构 + 每个模型各自的真实推理耗时：
    {"config": {"window_seconds":5.0,"hop_seconds":2.5},
     "primary": "v5_fa2_lnrf",
     "results": [{"model","display_name","inference_ms","top5":[...],"windows":[{"index","start","end","top5"}],"num_windows"}]}

不写数据库、不改动任何模型参数；两个模型各做一次前向（与识别服务同一入口）。
"""
from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from backend.services import audio_service
from backend.services.audio_spectra import to_jsonable

router = APIRouter(prefix="/api/audio", tags=["audio-windows"])


def _window_cfg() -> tuple[float, float]:
    win, hop = 5.0, 2.5
    try:
        cfg = Path(__file__).resolve().parents[2] / "model_config.py"
        spec = importlib.util.spec_from_file_location("_mc_win_rd", cfg)
        mod = importlib.util.module_from_spec(spec)      # type: ignore[arg-type]
        spec.loader.exec_module(mod)                      # type: ignore[union-attr]
        win = float(getattr(mod, "WINDOW_SECONDS", win))
        hop = float(getattr(mod, "HOP_SECONDS", hop))
    except Exception:  # noqa: BLE001
        pass
    return win, hop


@router.post("/windows", summary="对上传音频逐窗口识别（两个模型，返回各自耗时）")
async def audio_windows(
    file: UploadFile = File(...),
    models: str = Form("v5_fa2_lnrf,v5_m0_specaug"),
) -> dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="缺少文件名")
    content = await file.read()
    try:
        path = audio_service.save_upload(file.filename, content)
    except audio_service.AudioError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    names = [m.strip() for m in models.split(",") if m.strip()]

    def _run() -> dict[str, Any]:
        from backend.services.model_service import model_service

        win, hop = _window_cfg()
        # 首次调用时确保模型已加载（lifespan 已加载时这里是空操作）
        for name in names:
            sm = model_service.models.get(name)
            if sm is not None and not sm.loaded:
                sm.load()
        results = model_service.predict_compare(path, names)
        return to_jsonable({
            "config": {"window_seconds": win, "hop_seconds": hop},
            "primary": names[0] if names else None,
            "results": results,
        })

    try:
        return await asyncio.to_thread(_run)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"推理失败: {exc}") from exc
