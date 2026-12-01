# -*- coding: utf-8 -*-
"""
backend/routers/model_features_api.py

【新增文件】模型中间特征接口（供音频分析页的"模型特征分析"面板使用）。

    GET /api/recognition/{record_id}/features?model=<v5_m0_specaug|v5_fa2_lnrf>&window=<int>

- 与既有识别接口**完全解耦**：不修改 `/api/recognition/predict` 的请求/响应。
- 只在用户主动打开"模型特征"面板时调用（按需触发），不会给普通识别请求增加开销。
- 使用 eval() + torch.no_grad()，SpecAugment 不生效；不改变任何模型参数。
- 中间特征由 `backend/services/model_features.py` 从真实 forward 提取，并返回
  `consistency.logits_max_abs_diff_vs_model` 以证明提取路径与模型输出一致。

窗口规则与识别服务一致：5.0 s 窗 / 2.5 s 步长（来自 model_config.WINDOW_SECONDS/HOP_SECONDS）。
"""
from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.auth import get_current_user
from backend.common import apply_scope
from backend.database import get_session
from backend.models import RecognitionRecord, User
from backend.services import model_features

router = APIRouter(prefix="/api/recognition", tags=["model-features"])


def _window_cfg() -> tuple[float, float]:
    """读取与识别服务一致的滑窗参数（model_config.WINDOW_SECONDS / HOP_SECONDS）。"""
    win, hop = 5.0, 2.5
    try:
        cfg = Path(__file__).resolve().parents[2] / "model_config.py"
        spec = importlib.util.spec_from_file_location("_mc_win", cfg)
        mod = importlib.util.module_from_spec(spec)      # type: ignore[arg-type]
        spec.loader.exec_module(mod)                      # type: ignore[union-attr]
        win = float(getattr(mod, "WINDOW_SECONDS", win))
        hop = float(getattr(mod, "HOP_SECONDS", hop))
    except Exception:  # noqa: BLE001
        pass
    return win, hop


def _windows(duration: float, win: float, hop: float) -> list[dict[str, Any]]:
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


@router.get("/{record_id}/features", summary="提取 V5 模型中间特征（Mamba / LNRF），用于可视化")
async def record_features(
    record_id: int,
    model: str = Query("v5_fa2_lnrf", description="v5_m0_specaug 或 v5_fa2_lnrf"),
    window: int = Query(0, ge=0, description="窗口序号（0 起）"),
    session: AsyncSession = Depends(get_session),
    current_user: User = Depends(get_current_user),
) -> dict[str, Any]:
    stmt = apply_scope(
        select(RecognitionRecord.stored_path, RecognitionRecord.filename).where(
            RecognitionRecord.id == record_id
        ),
        current_user,
    )
    row = (await session.execute(stmt)).first()
    if row is None:
        raise HTTPException(status_code=404, detail="记录不存在")
    stored_path, filename = row
    if not stored_path or not Path(stored_path).is_file():
        raise HTTPException(status_code=404, detail="原始音频文件已不存在，无法提取模型特征")

    available = {m["name"]: m for m in model_features.available_models()}
    if model not in available:
        raise HTTPException(status_code=400,
                            detail=f"未知模型 {model}，可用: {sorted(available)}")

    from backend.services import audio_spectra

    def _run() -> dict[str, Any]:
        from backend.services import audio_service

        y, sr = audio_service.load_audio(Path(stored_path))
        win, hop = _window_cfg()
        wins = _windows(len(y) / sr, win, hop)
        idx = min(int(window), len(wins) - 1)
        w = wins[idx]
        return model_features.run_extraction(
            y, sr, model, idx, win, hop,
            record={"id": record_id, "filename": filename,
                    "duration": round(len(y) / sr, 3), "sample_rate": sr},
        )

    try:
        return audio_spectra.to_jsonable(await asyncio.to_thread(_run))
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"特征提取失败: {exc}") from exc
