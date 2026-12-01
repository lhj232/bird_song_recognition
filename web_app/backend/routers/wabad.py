# -*- coding: utf-8 -*-
"""WABAD 外部验证只读接口：返回冻结的 v2 结果（不做任何推理或重算）。"""
from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, HTTPException

router = APIRouter(prefix="/api/wabad", tags=["wabad"])

_DATA = Path(__file__).resolve().parents[1] / "data" / "wabad_v2.json"
_CACHE: dict | None = None


@router.get("/summary", summary="WABAD 三站点三站点外部验证冻结结果（只读）")
async def wabad_summary() -> dict:
    global _CACHE
    if _CACHE is None:
        if not _DATA.is_file():
            raise HTTPException(status_code=503, detail="WABAD v2 冻结数据未生成")
        _CACHE = json.loads(_DATA.read_text(encoding="utf-8"))
    return _CACHE
