"""
公共工具:服务对象解析 + 序列化 + 权限范围。

被 recognition / species / stats 路由共用,避免路由之间循环导入。
所有函数只读取"已加载"的关系字段(模型关系均为 lazy="raise"),
调用前必须用 joinedload / selectinload 预加载。
"""
from __future__ import annotations

import importlib
import json
from datetime import datetime
from typing import Any, Optional

from backend.models import (
    ROLE_ADMIN,
    BirdSpecies,
    Device,
    RecognitionRecord,
    Segment,
    User,
)


# ---------------------------------------------------------------------------
# 服务对象解析:兼容"模块级函数"与"模块内单例对象"两种写法
# ---------------------------------------------------------------------------
def _resolve(module_path: str, attr: str) -> Any:
    mod = importlib.import_module(module_path)
    return getattr(mod, attr, mod)


model_service = _resolve("backend.services.model_service", "model_service")
audio_service = _resolve("backend.services.audio_service", "audio_service")
class_map = _resolve("backend.services.class_service", "class_map")

AudioError = getattr(audio_service, "AudioError", None) or getattr(
    importlib.import_module("backend.services.audio_service"), "AudioError"
)


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
def _json_default(o: Any) -> Any:
    if hasattr(o, "tolist"):  # numpy 标量 / 数组
        return o.tolist()
    return str(o)


def jsonable(obj: Any) -> Any:
    """把含 numpy 类型的结构转成可写入 JSONB 的纯 Python 结构。"""
    return json.loads(json.dumps(obj, default=_json_default, ensure_ascii=False))


def iso(dt: Optional[datetime]) -> Optional[str]:
    return dt.isoformat() if dt else None


def like_pattern(q: str) -> str:
    """生成 ILIKE 模式并转义 % _ \\ ,配合 .ilike(p, escape='\\\\') 使用。"""
    esc = q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{esc}%"


def to_int(value: Any) -> Optional[int]:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def to_float(value: Any) -> Optional[float]:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def apply_scope(stmt, user: User):
    """admin 看全部;普通用户只看自己的识别记录。"""
    if user.role != ROLE_ADMIN:
        stmt = stmt.where(RecognitionRecord.user_id == user.id)
    return stmt


# ---------------------------------------------------------------------------
# 名称解析(只返回英文名/学名,中文名一律 None 占位,由前端查 birdNames.json)
# ---------------------------------------------------------------------------
def names_for(
    label: Optional[str], species: Optional[BirdSpecies] = None
) -> tuple[Optional[str], Optional[str]]:
    if not label:
        return None, None
    en: Optional[str] = None
    sci: Optional[str] = None
    try:
        if getattr(class_map, "loaded", False):
            en = class_map.label_to_common.get(label)
            sci = class_map.label_to_scientific.get(label)
    except Exception:  # noqa: BLE001
        pass
    if species is not None:
        en = species.english_name or en
        sci = species.scientific_name or sci
    return en, sci


def enrich_top5(items: Optional[list[dict]]) -> list[dict]:
    out: list[dict] = []
    for it in items or []:
        label = it.get("label")
        en, sci = names_for(label)
        out.append(
            {
                **it,
                "english_name": it.get("english_name") or en,
                "scientific_name": it.get("scientific_name") or sci,
                "name_zh": None,
            }
        )
    return out


def enrich_result(result: dict) -> dict:
    """给单个模型结果的 top5 与每个窗口的 top5 补英文名/学名/中文名占位。"""
    out = dict(result)
    if "top5" in out:
        out["top5"] = enrich_top5(out.get("top5"))
    if isinstance(out.get("windows"), list):
        out["windows"] = [
            {**w, "top5": enrich_top5(w.get("top5"))} for w in out["windows"]
        ]
    return out


# ---------------------------------------------------------------------------
# 序列化
# ---------------------------------------------------------------------------
def species_to_dict(sp: BirdSpecies, full: bool = True) -> dict:
    data = {
        "id": sp.id,
        "primary_label": sp.primary_label,
        "scientific_name": sp.scientific_name,
        "english_name": sp.english_name,
        "name_zh": None,  # 占位:前端查 birdNames.json
        "genus": sp.genus,
        "family": sp.family,
        "order_name": sp.order_name,
        "conservation_status": sp.conservation_status,
    }
    if full:
        data.update(
            {
                "morphology": sp.morphology,
                "vocalization": sp.vocalization,
                "habits": sp.habits,
                "aliases": sp.aliases,
            }
        )
    return data


def device_to_dict(d: Optional[Device]) -> Optional[dict]:
    if d is None:
        return None
    return {
        "id": d.id,
        "code": d.code,
        "name": d.name,
        "device_type": d.device_type,
        "location": d.location,
    }


def segment_to_dict(seg: Segment) -> dict:
    en, sci = names_for(seg.top1_label)
    return {
        "index": seg.window_index,
        "start": seg.start_time,
        "end": seg.end_time,
        "top1_label": seg.top1_label,
        "top1_confidence": seg.top1_confidence,
        "english_name": en,
        "scientific_name": sci,
        "name_zh": None,
        "top5": enrich_top5(seg.top5),
    }


def record_to_item(rec: RecognitionRecord) -> dict:
    """列表项。要求 species / device / user 已预加载。"""
    en, sci = names_for(rec.top1_label, rec.species)
    return {
        "id": rec.id,
        "filename": rec.filename,
        "created_at": iso(rec.created_at),
        "model_name": rec.model_name,
        "display_name": rec.display_name,
        "top1_label": rec.top1_label,
        "top1_confidence": rec.top1_confidence,
        "english_name": en,
        "scientific_name": sci,
        "name_zh": None,
        "duration": rec.duration,
        "num_windows": rec.num_windows,
        "is_long_audio": rec.is_long_audio,
        "review_status": rec.review_status,
        "reviewed_at": iso(rec.reviewed_at),
        "inference_ms": rec.inference_ms,
        "hardware_info": rec.hardware_info,
        "device": device_to_dict(rec.device),
        "username": rec.user.username if rec.user else None,
        # 列表也要带复核信息,前端才能区分“已确认可信 / 已确认不可信”
        "review": {
            "status": rec.review_status,
            "confirmed_result": rec.confirmed_result,
            "note": rec.review_note,
            "reviewed_at": iso(rec.reviewed_at),
        },
    }


def record_to_detail(rec: RecognitionRecord, audio_available: bool) -> dict:
    """
    详情。要求 species / device / user / reviewer / segments 已预加载。
    """
    data = record_to_item(rec)
    data.update(
        {
            "sample_rate": rec.sample_rate,
            "channels": rec.channels,
            "audio_format": rec.audio_format,
            "audio_info": rec.audio_info,
            "warning": rec.warning,
            "top5": enrich_top5(rec.top5),
            "results": [enrich_result(r) for r in (rec.results or [])],
            "segments": [segment_to_dict(s) for s in rec.segments],
            "species": species_to_dict(rec.species) if rec.species else None,
            "audio_available": audio_available,
            "review": {
                "status": rec.review_status,
                "confirmed_result": rec.confirmed_result,
                "note": rec.review_note,
                "reviewed_by": rec.reviewer.username if rec.reviewer else None,
                "reviewed_at": iso(rec.reviewed_at),
            },
        }
    )
    return data