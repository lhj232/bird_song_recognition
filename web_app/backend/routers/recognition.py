"""
识别路由(PostgreSQL 版):
    POST   /api/recognition/predict          上传并识别(登录用户)
    GET    /api/recognition/history          历史列表(筛选 + 分页)
    GET    /api/recognition/{id}             记录详情(含分段、鸟种科普信息)
    GET    /api/recognition/{id}/analysis    对已存音频做波形/Log-Mel/RMS 分析(详情抽屉内联)
    PUT    /api/recognition/{id}/review      复核状态流转(仅 admin)
    DELETE /api/recognition/{id}             删除(本人或 admin)

predict 返回在原结构 {"success","message","record_id","info","results"} 基础上扩展:
    inference_ms, hardware, device, review_status, segments, primary_model
错误统一用 HTTPException(detail=中文说明)。
"""
from __future__ import annotations

import asyncio
import logging
from datetime import date, datetime, timedelta, timezone
from datetime import time as dtime
from pathlib import Path
from time import perf_counter
from typing import Optional

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
    status,
)
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import delete, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import contains_eager, joinedload, selectinload

from backend.auth import get_current_user, require_admin
from backend.common import (
    AudioError,
    apply_scope,
    audio_service,
    device_to_dict,
    enrich_result,
    enrich_top5,
    jsonable,
    like_pattern,
    model_service,
    names_for,
    record_to_detail,
    record_to_item,
    to_float,
    to_int,
)
from backend.config import ALLOWED_AUDIO_EXT, MAX_UPLOAD_MB, UPLOAD_DIR
from backend.database import get_session
from backend.models import (
    CONFIRMED_RESULTS,
    DEVICE_USER_UPLOAD_CODE,
    REVIEW_CONFIRMED,
    REVIEW_PENDING,
    REVIEW_STATUSES,
    REVIEW_TRUSTED,
    ROLE_ADMIN,
    BirdAudio,
    BirdSpecies,
    Device,
    RecognitionRecord,
    Segment,
    User,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/recognition", tags=["recognition"])


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------
def _check_upload(filename: str, content: bytes) -> None:
    ext = Path(filename or "").suffix.lower().lstrip(".")
    allowed = {str(e).lower().lstrip(".") for e in ALLOWED_AUDIO_EXT}
    if ext not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的音频格式 .{ext or '?'},支持:{', '.join(sorted(allowed))}",
        )
    if not content:
        raise HTTPException(status_code=400, detail="上传的文件为空")
    if len(content) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(
            status_code=413, detail=f"文件超过 {MAX_UPLOAD_MB} MB 上限"
        )


def _safe_unlink(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except Exception as exc:  # noqa: BLE001
        logger.warning("删除文件失败 %s: %s", path, exc)


def _inside_upload_dir(path: Path) -> bool:
    try:
        path.resolve().relative_to(Path(UPLOAD_DIR).resolve())
        return True
    except Exception:  # noqa: BLE001
        return False


def _trim_result_for_db(result: dict, top_k: int = 20) -> dict:
    """入库裁剪：只保留 Top-20 概率，Top-5 由 Top-20 派生（避免 182 维全量入库）。"""
    out = dict(result)
    probs = out.pop("probs", None)
    if probs:
        idx_to_label: dict[int, str] = {}
        m = model_service.models.get(out.get("model"))
        if m is not None:
            idx_to_label = getattr(m, "idx_to_label", {}) or {}
        order = sorted(range(len(probs)), key=lambda i: -float(probs[i]))[:top_k]
        out["probs_top20"] = [
            {"label": idx_to_label.get(int(i), f"class_{int(i)}"),
             "index": int(i), "score": round(float(probs[i]), 5)} for i in order
        ]
        # Top-5 从 Top-20 派生（旧页面仍读 results[].top5）
        out["top5"] = [{"label": d["label"], "confidence": d["score"]}
                       for d in out["probs_top20"][:5]]
    return out


def _hardware_string(device_str: Optional[str]) -> str:
    dev = (device_str or "cpu").lower()
    if dev.startswith("cuda"):
        try:
            import torch

            if torch.cuda.is_available():
                idx = torch.device(dev).index or 0
                return f"GPU: {torch.cuda.get_device_name(idx)}"
        except Exception:  # noqa: BLE001
            pass
        return f"GPU ({dev})"
    import platform

    return f"CPU: {platform.processor() or platform.machine() or dev}"


def _day_start(d: date) -> datetime:
    """本地时区当天 00:00(带时区),用于与 timestamptz 比较。"""
    return datetime.combine(d, dtime.min).astimezone()


async def _species_map(session: AsyncSession, labels: set[str]) -> dict[str, BirdSpecies]:
    labels = {l for l in labels if l}
    if not labels:
        return {}
    rows = await session.execute(
        select(BirdSpecies).where(BirdSpecies.primary_label.in_(labels))
    )
    return {s.primary_label: s for s in rows.scalars().all()}


async def _load_record(
    session: AsyncSession,
    record_id: int,
    user: User,
    detail: bool,
) -> Optional[RecognitionRecord]:
    stmt = (
        select(RecognitionRecord)
        .where(RecognitionRecord.id == record_id)
        .options(
            joinedload(RecognitionRecord.species),
            joinedload(RecognitionRecord.device),
            joinedload(RecognitionRecord.user),
        )
    )
    if detail:
        stmt = stmt.options(
            joinedload(RecognitionRecord.reviewer),
            selectinload(RecognitionRecord.segments),
        )
    stmt = apply_scope(stmt, user)
    return (await session.execute(stmt)).scalar_one_or_none()


def _audio_available(rec: RecognitionRecord) -> bool:
    return bool(rec.stored_path) and Path(rec.stored_path).is_file()


# ---------------------------------------------------------------------------
# POST /predict
# ---------------------------------------------------------------------------
@router.post("/predict", summary="上传音频并识别")
async def predict(
    file: UploadFile = File(...),
    model_name: str = Form(""),
    compare_all: bool = Form(False),
    models: str = Form(""),
    device_code: str = Form(""),
    save_result: bool = Form(True),
    session: AsyncSession = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    filename = file.filename or "unnamed"
    content = await file.read()
    _check_upload(filename, content)

    # ---- 模型选择 ----
    model_info = model_service.get_model_info()
    known = {m["name"]: m for m in model_info.get("models", [])}
    chosen = (model_name or "").strip() or model_info.get("default_model") or ""
    if chosen not in known:
        raise HTTPException(status_code=400, detail=f"未知模型:{chosen or '(空)'}")

    if compare_all:
        names = [n for n, m in known.items() if m.get("loaded")]
        if not names:
            raise HTTPException(status_code=503, detail="没有已加载的模型")
    elif (models or "").strip():
        # ---- 阶段3：指定子集比较（逗号分隔）----
        want = [x.strip() for x in models.split(",") if x.strip()]
        unknown = [x for x in want if x not in known]
        if unknown:
            raise HTTPException(status_code=400, detail=f"未知模型:{','.join(unknown)}")
        not_loaded = [x for x in want if not known[x].get("loaded")]
        if not_loaded:
            raise HTTPException(status_code=503, detail=f"模型未加载:{','.join(not_loaded)}")
        names = want
        compare_all = len(names) > 1
    else:
        if not known[chosen].get("loaded"):
            err = known[chosen].get("load_error") or "未知原因"
            raise HTTPException(
                status_code=503, detail=f"模型 {chosen} 未加载:{err}"
            )
        names = [chosen]

    # ---- 设备:普通用户固定 USER-UPLOAD,admin 可指定 ----
    code = DEVICE_USER_UPLOAD_CODE
    if current_user.role == ROLE_ADMIN and device_code.strip():
        code = device_code.strip()
    device = (
        await session.execute(select(Device).where(Device.code == code))
    ).scalar_one_or_none()
    if device is None:
        if code != DEVICE_USER_UPLOAD_CODE:
            raise HTTPException(status_code=400, detail=f"设备不存在:{code}")
        logger.warning("预置设备 USER-UPLOAD 不存在,请先运行 init_data.py")
    elif not device.is_active:
        raise HTTPException(status_code=400, detail=f"设备 {code} 已停用")

    # ---- 保存 + 读取音频 ----
    path: Optional[Path] = None
    try:
        path = audio_service.save_upload(filename, content)
        y, sr = await asyncio.to_thread(audio_service.load_audio, path)
        info = audio_service.basic_info(filename, path, y, sr)
    except AudioError as exc:
        if path is not None:
            _safe_unlink(path)
        raise HTTPException(status_code=400, detail=str(exc))

    # ---- 推理(阻塞调用放线程池)----
    t0 = perf_counter()
    try:
        if compare_all:
            results = await asyncio.to_thread(
                model_service.predict_compare, path, names
            )
        else:
            single = await asyncio.to_thread(model_service.predict, path, names[0])
            results = [single]
    except Exception as exc:  # noqa: BLE001
        logger.exception("推理失败")
        raise HTTPException(status_code=500, detail=f"推理失败:{exc}")
    inference_ms = round((perf_counter() - t0) * 1000, 1)

    ok_results = [r for r in results if not r.get("error")]
    if not ok_results:
        msgs = "; ".join(
            f"{r.get('model', '?')}: {r.get('error')}" for r in results
        )
        raise HTTPException(status_code=500, detail=f"所有模型推理失败:{msgs}")

    # 主结果:优先用户选定的模型,否则第一个成功的
    primary = next((r for r in ok_results if r.get("model") == chosen), ok_results[0])
    if not compare_all:
        primary["inference_ms"] = inference_ms

    # ---- 硬件信息 ----
    primary_device = (known.get(primary.get("model")) or {}).get("device")
    hardware = _hardware_string(primary_device)

    # ---- 入库 ----
    top5 = primary.get("top5") or []
    top1 = top5[0] if top5 else {}
    windows = primary.get("windows") or []

    labels: set[str] = {top1.get("label")} if top1 else set()
    for w in windows:
        w_top = (w.get("top5") or [{}])[0]
        if w_top.get("label"):
            labels.add(w_top["label"])
    smap = await _species_map(session, labels)

    segments = []
    for w in windows:
        w_top = (w.get("top5") or [{}])[0]
        w_label = w_top.get("label")
        segments.append(
            Segment(
                window_index=to_int(w.get("index")) or 0,
                start_time=to_float(w.get("start")) or 0.0,
                end_time=to_float(w.get("end")) or 0.0,
                top1_label=w_label,
                top1_confidence=to_float(w_top.get("confidence")),
                top5=jsonable(w.get("top5")),
                species_id=smap[w_label].id if w_label in smap else None,
            )
        )

    top1_label = top1.get("label")
    # ---- 保存策略：单模型始终保存；多模型比较仅管理员（且 save_result=True） ----
    is_admin = current_user.role == ROLE_ADMIN
    should_save = (not compare_all) or (is_admin and bool(save_result))
    record = None
    if should_save:
        results_db = [_trim_result_for_db(r) for r in results]
        record = RecognitionRecord(
            filename=filename,
            stored_path=str(path),
            duration=to_float(info.get("duration")),
            sample_rate=to_int(info.get("sample_rate")),
            channels=to_int(info.get("channels")),
            audio_format=info.get("audio_format"),
            model_name=primary.get("model"),
            display_name=primary.get("display_name"),
            top1_label=top1_label,
            top1_confidence=to_float(top1.get("confidence")),
            top5=jsonable(top5),
            results=jsonable(results_db),
            audio_info=jsonable(info),
            is_long_audio=bool(primary.get("is_long_audio")),
            num_windows=to_int(primary.get("num_windows")) or 1,
            warning=primary.get("warning"),
            inference_ms=inference_ms,
            hardware_info=hardware,
            species_id=smap[top1_label].id if top1_label in smap else None,
            device_id=device.id if device else None,
            user_id=current_user.id,
            review_status=REVIEW_PENDING,
            segments=segments,
        )
        session.add(record)
        try:
            await session.commit()
            await session.refresh(record)
        except Exception as exc:  # noqa: BLE001
            await session.rollback()
            _safe_unlink(path)
            logger.exception("识别记录入库失败")
            raise HTTPException(status_code=500, detail=f"保存识别记录失败:{exc}")
    else:
        logger.info("多模型比较结果未入库（非管理员或无保存权限）：user=%s", current_user.username)

    # ---- 响应(基于内存数据构造,不触发关系懒加载)----
    seg_out = []
    for w in windows:
        w_top = (w.get("top5") or [{}])[0]
        en, sci = names_for(w_top.get("label"))
        seg_out.append(
            {
                "index": w.get("index"),
                "start": w.get("start"),
                "end": w.get("end"),
                "top1_label": w_top.get("label"),
                "top1_confidence": w_top.get("confidence"),
                "english_name": en,
                "scientific_name": sci,
                "name_zh": None,
                "top5": enrich_top5(w.get("top5")),
            }
        )

    n_ok = len(ok_results)
    message = (
        f"识别完成(对比 {n_ok}/{len(results)} 个模型成功)"
        if compare_all
        else "识别完成"
    )
    if compare_all and not should_save:
        message += "；比较结果未保存（仅管理员可保存）"
    return {
        "success": True,
        "message": message,
        "record_id": record.id if record is not None else None,
        "saved": bool(record is not None),
        "info": info,
        "results": [enrich_result(r) for r in results],
        "primary_model": primary.get("model"),
        "inference_ms": inference_ms,
        "hardware": hardware,
        "device": device_to_dict(device),
        "review_status": REVIEW_PENDING,
        "segments": seg_out,
    }


# ---------------------------------------------------------------------------
# GET /history
# ---------------------------------------------------------------------------
@router.get("/history", summary="历史记录(筛选 + 分页)")
async def history(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=200),
    keyword: Optional[str] = Query(None, description="匹配文件名/label/英文名/学名"),
    labels: Optional[str] = Query(
        None, description="逗号分隔的 top1 label 列表(前端把中文名查表后传入)"
    ),
    model_name: Optional[str] = None,
    device_code: Optional[str] = None,
    review_status: Optional[str] = Query(None, alias="status"),
    start_date: Optional[date] = None,
    end_date: Optional[date] = Query(None, description="含当天"),
    session: AsyncSession = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    R = RecognitionRecord
    conds = []

    if keyword and keyword.strip():
        pat = like_pattern(keyword.strip())
        conds.append(
            or_(
                R.filename.ilike(pat, escape="\\"),
                R.top1_label.ilike(pat, escape="\\"),
                BirdSpecies.english_name.ilike(pat, escape="\\"),
                BirdSpecies.scientific_name.ilike(pat, escape="\\"),
            )
        )
    if labels:
        label_list = [x.strip() for x in labels.split(",") if x.strip()]
        if label_list:
            conds.append(R.top1_label.in_(label_list))
    if model_name:
        conds.append(R.model_name == model_name)
    if device_code:
        conds.append(Device.code == device_code)
    if review_status:
        if review_status not in REVIEW_STATUSES:
            raise HTTPException(
                status_code=400,
                detail=f"status 只能是 {', '.join(REVIEW_STATUSES)}",
            )
        conds.append(R.review_status == review_status)
    if start_date:
        conds.append(R.created_at >= _day_start(start_date))
    if end_date:
        conds.append(R.created_at < _day_start(end_date + timedelta(days=1)))
    if current_user.role != ROLE_ADMIN:
        conds.append(R.user_id == current_user.id)

    base_join = (
        R.__table__.outerjoin(BirdSpecies.__table__, R.species_id == BirdSpecies.id)
        .outerjoin(Device.__table__, R.device_id == Device.id)
    )

    total = (
        await session.execute(
            select(func.count(R.id)).select_from(base_join).where(*conds)
        )
    ).scalar_one()

    stmt = (
        select(R)
        .outerjoin(BirdSpecies, R.species_id == BirdSpecies.id)
        .outerjoin(Device, R.device_id == Device.id)
        .options(
            contains_eager(R.species),
            contains_eager(R.device),
            joinedload(R.user),
        )
        .where(*conds)
        .order_by(R.created_at.desc(), R.id.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
    )
    rows = (await session.execute(stmt)).scalars().all()

    return {
        "total": total,
        "page": page,
        "page_size": page_size,
        "items": [record_to_item(r) for r in rows],
    }


# ---------------------------------------------------------------------------
# GET /{id}
# ---------------------------------------------------------------------------
@router.get("/{record_id}", summary="记录详情")
async def record_detail(
    record_id: int,
    session: AsyncSession = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    rec = await _load_record(session, record_id, current_user, detail=True)
    if rec is None:
        raise HTTPException(status_code=404, detail="记录不存在")
    return record_to_detail(rec, _audio_available(rec))


# ---------------------------------------------------------------------------
# GET /{id}/analysis
# ---------------------------------------------------------------------------
@router.get("/{record_id}/analysis", summary="对已存音频做波形/Log-Mel/RMS 分析")
async def record_analysis(
    record_id: int,
    session: AsyncSession = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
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
        raise HTTPException(status_code=404, detail="原始音频文件已不存在,无法分析")
    try:
        return await asyncio.to_thread(
            audio_service.analyze, Path(stored_path), filename
        )
    except AudioError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# ---------------------------------------------------------------------------
# 已确认可信 -> 同步进鸟类音频库
# ---------------------------------------------------------------------------
async def _add_confirmed_audio(session: AsyncSession, rec: RecognitionRecord) -> None:
    """把“已确认可信”记录的音频写入 bird_audio(幂等,不改表结构)。"""
    # 音频没有落盘或已被清理时跳过,避免音频库里出现无法播放的条目
    if not rec.stored_path or not Path(rec.stored_path).is_file():
        return

    species_id = rec.species_id
    if species_id is None and rec.top1_label:
        # 兜底:识别时鸟种还没入库,按 label 再查一次
        species_id = (
            await session.execute(
                select(BirdSpecies.id).where(
                    BirdSpecies.primary_label == rec.top1_label
                )
            )
        ).scalar_one_or_none()
    if species_id is None:
        return

    exists = (
        await session.execute(
            select(BirdAudio.id).where(
                BirdAudio.species_id == species_id,
                BirdAudio.file_path == rec.stored_path,
            )
        )
    ).scalar_one_or_none()
    if exists is not None:  # 重复确认不产生重复行
        return

    session.add(
        BirdAudio(
            species_id=species_id,
            source_type="upload",
            file_path=rec.stored_path,
            original_filename=rec.filename,
            duration=rec.duration,
            remark=f"识别记录 #{rec.id}（已确认可信）",
        )
    )


# ---------------------------------------------------------------------------
# PUT /{id}/review(仅 admin)
# ---------------------------------------------------------------------------
class ReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # 目标状态:pending(待复核)/ trusted(可信)/ untrusted(不可信)/ confirmed(已确认)
    status: str = Field(..., description="目标状态: pending / trusted / untrusted / confirmed")
    # status=confirmed 时必填:确认结论 trusted(已确认可信)/ untrusted(已确认不可信)
    confirmed_result: Optional[str] = Field(
        None, description="status=confirmed 时必填: trusted 或 untrusted"
    )
    note: Optional[str] = Field(None, max_length=1000)


@router.put("/{record_id}/review", summary="复核状态调整(仅管理员)")
async def review_record(
    record_id: int,
    body: ReviewRequest,
    session: AsyncSession = Depends(get_session),
    admin: User = Depends(require_admin),
):
    target = body.status.strip()
    if target not in REVIEW_STATUSES:
        raise HTTPException(
            status_code=400, detail=f"状态只能是 {', '.join(REVIEW_STATUSES)}"
        )

    confirmed_result = (body.confirmed_result or "").strip() or None
    if target == REVIEW_CONFIRMED:
        if confirmed_result not in CONFIRMED_RESULTS:
            raise HTTPException(
                status_code=400,
                detail="已确认状态必须指定 confirmed_result: trusted 或 untrusted",
            )
    else:
        # 非 confirmed 状态不再保留“确认结论”
        confirmed_result = None

    rec = (await session.execute(
        select(RecognitionRecord).where(RecognitionRecord.id == record_id).with_for_update()
    )).scalar_one_or_none()
    if not rec:
        raise HTTPException(status_code=404, detail="记录不存在")

    # 状态不设固定顺序:管理员可在 4 种状态之间自由调整
    rec.review_status = target
    rec.confirmed_result = confirmed_result
    if target == REVIEW_PENDING:
        # 重置为待复核时清空复核人/时间
        rec.reviewed_by = None
        rec.reviewed_at = None
    else:
        rec.reviewed_by = admin.id
        rec.reviewed_at = datetime.now(timezone.utc)
    if body.note is not None:
        rec.review_note = body.note.strip() or None

    # 已确认可信 -> 该音频进入对应鸟种音频库
    if target == REVIEW_CONFIRMED and confirmed_result == REVIEW_TRUSTED:
        await _add_confirmed_audio(session, rec)

    await session.commit()

    # 返回最新数据
    fresh = await _load_record(session, record_id, admin, detail=True)
    return {"success": True, "message": f"状态已更新为 {target}", "record": record_to_detail(fresh, _audio_available(fresh))}

# ---------------------------------------------------------------------------
# DELETE /{id}
# ---------------------------------------------------------------------------
@router.delete("/{record_id}", summary="删除记录(本人或管理员)")
async def delete_record(
    record_id: int,
    session: AsyncSession = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    stmt = apply_scope(
        select(RecognitionRecord.id, RecognitionRecord.stored_path).where(
            RecognitionRecord.id == record_id
        ),
        current_user,
    )
    row = (await session.execute(stmt)).first()
    if row is None:
        raise HTTPException(status_code=404, detail="记录不存在")
    stored_path = row[1]

    # 用 Core delete:分段由数据库外键 ON DELETE CASCADE 级联删除
    # (模型关系是 lazy="raise",走 ORM session.delete 会触发隐式加载报错)
    await session.execute(
        delete(RecognitionRecord).where(RecognitionRecord.id == record_id)
    )
    await session.commit()

    # 尽力删除原始音频:仅限上传目录内,且没有其他记录引用同一文件
    if stored_path:
        p = Path(stored_path)
        if _inside_upload_dir(p):
            still_used = (
                await session.execute(
                    select(func.count(RecognitionRecord.id)).where(
                        RecognitionRecord.stored_path == stored_path
                    )
                )
            ).scalar_one()
            if still_used == 0:
                # 音频库仍引用该文件时不能删,否则音频库条目会变成 404
                in_library = (
                    await session.execute(
                        select(func.count(BirdAudio.id)).where(
                            BirdAudio.file_path == stored_path
                        )
                    )
                ).scalar_one()
                if in_library == 0:
                    _safe_unlink(p)

    return {"success": True, "message": "已删除", "record_id": record_id}