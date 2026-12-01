"""
鸟类音频库路由(bird_audio 表 N:1 关联 bird_species)。

    GET    /api/bird-audio/list?species_id=   某个鸟种的音频列表(需登录)
    POST   /api/bird-audio/add                新增音频(仅管理员)
    DELETE /api/bird-audio/{audio_id}         删除音频(仅管理员)
    GET    /api/bird-audio/{audio_id}/stream  播放音频(返回音频流)

播放接口不校验登录:浏览器 <audio> 无法携带 Authorization 头,只能按音频 id
提供二进制流(不接受任意路径,避免任意文件读取)。
"""
from __future__ import annotations

import mimetypes
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.auth import get_current_user, require_admin
from backend.database import get_session
from backend.models import BirdAudio, BirdSpecies, User

router = APIRouter(prefix="/api/bird-audio", tags=["bird_audio"])

ALLOWED_AUDIO_SUFFIX = {
    ".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus",
}
AUDIO_MIME_FALLBACK = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".flac": "audio/flac",
    ".ogg": "audio/ogg",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
    ".opus": "audio/ogg",
}
SOURCE_TYPES = ("dataset", "upload")


def _audio_to_dict(audio: BirdAudio) -> dict:
    return {
        "id": audio.id,
        "species_id": audio.species_id,
        "source_type": audio.source_type,
        "file_path": audio.file_path,
        "original_filename": audio.original_filename,
        "duration": audio.duration,
        "remark": audio.remark,
        "created_at": (
            audio.created_at.isoformat(timespec="seconds") if audio.created_at else None
        ),
    }


def _suffix_of(path: str) -> str:
    if path.startswith(("http://", "https://")):
        return Path(urlparse(path).path).suffix.lower()
    return Path(path).suffix.lower()


def _validate_file_path(raw: str) -> str:
    path = (raw or "").strip()
    if not path:
        raise HTTPException(status_code=400, detail="音频路径不能为空")
    if not path.startswith(("http://", "https://")) and not Path(path).is_file():
        raise HTTPException(status_code=400, detail="音频文件在本地不存在")
    if _suffix_of(path) not in ALLOWED_AUDIO_SUFFIX:
        raise HTTPException(
            status_code=400,
            detail="音频格式不支持,仅支持 wav / mp3 / flac / ogg / m4a / aac / opus",
        )
    return path


@router.get("/list", summary="某个鸟种的音频库列表")
async def list_audios(
    species_id: int = Query(..., ge=1),
    session: AsyncSession = Depends(get_session),
    _user: User = Depends(get_current_user),
):
    exists = (
        await session.execute(
            select(BirdSpecies.id).where(BirdSpecies.id == species_id)
        )
    ).scalar_one_or_none()
    if exists is None:
        raise HTTPException(status_code=404, detail="鸟类不存在")

    rows = (
        await session.execute(
            select(BirdAudio)
            .where(BirdAudio.species_id == species_id)
            .order_by(BirdAudio.id.desc())
        )
    ).scalars().all()
    return {"items": [_audio_to_dict(a) for a in rows]}


class AudioCreateRequest(BaseModel):
    species_id: int = Field(..., ge=1)
    file_path: str
    original_filename: str
    source_type: str = "upload"
    duration: Optional[float] = Field(None, ge=0)
    remark: Optional[str] = None


@router.post("/add", summary="新增鸟类音频(仅管理员)")
async def create_audio(
    body: AudioCreateRequest,
    session: AsyncSession = Depends(get_session),
    admin: User = Depends(require_admin),
):
    species = (
        await session.execute(
            select(BirdSpecies).where(BirdSpecies.id == body.species_id)
        )
    ).scalar_one_or_none()
    if species is None:
        raise HTTPException(status_code=404, detail="鸟类不存在")

    path = _validate_file_path(body.file_path)
    source_type = body.source_type if body.source_type in SOURCE_TYPES else "upload"
    filename = (body.original_filename or "").strip() or Path(path).name
    if len(filename) > 255:
        filename = filename[:255]

    audio = BirdAudio(
        species_id=species.id,
        source_type=source_type,
        file_path=path,
        original_filename=filename,
        duration=body.duration,
        remark=(body.remark or "").strip() or None,
    )
    session.add(audio)
    await session.commit()
    await session.refresh(audio)
    return {"success": True, "id": audio.id}


@router.delete("/{audio_id}", summary="删除鸟类音频(仅管理员)")
async def delete_audio(
    audio_id: int,
    session: AsyncSession = Depends(get_session),
    admin: User = Depends(require_admin),
):
    audio = (
        await session.execute(select(BirdAudio).where(BirdAudio.id == audio_id))
    ).scalar_one_or_none()
    if audio is None:
        raise HTTPException(status_code=404, detail="音频不存在")

    await session.delete(audio)
    await session.commit()
    return {"success": True, "message": "已删除", "id": audio_id}


@router.get("/{audio_id}/stream", summary="播放音频(返回音频流)")
async def stream_audio(
    audio_id: int,
    session: AsyncSession = Depends(get_session),
):
    audio = (
        await session.execute(select(BirdAudio).where(BirdAudio.id == audio_id))
    ).scalar_one_or_none()
    if audio is None:
        raise HTTPException(status_code=404, detail="音频不存在")

    path = Path(audio.file_path)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="音频文件不存在或已被移动")

    media_type = mimetypes.guess_type(str(path))[0] or AUDIO_MIME_FALLBACK.get(
        path.suffix.lower(), "application/octet-stream"
    )
    return FileResponse(str(path), media_type=media_type)
