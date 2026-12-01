"""音频基础分析接口。"""
from fastapi import APIRouter, File, HTTPException, UploadFile

from backend.services import audio_service

router = APIRouter(prefix="/api/audio", tags=["audio"])


@router.post("/analyze")
async def analyze_audio(file: UploadFile = File(...)) -> dict:
    if not file.filename:
        raise HTTPException(status_code=400, detail="缺少文件名")
    content = await file.read()
    try:
        path = audio_service.save_upload(file.filename, content)
        result = audio_service.analyze(path, file.filename)
    except audio_service.AudioError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return result