# -*- coding: utf-8 -*-
"""
临时预览服务（仅用于生成真实截图，不参与生产）。

只挂载音频分析相关路由（analyze / windows / features / formats），不连接数据库：
    python preview_server.py
监听 127.0.0.1:8011，供前端 /preview-analysis?api=http://127.0.0.1:8011 使用。
"""
import sys
from pathlib import Path

ROOT = Path(r"D:\Projects\MambaBird")
WEB = ROOT / "web_app"
for p in (str(WEB), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.routers import audio, audio_features_api, audio_windows_api
import backend.routers.audio_formats as audio_formats  # noqa: F401  启用 ogg 白名单

app = FastAPI(title="MambaBird analysis preview")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
for r in (audio.router, audio_windows_api.router, audio_features_api.router):
    app.include_router(r)
app.include_router(audio_formats.router)


@app.on_event("startup")
def _load() -> None:
    from backend.services.model_service import model_service

    model_service.load_all()


@app.get("/api/health")
def health() -> dict:
    return {"ok": True}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8011, log_level="info")
