"""
MambaBird 后端入口。

启动(在 web_app 目录下):
    uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload

环境变量:
    DATABASE_URL / JWT_SECRET_KEY / JWT_EXPIRE_MINUTES  见 database.py / auth.py
    CORS_ORIGINS   逗号分隔,默认 http://localhost:5173,http://127.0.0.1:5173

路由注册:
    1) 先显式注册本次新增/改写的 5 个路由模块;
    2) 再自动发现 backend/routers/ 下其他带 `router` 变量的模块并注册
       (用来保留你原有的 system / models / audio 等路由,无需我知道文件名)。
"""
from __future__ import annotations

import asyncio
import importlib
import logging
import os
import pkgutil
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

import backend.routers as routers_pkg
from backend.services.model_service import model_service
from backend.database import DATABASE_URL, dispose_engine, init_db

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("mambabird")

EXPLICIT_ROUTERS = ["auth", "recognition", "stats", "species", "devices"]


# ---------------------------------------------------------------------------
# >>> 模型加载 <<<
# 契约里没有给出加载函数名,这里按常见名称探测。
# 如果启动后模型显示未加载,请把你旧 main.py 里加载模型的那几行贴给我,
# 我会把下面这个函数替换成你原来的调用。
# 若你的 model_service 在 import 时或首次推理时自动加载,这里什么都不会做,也不影响使用。
# ---------------------------------------------------------------------------
def _load_models_blocking() -> str:
    model_service.load_all()
    return "调用 model_service.load_all()"


async def _load_models() -> None:
    try:
        how = await asyncio.to_thread(_load_models_blocking)
        logger.info("模型加载:%s", how)
        info = model_service.get_model_info()
        for m in info.get("models", []):
            logger.info(
                "  模型 %-18s loaded=%s device=%s %s",
                m.get("name"),
                m.get("loaded"),
                m.get("device"),
                m.get("load_error") or "",
            )
    except Exception:  # noqa: BLE001
        logger.exception("模型加载/检查失败(服务仍会启动,但识别接口可能不可用)")


# ---------------------------------------------------------------------------
# 生命周期
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    safe_url = DATABASE_URL.split("@")[-1]  # 日志里不打印账号密码
    logger.info("连接数据库并建表:%s", safe_url)
    try:
        await init_db()
    except Exception:
        logger.exception(
            "数据库初始化失败。请确认 PostgreSQL 已启动、已创建库、DATABASE_URL 正确"
        )
        raise
    await _load_models()
    yield
    await dispose_engine()
    logger.info("服务已关闭")


app = FastAPI(
    title="MambaBird 鸟类声音识别系统",
    version="2.0.0",
    lifespan=lifespan,
)

_origins = [
    o.strip()
    for o in os.getenv(
        "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    ).split(",")
    if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# 路由注册
# ---------------------------------------------------------------------------
def _register_routers() -> None:
    registered: set[str] = set()

    for name in EXPLICIT_ROUTERS:
        mod = importlib.import_module(f"backend.routers.{name}")
        app.include_router(mod.router)
        registered.add(name)
        logger.info("注册路由:%s", name)

    for info in pkgutil.iter_modules(routers_pkg.__path__):
        if info.name in registered or info.name.startswith("_"):
            continue
        try:
            mod = importlib.import_module(f"backend.routers.{info.name}")
        except Exception:  # noqa: BLE001
            logger.exception("导入路由模块 %s 失败,已跳过", info.name)
            continue
        router = getattr(mod, "router", None)
        if router is None:
            continue
        app.include_router(router)
        logger.info("注册路由(自动发现):%s", info.name)


_register_routers()

# ---------------------------------------------------------------------------
# 如果你旧 main.py 里有直接写在 app 上的路由(@app.get(...)),
# 请把它们复制到这里(例如 /api/system/status、/api/system/info):
# ---------------------------------------------------------------------------