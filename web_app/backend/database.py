"""
数据库层:SQLAlchemy 2.0 async + asyncpg + PostgreSQL。

连接串通过环境变量 DATABASE_URL 配置,默认:
    postgresql+asyncpg://postgres:postgres@localhost:5432/mambabird

Windows PowerShell 示例:
    $env:DATABASE_URL = "postgresql+asyncpg://postgres:你的密码@localhost:5432/mambabird"
"""
from __future__ import annotations

import os
from typing import AsyncIterator

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

DATABASE_URL: str = os.getenv(
    "DATABASE_URL",
    "postgresql+asyncpg://postgres:postgres@localhost:5432/mambabird",
)

SQL_ECHO: bool = os.getenv("SQL_ECHO", "0") in ("1", "true", "True")

engine = create_async_engine(
    DATABASE_URL,
    echo=SQL_ECHO,
    pool_pre_ping=True,
    pool_size=10,
    max_overflow=20,
)

# expire_on_commit=False:commit 后对象属性仍可读取(异步环境下避免隐式 IO)
AsyncSessionLocal = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autoflush=False,
)


class Base(DeclarativeBase):
    """所有 ORM 模型的基类。"""


async def get_session() -> AsyncIterator[AsyncSession]:
    """FastAPI 依赖:每个请求一个 session,请求结束自动关闭。"""
    async with AsyncSessionLocal() as session:
        yield session


async def init_db() -> None:
    """启动时建表,并补齐轻量迁移需要的列(create_all 不会修改已存在的表)。"""
    # 延迟导入,确保所有模型都已注册到 Base.metadata
    from backend import models  # noqa: F401

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        # 轻量迁移:create_all 不会给已存在的表补列,
        # 这里补 confirmed 状态需要的“已确认可信 / 已确认不可信”标记
        await conn.execute(
            text(
                "ALTER TABLE recognition_records "
                "ADD COLUMN IF NOT EXISTS confirmed_result VARCHAR(20)"
            )
        )


async def dispose_engine() -> None:
    """应用关闭时释放连接池。"""
    await engine.dispose()