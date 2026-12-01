"""
认证路由:
    POST /api/auth/register   注册(只会创建 role=user)
    POST /api/auth/login      登录,返回 JWT
    GET  /api/auth/me         当前用户
    GET  /api/auth/users      用户列表(仅 admin,供后台用户管理页只读展示)

管理员账号由 init_data.py 预置,不开放注册:
RegisterRequest 不含 role 字段且 extra="forbid",客户端传 role 会直接 422。
"""
from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from backend.auth import (
    create_access_token,
    get_current_user,
    hash_password,
    require_admin,
    verify_password,
)
from backend.database import get_session
from backend.models import ROLE_USER, User
from backend.schemas import (
    LoginRequest,
    RegisterRequest,
    TokenResponse,
    UserListResponse,
    UserOut,
)

router = APIRouter(prefix="/api/auth", tags=["auth"])

# 用于"用户不存在"时也执行一次哈希校验,减小用户名枚举的时间差
_DUMMY_HASH = hash_password("dummy-password-for-timing")


@router.post(
    "/register",
    response_model=UserOut,
    status_code=status.HTTP_201_CREATED,
    summary="注册普通用户",
)
async def register(
    body: RegisterRequest,
    session: AsyncSession = Depends(get_session),
) -> UserOut:
    # 用户名大小写不敏感去重,避免 Alice / alice 并存造成混淆
    exists = await session.execute(
        select(User.id).where(func.lower(User.username) == body.username.lower())
    )
    if exists.scalar_one_or_none() is not None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="用户名已存在")

    user = User(
        username=body.username,
        password_hash=hash_password(body.password),
        role=ROLE_USER,  # 硬编码:注册永远只能是普通用户
        is_active=True,
    )
    session.add(user)
    try:
        await session.commit()
    except IntegrityError:
        # 并发注册同名用户时,唯一约束兜底
        await session.rollback()
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="用户名已存在")
    await session.refresh(user)
    return UserOut.model_validate(user)


@router.post("/login", response_model=TokenResponse, summary="登录")
async def login(
    body: LoginRequest,
    session: AsyncSession = Depends(get_session),
) -> TokenResponse:
    result = await session.execute(select(User).where(User.username == body.username))
    user = result.scalar_one_or_none()

    if user is None:
        verify_password(body.password, _DUMMY_HASH)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="用户名或密码错误"
        )
    if not verify_password(body.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="用户名或密码错误"
        )
    if not user.is_active:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="账号已被禁用")

    user.last_login_at = datetime.now(timezone.utc)
    await session.commit()
    await session.refresh(user)

    token, expires_in = create_access_token(user)
    return TokenResponse(
        access_token=token,
        token_type="bearer",
        expires_in=expires_in,
        user=UserOut.model_validate(user),
    )


@router.get("/me", response_model=UserOut, summary="当前用户")
async def me(current_user: User = Depends(get_current_user)) -> UserOut:
    return UserOut.model_validate(current_user)


@router.get("/users", response_model=UserListResponse, summary="用户列表(仅管理员)")
async def list_users(
    _admin: User = Depends(require_admin),
    session: AsyncSession = Depends(get_session),
) -> UserListResponse:
    result = await session.execute(select(User).order_by(User.id.asc()))
    users = result.scalars().all()
    return UserListResponse(
        total=len(users),
        items=[UserOut.model_validate(u) for u in users],
    )