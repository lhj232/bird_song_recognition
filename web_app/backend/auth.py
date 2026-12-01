"""
认证模块:JWT 创建/校验、bcrypt 密码哈希、当前用户依赖、管理员依赖。

环境变量:
    JWT_SECRET_KEY       签名密钥(生产/答辩演示前务必修改)
    JWT_ALGORITHM        默认 HS256
    JWT_EXPIRE_MINUTES   令牌有效期(分钟),默认 1440

角色硬编码:admin / user(见 backend.models.ROLE_ADMIN / ROLE_USER)。
角色以数据库为准,不信任令牌中的 role 字段,管理员改角色后即时生效。
"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jose import JWTError, jwt
from passlib.context import CryptContext
from sqlalchemy.ext.asyncio import AsyncSession

from backend.database import get_session
from backend.models import ROLE_ADMIN, User

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
_DEFAULT_SECRET = "change-me-in-production-mambabird-dev-secret"

JWT_SECRET_KEY: str = os.getenv("JWT_SECRET_KEY", _DEFAULT_SECRET)
JWT_ALGORITHM: str = os.getenv("JWT_ALGORITHM", "HS256")
JWT_EXPIRE_MINUTES: int = int(os.getenv("JWT_EXPIRE_MINUTES", "1440"))

if JWT_SECRET_KEY == _DEFAULT_SECRET:
    logger.warning(
        "JWT_SECRET_KEY 使用的是默认值,仅限本地开发。请设置环境变量 JWT_SECRET_KEY。"
    )

# bcrypt 只处理前 72 字节,超长密码在入口处拒绝(schemas 中也有校验)
BCRYPT_MAX_BYTES = 72

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

# auto_error=False:缺少令牌时由我们自己返回统一的 401 中文提示
_bearer_scheme = HTTPBearer(auto_error=False)


# ---------------------------------------------------------------------------
# 密码
# ---------------------------------------------------------------------------
def hash_password(plain_password: str) -> str:
    if len(plain_password.encode("utf-8")) > BCRYPT_MAX_BYTES:
        raise ValueError(f"密码长度不能超过 {BCRYPT_MAX_BYTES} 字节")
    return pwd_context.hash(plain_password)


def verify_password(plain_password: str, password_hash: str) -> bool:
    try:
        return pwd_context.verify(plain_password, password_hash)
    except (ValueError, TypeError):
        # 哈希格式损坏或密码超长等情况,一律视为校验失败
        return False


# ---------------------------------------------------------------------------
# JWT
# ---------------------------------------------------------------------------
def create_access_token(user: User, expires_minutes: Optional[int] = None) -> tuple[str, int]:
    """返回 (token, expires_in_seconds)。sub 存用户 id(字符串)。"""
    minutes = expires_minutes if expires_minutes is not None else JWT_EXPIRE_MINUTES
    now = datetime.now(timezone.utc)
    expire = now + timedelta(minutes=minutes)
    payload: dict[str, Any] = {
        "sub": str(user.id),
        "username": user.username,
        "role": user.role,  # 仅供前端调试参考,服务端鉴权不使用
        "iat": int(now.timestamp()),
        "exp": int(expire.timestamp()),
    }
    token = jwt.encode(payload, JWT_SECRET_KEY, algorithm=JWT_ALGORITHM)
    return token, minutes * 60


def decode_access_token(token: str) -> Optional[dict[str, Any]]:
    """校验签名与过期时间;失败返回 None。"""
    try:
        return jwt.decode(token, JWT_SECRET_KEY, algorithms=[JWT_ALGORITHM])
    except JWTError:
        return None


# ---------------------------------------------------------------------------
# 依赖
# ---------------------------------------------------------------------------
def _unauthorized(detail: str = "未登录或登录已过期") -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


async def _user_from_credentials(
    credentials: Optional[HTTPAuthorizationCredentials],
    session: AsyncSession,
) -> User:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise _unauthorized()

    payload = decode_access_token(credentials.credentials)
    if payload is None:
        raise _unauthorized()

    try:
        user_id = int(payload.get("sub", ""))
    except (TypeError, ValueError):
        raise _unauthorized()

    user = await session.get(User, user_id)
    if user is None:
        raise _unauthorized("用户不存在")
    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="账号已被禁用"
        )
    return user


async def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer_scheme),
    session: AsyncSession = Depends(get_session),
) -> User:
    """必须登录,否则 401。"""
    return await _user_from_credentials(credentials, session)


async def get_optional_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer_scheme),
    session: AsyncSession = Depends(get_session),
) -> Optional[User]:
    """可选登录:没带令牌返回 None;带了无效令牌仍然返回 401。"""
    if credentials is None:
        return None
    return await _user_from_credentials(credentials, session)


async def require_admin(user: User = Depends(get_current_user)) -> User:
    """必须是管理员,否则 403。"""
    if user.role != ROLE_ADMIN:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="需要管理员权限"
        )
    return user