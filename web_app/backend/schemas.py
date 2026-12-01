"""Pydantic 响应/请求模型。"""
from typing import Any, Optional
from pydantic import BaseModel
import re as _re
from datetime import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

_USERNAME_PATTERN = _re.compile(r"^[A-Za-z0-9_.\-]+$")
_BCRYPT_MAX_BYTES = 72

class ModelInfoItem(BaseModel):
    name: str
    display_name: str
    loaded: bool
    load_error: Optional[str] = None
    device: str
    num_classes: int
    checkpoint_path: Optional[str] = None
    reported_metrics: Optional[dict[str, Any]] = None


class ModelsResponse(BaseModel):
    default_model: str
    models: list[ModelInfoItem]


class Top5Item(BaseModel):
    label: str
    display_name: Optional[str] = None
    confidence: float


class WindowResult(BaseModel):
    index: int
    start: float
    end: float
    top5: list[Top5Item]


class SinglePredictResult(BaseModel):
    model: str
    display_name: str
    top5: list[Top5Item] = []
    windows: list[WindowResult] = []
    num_windows: int = 0
    is_long_audio: bool = False
    inference_ms: Optional[float] = None
    error: Optional[str] = None


class PredictResponse(BaseModel):
    success: bool
    message: str
    record_id: Optional[int] = None
    results: list[SinglePredictResult] = []
    info: Optional[dict[str, Any]] = None

class LoginRequest(BaseModel):
    """登录请求(JSON)。"""

    model_config = ConfigDict(extra="forbid")

    username: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=1, max_length=128)

    @field_validator("username")
    @classmethod
    def _strip_username(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("用户名不能为空")
        return v


class RegisterRequest(BaseModel):
    """
    注册请求。不含 role 字段,且禁止额外字段:
    客户端即使传 role=admin 也会得到 422,注册只能创建普通用户。
    """

    model_config = ConfigDict(extra="forbid")

    username: str = Field(..., min_length=3, max_length=32)
    password: str = Field(..., min_length=6, max_length=72)

    @field_validator("username")
    @classmethod
    def _check_username(cls, v: str) -> str:
        v = v.strip()
        if not _USERNAME_PATTERN.match(v):
            raise ValueError("用户名只能包含字母、数字、下划线、点和短横线")
        return v

    @field_validator("password")
    @classmethod
    def _check_password(cls, v: str) -> str:
        # bcrypt 仅处理前 72 字节,中文密码每字 3 字节,这里按字节数校验
        if len(v.encode("utf-8")) > _BCRYPT_MAX_BYTES:
            raise ValueError("密码过长(最多 72 字节,约 24 个汉字)")
        return v


class UserOut(BaseModel):
    """对外的用户信息,不含密码哈希。"""

    model_config = ConfigDict(from_attributes=True)

    id: int
    username: str
    role: str  # "admin" | "user"
    is_active: bool
    created_at: datetime
    last_login_at: Optional[datetime] = None


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int  # 秒
    user: UserOut


class UserListResponse(BaseModel):
    total: int
    items: list[UserOut]