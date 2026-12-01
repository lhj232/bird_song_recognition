"""
设备管理路由:
    GET    /api/devices        列表(登录可读)
    POST   /api/devices        新增(仅 admin)
    DELETE /api/devices/{id}   删除(仅 admin)

规则:
- 预置设备(DEV-000 / USER-UPLOAD,is_builtin=True)禁止删除。
- 已有识别记录的设备不允许删除(409),避免记录丢失设备归属。
- 设备编码统一转大写,仅允许字母/数字/下划线/短横线。
"""
from __future__ import annotations

import re
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy import delete, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from backend.auth import get_current_user, require_admin
from backend.common import iso
from backend.database import get_session
from backend.models import Device, RecognitionRecord, User

router = APIRouter(prefix="/api/devices", tags=["devices"])

_CODE_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]*$")


class DeviceCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str = Field(..., min_length=2, max_length=64)
    name: str = Field(..., min_length=1, max_length=128)
    device_type: Optional[str] = Field(None, max_length=64)
    location: Optional[str] = Field(None, max_length=255)
    description: Optional[str] = Field(None, max_length=2000)

    @field_validator("code")
    @classmethod
    def _check_code(cls, v: str) -> str:
        v = v.strip()
        if not _CODE_PATTERN.match(v):
            raise ValueError("设备编码只能包含字母、数字、下划线和短横线")
        return v.upper()

    @field_validator("name")
    @classmethod
    def _strip_name(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("设备名称不能为空")
        return v


def _device_out(d: Device, record_count: int) -> dict:
    return {
        "id": d.id,
        "code": d.code,
        "name": d.name,
        "device_type": d.device_type,
        "location": d.location,
        "description": d.description,
        "is_active": d.is_active,
        "is_builtin": d.is_builtin,
        "record_count": record_count,
        "created_at": iso(d.created_at),
    }


@router.get("", summary="设备列表")
async def list_devices(
    session: AsyncSession = Depends(get_session),
    _user: User = Depends(get_current_user),
):
    cnt = (
        select(func.count(RecognitionRecord.id))
        .where(RecognitionRecord.device_id == Device.id)
        .correlate(Device)
        .scalar_subquery()
    )
    rows = (
        await session.execute(
            select(Device, cnt.label("record_count")).order_by(Device.id.asc())
        )
    ).all()
    items = [_device_out(d, c) for d, c in rows]
    return {"total": len(items), "items": items}


@router.post("", status_code=status.HTTP_201_CREATED, summary="新增设备(仅管理员)")
async def create_device(
    body: DeviceCreate,
    session: AsyncSession = Depends(get_session),
    _admin: User = Depends(require_admin),
):
    exists = (
        await session.execute(select(Device.id).where(Device.code == body.code))
    ).scalar_one_or_none()
    if exists is not None:
        raise HTTPException(status_code=409, detail=f"设备编码 {body.code} 已存在")

    device = Device(
        code=body.code,
        name=body.name,
        device_type=(body.device_type or None),
        location=(body.location or None),
        description=(body.description or None),
        is_active=True,
        is_builtin=False,
    )
    session.add(device)
    try:
        await session.commit()
    except IntegrityError:
        await session.rollback()
        raise HTTPException(status_code=409, detail=f"设备编码 {body.code} 已存在")
    await session.refresh(device)
    return _device_out(device, 0)


@router.delete("/{device_id}", summary="删除设备(仅管理员)")
async def delete_device(
    device_id: int,
    session: AsyncSession = Depends(get_session),
    _admin: User = Depends(require_admin),
):
    device = await session.get(Device, device_id)
    if device is None:
        raise HTTPException(status_code=404, detail="设备不存在")
    if device.is_builtin:
        raise HTTPException(status_code=400, detail="系统预置设备不允许删除")

    n = (
        await session.execute(
            select(func.count(RecognitionRecord.id)).where(
                RecognitionRecord.device_id == device_id
            )
        )
    ).scalar_one()
    if n > 0:
        raise HTTPException(
            status_code=409, detail=f"该设备下已有 {n} 条识别记录,无法删除"
        )

    # Core delete:Device.records 为 lazy="raise",避免 ORM 删除触发隐式加载
    await session.execute(delete(Device).where(Device.id == device_id))
    await session.commit()
    return {"success": True, "message": "已删除", "id": device_id}