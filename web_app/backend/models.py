"""
ORM 模型:BirdSpecies、Device、User、RecognitionRecord、Segment。

设计约定:
- 中文名不入库(前端 birdNames.json 查表)。
- 图片不入库(前端 birdImages.json 引用 iNaturalist 外链)。
- 复核状态用 String 字段,不用 Enum;合法取值与流转规则见本文件常量。
- 关系默认全部 lazy="raise",查询时必须显式 selectinload / joinedload,
  避免异步环境下的隐式 IO,也避免历史列表误加载大量分段。
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database import Base

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------
ROLE_ADMIN = "admin"
ROLE_USER = "user"
ALLOWED_ROLES = (ROLE_ADMIN, ROLE_USER)

REVIEW_PENDING = "pending"
REVIEW_TRUSTED = "trusted"
REVIEW_UNTRUSTED = "untrusted"
REVIEW_CONFIRMED = "confirmed"
REVIEW_STATUSES = (
    REVIEW_PENDING,
    REVIEW_TRUSTED,
    REVIEW_UNTRUSTED,
    REVIEW_CONFIRMED,
)

# 状态不设固定顺序:管理员可在 4 种状态之间自由调整。
# confirmed 的“已确认可信 / 已确认不可信”另存于 confirmed_result(trusted / untrusted)。
CONFIRMED_RESULTS = (REVIEW_TRUSTED, REVIEW_UNTRUSTED)

DEVICE_DEFAULT_CODE = "DEV-000"
DEVICE_USER_UPLOAD_CODE = "USER-UPLOAD"


# ---------------------------------------------------------------------------
# User
# ---------------------------------------------------------------------------
class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    username: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    # 角色硬编码:admin / user
    role: Mapped[str] = mapped_column(String(20), nullable=False, default=ROLE_USER)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    last_login_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    def __repr__(self) -> str:
        return f"<User id={self.id} username={self.username!r} role={self.role}>"


# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------
class Device(Base):
    __tablename__ = "devices"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    # 设备编码,如 DEV-000 / USER-UPLOAD
    code: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    device_type: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    location: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    # 系统预置设备(DEV-000 / USER-UPLOAD)禁止删除
    is_builtin: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    records: Mapped[list["RecognitionRecord"]] = relationship(
        back_populates="device", lazy="raise"
    )

    def __repr__(self) -> str:
        return f"<Device id={self.id} code={self.code!r}>"


# ---------------------------------------------------------------------------
# BirdSpecies
# ---------------------------------------------------------------------------
class BirdSpecies(Base):
    __tablename__ = "bird_species"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    # 与模型输出 label 对应(如 "amecro")
    primary_label: Mapped[str] = mapped_column(
        String(64), unique=True, index=True, nullable=False
    )
    scientific_name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    english_name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)

    # 分类信息:genus 由学名首词派生;family / order_name 仅在提供分类表时填充
    genus: Mapped[Optional[str]] = mapped_column(String(128), index=True, nullable=True)
    family: Mapped[Optional[str]] = mapped_column(String(128), index=True, nullable=True)
    order_name: Mapped[Optional[str]] = mapped_column(String(128), index=True, nullable=True)
    order_cn: Mapped[Optional[str]] = mapped_column(String(32), index=True, nullable=True)

    # 保护级别(如 LC / NT / VU / EN / CR,或国家保护级别文本),缺失为 NULL
    conservation_status: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)

    # 科普文本(init_data 不编造,只能通过可选 CSV 导入或后续手工录入)
    morphology: Mapped[Optional[str]] = mapped_column(Text, nullable=True)    # 形态
    vocalization: Mapped[Optional[str]] = mapped_column(Text, nullable=True)  # 鸣声
    habits: Mapped[Optional[str]] = mapped_column(Text, nullable=True)        # 习性
    aliases: Mapped[Optional[str]] = mapped_column(Text, nullable=True)       # 别名

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    records: Mapped[list["RecognitionRecord"]] = relationship(
        back_populates="species", lazy="raise"
    )
    audios: Mapped[list["BirdAudio"]] = relationship(
        back_populates="species", cascade="all, delete-orphan", lazy="raise"
    )

    def __repr__(self) -> str:
        return f"<BirdSpecies id={self.id} label={self.primary_label!r}>"


# ---------------------------------------------------------------------------
# RecognitionRecord
# ---------------------------------------------------------------------------
class RecognitionRecord(Base):
    __tablename__ = "recognition_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)

    # --- 音频信息 ---
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    stored_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    duration: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    sample_rate: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    channels: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    audio_format: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)

    # --- 主结果(对应当前选择的模型 / 对比时的第一个成功模型)---
    model_name: Mapped[Optional[str]] = mapped_column(String(64), index=True, nullable=True)
    display_name: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    top1_label: Mapped[Optional[str]] = mapped_column(String(64), index=True, nullable=True)
    top1_confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    top5: Mapped[Optional[list[Any]]] = mapped_column(JSONB, nullable=True)

    # 完整的 results 列表(多模型对比时保存全部),以及音频基本信息原样快照
    results: Mapped[Optional[list[Any]]] = mapped_column(JSONB, nullable=True)
    audio_info: Mapped[Optional[dict[str, Any]]] = mapped_column(JSONB, nullable=True)

    # --- 滑窗信息 ---
    is_long_audio: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    num_windows: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    warning: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # --- 推理环境 ---
    inference_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    hardware_info: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)

    # --- 关联 ---
    species_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("bird_species.id", ondelete="SET NULL"), index=True, nullable=True
    )
    device_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("devices.id", ondelete="SET NULL"), index=True, nullable=True
    )
    user_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), index=True, nullable=True
    )

    # --- 复核:pending / trusted / untrusted / confirmed(String,不用 Enum) ---
    review_status: Mapped[str] = mapped_column(
        String(20), nullable=False, default=REVIEW_PENDING, index=True
    )
    reviewed_by: Mapped[Optional[int]] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    reviewed_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    review_note: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    # confirmed 状态下的确认结论:trusted(已确认可信)/ untrusted(已确认不可信)
    confirmed_result: Mapped[Optional[str]] = mapped_column(String(20), nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False, index=True
    )

    # --- 关系 ---
    species: Mapped[Optional[BirdSpecies]] = relationship(
        back_populates="records", lazy="raise"
    )
    device: Mapped[Optional[Device]] = relationship(
        back_populates="records", lazy="raise"
    )
    user: Mapped[Optional[User]] = relationship(
        foreign_keys=[user_id], lazy="raise"
    )
    reviewer: Mapped[Optional[User]] = relationship(
        foreign_keys=[reviewed_by], lazy="raise"
    )
    segments: Mapped[list["Segment"]] = relationship(
        back_populates="record",
        cascade="all, delete-orphan",
        order_by="Segment.window_index",
        lazy="raise",
    )

    __table_args__ = (
        Index("ix_records_created_status", "created_at", "review_status"),
    )

    def __repr__(self) -> str:
        return f"<RecognitionRecord id={self.id} file={self.filename!r} top1={self.top1_label!r}>"


# ---------------------------------------------------------------------------
# Segment(滑窗分段结果)
# ---------------------------------------------------------------------------
class Segment(Base):
    __tablename__ = "segments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    record_id: Mapped[int] = mapped_column(
        ForeignKey("recognition_records.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    window_index: Mapped[int] = mapped_column(Integer, nullable=False)
    start_time: Mapped[float] = mapped_column(Float, nullable=False)
    end_time: Mapped[float] = mapped_column(Float, nullable=False)

    top1_label: Mapped[Optional[str]] = mapped_column(String(64), index=True, nullable=True)
    top1_confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    top5: Mapped[Optional[list[Any]]] = mapped_column(JSONB, nullable=True)

    species_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("bird_species.id", ondelete="SET NULL"), nullable=True
    )

    record: Mapped[RecognitionRecord] = relationship(
        back_populates="segments", lazy="raise"
    )
    species: Mapped[Optional[BirdSpecies]] = relationship(lazy="raise")

    def __repr__(self) -> str:
        return (
            f"<Segment id={self.id} record={self.record_id} "
            f"[{self.start_time:.1f}-{self.end_time:.1f}] {self.top1_label!r}>"
        )

# ==============================================================================
# 新增：鸟类音频库表
# ==============================================================================
class BirdAudio(Base):
    """鸟类音频库（N:1 关联 bird_species）"""
    __tablename__ = "bird_audio"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    species_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("bird_species.id", ondelete="CASCADE"), nullable=False
    )
    # 音频来源类型：dataset（数据集）、upload（用户上传）
    source_type: Mapped[str] = mapped_column(String(20), nullable=False, default="upload")
    # 音频位置（本地绝对路径或可访问的URL）
    file_path: Mapped[str] = mapped_column(String(500), nullable=False)
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    duration: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    remark: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    # 关系
    species: Mapped["BirdSpecies"] = relationship(back_populates="audios", lazy="raise")

# 注意：请确保 models.py 的开头 import 有 ForeignKey, Float
# 并且在 BirdSpecies 类内部加上：
# audios: Mapped[list["BirdAudio"]] = relationship(back_populates="species", cascade="all, delete-orphan", lazy="raise")