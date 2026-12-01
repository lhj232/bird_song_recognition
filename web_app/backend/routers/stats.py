"""
统计路由(登录可用;admin 统计全部,普通用户只统计自己的记录):
    GET /api/stats/overview   总记录 / 今日 / 鸟种数 / 平均置信度 / 待复核数
    GET /api/stats/charts     近 7 日趋势 / 复核状态分布 / 鸟种排行 Top10

约定:avg_confidence 为模型输出原值(假定 0~1),无记录时为 null。
近 7 日趋势按服务器本地时区分桶,只拉取 7 天内的 created_at 在 Python 里聚合。
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.auth import get_current_user
from backend.common import apply_scope, names_for
from backend.database import get_session
from backend.models import (
    REVIEW_PENDING,
    REVIEW_STATUSES,
    ROLE_ADMIN,
    BirdSpecies,
    RecognitionRecord,
    User,
)

router = APIRouter(prefix="/api/stats", tags=["stats"])

R = RecognitionRecord


def _local_midnight() -> datetime:
    return datetime.now().astimezone().replace(
        hour=0, minute=0, second=0, microsecond=0
    )


@router.get("/overview", summary="概览统计卡片")
async def overview(
    session: AsyncSession = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    midnight = _local_midnight()
    stmt = select(
        func.count(R.id),
        func.count(R.id).filter(R.created_at >= midnight),
        func.count(func.distinct(R.top1_label)),
        func.avg(R.top1_confidence),
        func.count(R.id).filter(R.review_status == REVIEW_PENDING),
    )
    stmt = apply_scope(stmt, current_user)
    total, today, species_count, avg_conf, pending = (
        await session.execute(stmt)
    ).one()

    species_total = (
        await session.execute(select(func.count(BirdSpecies.id)))
    ).scalar_one()

    return {
        "scope": "all" if current_user.role == ROLE_ADMIN else "mine",
        "total_records": total,
        "today_records": today,
        "species_count": species_count,  # 已识别到的不同鸟种数(按 top1)
        "species_total": species_total,  # 鸟种库总数
        "avg_confidence": float(avg_conf) if avg_conf is not None else None,
        "pending_count": pending,
    }


@router.get("/charts", summary="图表数据")
async def charts(
    session: AsyncSession = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    # ---- 近 7 日趋势(含今天,缺失日补 0)----
    start = _local_midnight() - timedelta(days=6)
    rows = await session.execute(
        apply_scope(select(R.created_at).where(R.created_at >= start), current_user)
    )
    counter: Counter = Counter()
    for (created_at,) in rows.all():
        counter[created_at.astimezone().date()] += 1
    trend = []
    for i in range(7):
        d = (start + timedelta(days=i)).date()
        trend.append({"date": d.isoformat(), "count": counter.get(d, 0)})

    # ---- 复核状态分布(三种状态都返回,缺失补 0)----
    status_rows = await session.execute(
        apply_scope(
            select(R.review_status, func.count(R.id)).group_by(R.review_status),
            current_user,
        )
    )
    status_map = {s: c for s, c in status_rows.all()}
    review_distribution = [
        {"status": s, "count": status_map.get(s, 0)} for s in REVIEW_STATUSES
    ]

    # ---- 鸟种排行 Top10(按 top1_label)----
    rank_rows = (
        await session.execute(
            apply_scope(
                select(R.top1_label, func.count(R.id).label("cnt"))
                .where(R.top1_label.is_not(None))
                .group_by(R.top1_label)
                .order_by(func.count(R.id).desc(), R.top1_label.asc())
                .limit(10),
                current_user,
            )
        )
    ).all()

    labels = [lbl for lbl, _ in rank_rows]
    smap: dict[str, BirdSpecies] = {}
    if labels:
        sp_rows = await session.execute(
            select(BirdSpecies).where(BirdSpecies.primary_label.in_(labels))
        )
        smap = {s.primary_label: s for s in sp_rows.scalars().all()}

    species_ranking = []
    for label, cnt in rank_rows:
        en, sci = names_for(label, smap.get(label))
        species_ranking.append(
            {
                "label": label,
                "english_name": en,
                "scientific_name": sci,
                "name_zh": None,  # 前端查 birdNames.json
                "count": cnt,
            }
        )

    return {
        "trend_7d": trend,
        "review_distribution": review_distribution,
        "species_ranking": species_ranking,
    }