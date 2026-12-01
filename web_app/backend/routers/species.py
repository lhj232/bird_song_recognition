"""
鸟种科普路由(需登录):
    GET /api/species                   列表:q / family / order_name / genus / labels + 分页
    GET /api/species/taxonomy          分类树数据(目 → 科 + 属统计),目带 order_cn
    GET /api/species/{primary_label}   详情 + 该鸟的历史识别记录

说明:
- 中文名不在库里,所有结果带 name_zh: null 占位,由前端 birdNames.json 填充。
- 目的中文名 order_cn 在库里(由 backend.update_order_cn 回填),taxonomy 接口直接返回。
- 想按中文鸟名搜索:前端把中文关键词查表得到 label 列表,通过 labels=a,b,c 传入。
- q 同时匹配 label / 英文名 / 学名 / 别名 / 拉丁目名 / 中文目名。
- family / order_name 默认为空(train_metadata.csv 没有),需通过 init_data --taxonomy 导入;
  为空时 taxonomy 接口仍返回按属(genus)的统计,前端可退化为按属分组。
- 关联识别记录遵循数据权限:admin 看全部,普通用户只看自己的。
"""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import joinedload

from backend.auth import get_current_user
from backend.common import (
    apply_scope,
    like_pattern,
    record_to_item,
    species_to_dict,
)
from backend.database import get_session
from backend.models import BirdSpecies, RecognitionRecord, User

router = APIRouter(prefix="/api/species", tags=["species"])


@router.get("", summary="鸟种列表")
async def list_species(
    q: Optional[str] = Query(
        None, description="匹配 label/英文名/学名/别名/拉丁目名/中文目名"
    ),
    family: Optional[str] = None,
    order_name: Optional[str] = None,
    genus: Optional[str] = None,
    labels: Optional[str] = Query(None, description="逗号分隔的 primary_label"),
    page: int = Query(1, ge=1),
    page_size: int = Query(60, ge=1, le=500),
    session: AsyncSession = Depends(get_session),
    _user: User = Depends(get_current_user),
):
    conds = []
    if q and q.strip():
        pat = like_pattern(q.strip())
        conds.append(
            or_(
                BirdSpecies.primary_label.ilike(pat, escape="\\"),
                BirdSpecies.english_name.ilike(pat, escape="\\"),
                BirdSpecies.scientific_name.ilike(pat, escape="\\"),
                BirdSpecies.aliases.ilike(pat, escape="\\"),
                BirdSpecies.order_name.ilike(pat, escape="\\"),
                BirdSpecies.order_cn.ilike(pat, escape="\\"),
            )
        )
    if family:
        conds.append(BirdSpecies.family == family)
    if order_name:
        conds.append(BirdSpecies.order_name == order_name)
    if genus:
        conds.append(BirdSpecies.genus == genus)
    if labels:
        label_list = [x.strip() for x in labels.split(",") if x.strip()]
        if label_list:
            conds.append(BirdSpecies.primary_label.in_(label_list))

    total = (
        await session.execute(select(func.count(BirdSpecies.id)).where(*conds))
    ).scalar_one()

    rows = (
        await session.execute(
            select(BirdSpecies)
            .where(*conds)
            .order_by(
                BirdSpecies.scientific_name.asc().nulls_last(),
                BirdSpecies.primary_label.asc(),
            )
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
    ).scalars().all()

    return {
        "total": total,
        "page": page,
        "page_size": page_size,
        "items": [species_to_dict(s, full=False) for s in rows],
    }


@router.get("/taxonomy", summary="分类树数据")
async def taxonomy(
    session: AsyncSession = Depends(get_session),
    _user: User = Depends(get_current_user),
):
    rows = (
        await session.execute(
            select(
                BirdSpecies.order_name,
                BirdSpecies.order_cn,
                BirdSpecies.family,
                func.count(BirdSpecies.id),
            ).group_by(
                BirdSpecies.order_name,
                BirdSpecies.order_cn,
                BirdSpecies.family,
            )
        )
    ).all()

    orders: dict[Optional[str], dict] = {}
    has_family = False
    for order_name, order_cn, fam, cnt in rows:
        if fam is not None:
            has_family = True
        o = orders.setdefault(
            order_name,
            {"name": order_name, "order_cn": None, "count": 0, "families": {}},
        )
        # 同一个目下若出现多个 order_cn(部分记录为空),取第一个非空值
        if order_cn and not o["order_cn"]:
            o["order_cn"] = order_cn
        o["count"] += cnt
        o["families"][fam] = o["families"].get(fam, 0) + cnt

    def _sort_key(name: Optional[str]) -> tuple:
        return (name is None, name or "")

    order_list = []
    for key in sorted(orders, key=_sort_key):
        o = orders[key]
        fams = [
            {"name": fn, "count": fc}
            for fn, fc in sorted(o["families"].items(), key=lambda kv: _sort_key(kv[0]))
        ]
        order_list.append(
            {
                "name": o["name"],
                "order_cn": o["order_cn"],
                "count": o["count"],
                "families": fams,
            }
        )

    genus_rows = (
        await session.execute(
            select(BirdSpecies.genus, func.count(BirdSpecies.id))
            .group_by(BirdSpecies.genus)
            .order_by(BirdSpecies.genus.asc().nulls_last())
        )
    ).all()

    return {
        "has_family": has_family,  # False 表示还没导入分类表,前端可按属分组
        "orders": order_list,
        "genera": [{"name": g, "count": c} for g, c in genus_rows],
    }


@router.get("/{primary_label}", summary="鸟种详情 + 历史识别记录")
async def species_detail(
    primary_label: str,
    records_limit: int = Query(20, ge=0, le=100),
    session: AsyncSession = Depends(get_session),
    current_user: User = Depends(get_current_user),
):
    sp = (
        await session.execute(
            select(BirdSpecies).where(BirdSpecies.primary_label == primary_label)
        )
    ).scalar_one_or_none()
    if sp is None:
        raise HTTPException(status_code=404, detail="鸟种不存在")

    R = RecognitionRecord
    record_total = (
        await session.execute(
            apply_scope(
                select(func.count(R.id)).where(R.species_id == sp.id), current_user
            )
        )
    ).scalar_one()

    # records_limit=0 表示详情页不需要识别记录,直接跳过查询
    rec_rows = []
    if records_limit > 0:
        rec_rows = (
            await session.execute(
                apply_scope(
                    select(R)
                    .where(R.species_id == sp.id)
                    .options(
                        joinedload(R.species),
                        joinedload(R.device),
                        joinedload(R.user),
                    )
                    .order_by(R.created_at.desc(), R.id.desc())
                    .limit(records_limit),
                    current_user,
                )
            )
        ).scalars().all()

    return {
        "species": species_to_dict(sp, full=True),
        "record_total": record_total,
        "records": [record_to_item(r) for r in rec_rows],
    }