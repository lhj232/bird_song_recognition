"""
初始化脚本(可重复运行,幂等):

1. 建表
2. 读取 train_metadata.csv,灌入 bird_species(primary_label / scientific_name / english_name)
   - 同时合并 class_map 中的 label(保证模型 182 类全部有记录)
   - 只填充空字段,不覆盖已有(含手工修改)的数据
3. 可选:--taxonomy 导入分类/保护级别/科普文本 CSV
4. 预置 admin 用户(密码来自环境变量 ADMIN_PASSWORD)
5. 预置设备 DEV-000 与 USER-UPLOAD

运行方式(在 web_app 目录下):
    python -m backend.init_data
    python -m backend.init_data --csv "D:/data/train_metadata.csv"
    python -m backend.init_data --taxonomy "D:/data/species_info.csv"

环境变量:
    DATABASE_URL     数据库连接串
    ADMIN_USERNAME   管理员用户名,默认 admin
    ADMIN_PASSWORD   管理员初始密码,默认 admin123456(请务必修改)
    TRAIN_METADATA_CSV  train_metadata.csv 路径(可替代 --csv)

--taxonomy CSV 格式(UTF-8,首行为表头,列均可选,primary_label 必须有):
    primary_label,family,order_name,conservation_status,morphology,vocalization,habits,aliases
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import os
import sys
from pathlib import Path
from typing import Optional

from passlib.context import CryptContext
from sqlalchemy import select

from backend.database import AsyncSessionLocal, dispose_engine, init_db
from backend.models import (
    DEVICE_DEFAULT_CODE,
    DEVICE_USER_UPLOAD_CODE,
    ROLE_ADMIN,
    BirdSpecies,
    Device,
    User,
)

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

# csv 中可能出现的英文名列名(按优先级)
ENGLISH_NAME_COLUMNS = ("common_name", "english_name", "english", "common")
SCIENTIFIC_NAME_COLUMNS = ("scientific_name", "sci_name", "latin_name")

# --taxonomy 允许写入的字段
TAXONOMY_FIELDS = (
    "family",
    "order_name",
    "conservation_status",
    "morphology",
    "vocalization",
    "habits",
    "aliases",
)


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------
def _clean(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    value = value.strip()
    if not value or value.lower() in ("nan", "none", "null"):
        return None
    return value


def _first_col(row: dict, candidates: tuple[str, ...]) -> Optional[str]:
    for col in candidates:
        if col in row:
            v = _clean(row.get(col))
            if v:
                return v
    return None


def _genus_of(scientific_name: Optional[str]) -> Optional[str]:
    if not scientific_name:
        return None
    parts = scientific_name.split()
    return parts[0] if parts else None


def find_metadata_csv(cli_path: Optional[str]) -> Path:
    candidates: list[Path] = []
    if cli_path:
        candidates.append(Path(cli_path))
    env_path = os.getenv("TRAIN_METADATA_CSV")
    if env_path:
        candidates.append(Path(env_path))
    try:
        from backend.config import PROJECT_ROOT  # type: ignore

        root = Path(PROJECT_ROOT)
        candidates += [
            root / "data_raw" / "birdclef2024" / "train_metadata.csv",
            root / "train_metadata.csv",
            root / "data" / "train_metadata.csv",
            root / "datasets" / "train_metadata.csv",
        ]
    except Exception:
        pass

    for p in candidates:
        if p.is_file():
            return p

    tried = "\n  ".join(str(p) for p in candidates) or "(无候选路径)"
    raise FileNotFoundError(
        "找不到 train_metadata.csv。已尝试:\n  "
        + tried
        + "\n请使用 --csv 指定路径,或设置环境变量 TRAIN_METADATA_CSV。"
    )


def read_species_from_csv(csv_path: Path) -> dict[str, dict]:
    """返回 {primary_label: {scientific_name, english_name, genus}}。"""
    species: dict[str, dict] = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "primary_label" not in reader.fieldnames:
            raise ValueError(
                f"{csv_path} 缺少 primary_label 列,现有列:{reader.fieldnames}"
            )
        for row in reader:
            label = _clean(row.get("primary_label"))
            if not label:
                continue
            entry = species.setdefault(
                label, {"scientific_name": None, "english_name": None}
            )
            if not entry["scientific_name"]:
                entry["scientific_name"] = _first_col(row, SCIENTIFIC_NAME_COLUMNS)
            if not entry["english_name"]:
                entry["english_name"] = _first_col(row, ENGLISH_NAME_COLUMNS)

    for entry in species.values():
        entry["genus"] = _genus_of(entry["scientific_name"])
    return species


def merge_class_map(species: dict[str, dict]) -> int:
    """用 class_map 补齐 csv 里没有的 label / 缺失的名称。返回新增 label 数。"""
    try:
        from backend.services.class_service import class_map  # type: ignore
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] 无法导入 class_map,跳过合并:{exc}")
        return 0

    if not getattr(class_map, "loaded", False):
        print("[WARN] class_map 未加载,跳过合并")
        return 0

    common = getattr(class_map, "label_to_common", {}) or {}
    scientific = getattr(class_map, "label_to_scientific", {}) or {}
    added = 0
    for label in set(common) | set(scientific):
        if label not in species:
            species[label] = {
                "scientific_name": None,
                "english_name": None,
                "genus": None,
            }
            added += 1
        entry = species[label]
        if not entry["english_name"]:
            entry["english_name"] = _clean(common.get(label))
        if not entry["scientific_name"]:
            entry["scientific_name"] = _clean(scientific.get(label))
        if not entry["genus"]:
            entry["genus"] = _genus_of(entry["scientific_name"])
    return added


# ---------------------------------------------------------------------------
# 写库
# ---------------------------------------------------------------------------
async def upsert_species(species: dict[str, dict]) -> tuple[int, int]:
    created = updated = 0
    async with AsyncSessionLocal() as session:
        result = await session.execute(select(BirdSpecies))
        existing = {s.primary_label: s for s in result.scalars().all()}

        for label, data in species.items():
            sp = existing.get(label)
            if sp is None:
                session.add(BirdSpecies(primary_label=label, **data))
                created += 1
                continue
            changed = False
            for key, value in data.items():
                # 只补空字段,不覆盖已有数据
                if value and not getattr(sp, key):
                    setattr(sp, key, value)
                    changed = True
            if changed:
                updated += 1
        await session.commit()
    return created, updated


async def import_taxonomy(path: Path) -> int:
    """从可选 CSV 导入分类 / 保护级别 / 科普文本,只补空字段。"""
    if not path.is_file():
        raise FileNotFoundError(f"--taxonomy 文件不存在:{path}")

    rows: dict[str, dict[str, str]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "primary_label" not in reader.fieldnames:
            raise ValueError("taxonomy CSV 缺少 primary_label 列")
        for row in reader:
            label = _clean(row.get("primary_label"))
            if not label:
                continue
            rows[label] = {
                k: v
                for k in TAXONOMY_FIELDS
                if (v := _clean(row.get(k))) is not None
            }

    touched = 0
    async with AsyncSessionLocal() as session:
        result = await session.execute(select(BirdSpecies))
        existing = {s.primary_label: s for s in result.scalars().all()}
        for label, data in rows.items():
            sp = existing.get(label)
            if sp is None:
                continue
            changed = False
            for key, value in data.items():
                if not getattr(sp, key):
                    setattr(sp, key, value)
                    changed = True
            if changed:
                touched += 1
        await session.commit()
    return touched


async def ensure_admin() -> str:
    username = os.getenv("ADMIN_USERNAME", "admin").strip() or "admin"
    password = os.getenv("ADMIN_PASSWORD", "admin123456")
    async with AsyncSessionLocal() as session:
        result = await session.execute(select(User).where(User.username == username))
        user = result.scalar_one_or_none()
        if user is not None:
            # 已存在则不重置密码,仅保证角色与启用状态正确
            changed = False
            if user.role != ROLE_ADMIN:
                user.role = ROLE_ADMIN
                changed = True
            if not user.is_active:
                user.is_active = True
                changed = True
            if changed:
                await session.commit()
            return f"管理员 '{username}' 已存在(密码未改动)"
        session.add(
            User(
                username=username,
                password_hash=pwd_context.hash(password),
                role=ROLE_ADMIN,
                is_active=True,
            )
        )
        await session.commit()
    if password == "admin123456":
        return (
            f"已创建管理员 '{username}',使用的是默认密码 admin123456,"
            "请尽快通过 ADMIN_PASSWORD 重新初始化或修改!"
        )
    return f"已创建管理员 '{username}'"


async def ensure_devices() -> int:
    presets = [
        {
            "code": DEVICE_DEFAULT_CODE,
            "name": "默认设备",
            "device_type": "default",
            "description": "系统预置的默认采集设备",
        },
        {
            "code": DEVICE_USER_UPLOAD_CODE,
            "name": "用户上传",
            "device_type": "upload",
            "description": "用户通过网页上传的音频",
        },
    ]
    created = 0
    async with AsyncSessionLocal() as session:
        for p in presets:
            result = await session.execute(select(Device).where(Device.code == p["code"]))
            if result.scalar_one_or_none() is None:
                session.add(Device(is_builtin=True, is_active=True, **p))
                created += 1
        await session.commit()
    return created


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------
async def main(csv_arg: Optional[str], taxonomy_arg: Optional[str]) -> None:
    print("[1/5] 建表 ...")
    await init_db()

    print("[2/5] 导入鸟种 ...")
    csv_path = find_metadata_csv(csv_arg)
    print(f"      使用 {csv_path}")
    species = read_species_from_csv(csv_path)
    print(f"      csv 中共 {len(species)} 个 primary_label")
    added = merge_class_map(species)
    if added:
        print(f"      class_map 额外补充 {added} 个 label")
    created, updated = await upsert_species(species)
    print(f"      新增 {created} 条,补全 {updated} 条")

    if taxonomy_arg:
        print("[3/5] 导入分类/科普 CSV ...")
        n = await import_taxonomy(Path(taxonomy_arg))
        print(f"      更新 {n} 个鸟种")
    else:
        print("[3/5] 未指定 --taxonomy,跳过(family/保护级别/科普文本保持为空)")

    print("[4/5] 预置管理员 ...")
    print("      " + await ensure_admin())

    print("[5/5] 预置设备 ...")
    n = await ensure_devices()
    print(f"      新增 {n} 台(DEV-000 / USER-UPLOAD)")

    print("初始化完成。")


async def _run_all(csv_arg, taxonomy_arg):
    try:
        await main(csv_arg, taxonomy_arg)
    finally:
        await dispose_engine()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MambaBird 数据初始化")
    parser.add_argument("--csv", default=None, help="train_metadata.csv 路径")
    parser.add_argument(
        "--taxonomy", default=None, help="可选:分类/保护级别/科普文本 CSV 路径"
    )
    args = parser.parse_args()

    try:
        asyncio.run(_run_all(args.csv, args.taxonomy))
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)