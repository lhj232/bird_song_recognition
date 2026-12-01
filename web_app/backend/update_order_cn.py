"""
按 CSV 批量回填 bird_species.order_cn(目中文名)。

CSV 格式(UTF-8,首行表头,列名固定):
    order_name,order_cn
    Columbiformes,鸽形目
    Passeriformes,雀形目

运行(在 web_app 目录下):
    python -m backend.update_order_cn --csv "D:/data/order_cn.csv"
    python -m backend.update_order_cn --csv "D:/data/order_cn.csv" --dry-run

规则:
- 按 order_name 匹配(去首尾空格,忽略大小写)。
- 只更新 order_cn 为 NULL 或空串的记录,不覆盖已有值。
- 幂等:重复运行时,已填充的记录不会再被更新(更新数为 0)。
- order_cn 超过 32 个字符(列定义 VARCHAR(32))的行会跳过并警告。
- CSV 内同一个 order_name 出现多次且中文名不同时,保留第一条并警告。
- --dry-run:执行更新后回滚,只看统计,不写库。

环境变量:DATABASE_URL(同 database.py)
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import sys
from pathlib import Path

from sqlalchemy import func, or_, select, update

from backend.database import AsyncSessionLocal, dispose_engine
from backend.models import BirdSpecies

MAX_LEN = 32


def read_mapping(path: Path) -> dict[str, tuple[str, str]]:
    """返回 {order_name 小写: (order_name 原样, order_cn)}。"""
    if not path.is_file():
        raise FileNotFoundError(f"CSV 文件不存在:{path}")

    mapping: dict[str, tuple[str, str]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        headers = [h.strip() for h in (reader.fieldnames or [])]
        if "order_name" not in headers or "order_cn" not in headers:
            raise ValueError(
                f"CSV 必须包含 order_name 和 order_cn 两列,现有列:{headers}"
            )
        # 表头可能带空格,统一规整
        reader.fieldnames = headers

        for lineno, row in enumerate(reader, start=2):
            name = (row.get("order_name") or "").strip()
            cn = (row.get("order_cn") or "").strip()
            if not name or not cn:
                print(f"[WARN] 第 {lineno} 行 order_name 或 order_cn 为空,已跳过")
                continue
            if len(cn) > MAX_LEN:
                print(f"[WARN] 第 {lineno} 行 order_cn 超过 {MAX_LEN} 字符,已跳过:{cn}")
                continue
            key = name.lower()
            if key in mapping:
                if mapping[key][1] != cn:
                    print(
                        f"[WARN] 第 {lineno} 行 {name} 重复且中文名不同,"
                        f"保留 {mapping[key][1]},忽略 {cn}"
                    )
                continue
            mapping[key] = (name, cn)
    return mapping


async def run(csv_path: Path, dry_run: bool) -> None:
    mapping = read_mapping(csv_path)
    print(f"CSV 有效条目 {len(mapping)} 条" + ("(dry-run,不会写库)" if dry_run else ""))
    if not mapping:
        print("没有可处理的数据。")
        return

    updated_total = 0
    not_found: list[str] = []
    rows_out: list[tuple[str, str, int, int, int]] = []

    async with AsyncSessionLocal() as session:
        try:
            for key, (name, cn) in mapping.items():
                lower_order = func.lower(BirdSpecies.order_name)

                total = (
                    await session.execute(
                        select(func.count(BirdSpecies.id)).where(lower_order == key)
                    )
                ).scalar_one()
                if total == 0:
                    not_found.append(name)
                    continue

                result = await session.execute(
                    update(BirdSpecies)
                    .where(
                        lower_order == key,
                        or_(BirdSpecies.order_cn.is_(None), BirdSpecies.order_cn == ""),
                    )
                    .values(order_cn=cn)
                )
                updated = result.rowcount or 0
                updated_total += updated
                rows_out.append((name, cn, total, updated, total - updated))

            if dry_run:
                await session.rollback()
            else:
                await session.commit()
        except Exception:
            await session.rollback()
            raise

        # 库里仍然没有中文目名的目(便于补 CSV)
        remain = (
            await session.execute(
                select(BirdSpecies.order_name, func.count(BirdSpecies.id))
                .where(
                    BirdSpecies.order_name.is_not(None),
                    or_(BirdSpecies.order_cn.is_(None), BirdSpecies.order_cn == ""),
                )
                .group_by(BirdSpecies.order_name)
                .order_by(BirdSpecies.order_name.asc())
            )
        ).all()

    print()
    print(f"{'目(拉丁)':<22}{'中文名':<14}{'库内共':>6}{'本次更新':>8}{'已有/跳过':>9}")
    print("-" * 62)
    for name, cn, total, updated, skipped in rows_out:
        print(f"{name:<22}{cn:<14}{total:>6}{updated:>8}{skipped:>9}")

    print()
    print(f"本次共更新 {updated_total} 条" + ("(dry-run 已回滚)" if dry_run else ""))

    if not_found:
        print(f"\nCSV 中有 {len(not_found)} 个目在 bird_species 里不存在(已忽略):")
        for n in not_found:
            print(f"  {n}")

    if remain:
        label = "dry-run 回滚后" if dry_run else "更新后"
        print(f"\n{label}仍无中文目名的目 {len(remain)} 个:")
        for n, c in remain:
            print(f"  {n}({c} 种)")
    else:
        print("\n所有已有目名的鸟种都已有中文目名。")


def main() -> None:
    parser = argparse.ArgumentParser(description="回填 bird_species.order_cn")
    parser.add_argument("--csv", required=True, help="CSV 路径,列:order_name,order_cn")
    parser.add_argument("--dry-run", action="store_true", help="只统计,不写库")
    args = parser.parse_args()

    async def _runner() -> None:
        try:
            await run(Path(args.csv), args.dry_run)
        finally:
            await dispose_engine()

    try:
        asyncio.run(_runner())
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()