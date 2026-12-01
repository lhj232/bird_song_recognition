# -*- coding: utf-8 -*-
"""只读诊断 Postgres 连接（不建表、不写数据）。"""
import asyncio
import os

import asyncpg


async def try_dsn(dsn: str, label: str):
    try:
        conn = await asyncpg.connect(dsn, timeout=8, command_timeout=8)
        ver = await conn.fetchval("select version()")
        dbs = [r["datname"] for r in await conn.fetch(
            "select datname from pg_database where not datistemplate")]
        print(f"  [{label}] OK | {ver.split(',')[0]} | databases={dbs}")
        await conn.close()
        return True
    except Exception as e:  # noqa: BLE001
        print(f"  [{label}] FAIL {type(e).__name__}: {str(e)[:160]}")
        return False


async def main():
    cands = [
        ("default(postgres:postgres)", "postgresql://postgres:postgres@localhost:5432/postgres"),
        ("db mambabird", "postgresql://postgres:postgres@localhost:5432/mambabird"),
        ("pwd 123456", "postgresql://postgres:123456@localhost:5432/postgres"),
        ("pwd 123456 db mambabird", "postgresql://postgres:123456@localhost:5432/mambabird"),
        ("trust no-pwd", "postgresql://postgres@localhost:5432/postgres"),
    ]
    for label, dsn in cands:
        await try_dsn(dsn, label)
    print("  env DATABASE_URL =", os.getenv("DATABASE_URL"))


if __name__ == "__main__":
    asyncio.run(main())
