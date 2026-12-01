# -*- coding: utf-8 -*-
"""只读查看数据库表与用户。"""
import asyncio

import asyncpg


async def main():
    c = await asyncpg.connect("postgresql://postgres:123456@localhost:5432/mambabird", timeout=8)
    tabs = [r["tablename"] for r in await c.fetch(
        "select tablename from pg_tables where schemaname='public' order by 1")]
    print("tables:", tabs)
    for t in ("users", "recognition_records", "devices", "bird_species"):
        if t in tabs:
            n = await c.fetchval(f"select count(*) from {t}")
            print(f"  {t}: {n} rows")
    u = await c.fetch("select username, role from users order by id limit 8")
    print("users:", [(r["username"], r["role"]) for r in u])
    await c.close()


asyncio.run(main())
