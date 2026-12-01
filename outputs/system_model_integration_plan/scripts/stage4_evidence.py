# -*- coding: utf-8 -*-
"""收集阶段4 报告所需证据：权重 SHA 对比、数据库结构与数据量。"""
import asyncio
import hashlib
import json
from pathlib import Path

import asyncpg

R = Path(r"D:\Projects\MambaBird")
OUT = R / "outputs" / "system_model_integration_plan"

WEIGHTS = {
    "FA2-A42": R / "outputs/v5_fa2/runs/V5_FA2_LNRF_seed42_m0lnrf_s42_20261123_163105/checkpoints/best.pt",
    "FA2-B42": R / "outputs/v6_fa2_randomcrop/runs/V5_FA2_RANDCROP_m0lnrf_s42_20261124_204936/checkpoints/best.pt",
    "M0": R / "outputs/v5_raw_pipeline_ab/runs/v5_182cls_m0-specaug-headraw_s42_20261123_135156/checkpoints/best.pt",
    "perch_mlp_s42": R / "outputs/v6_perch_fusion/replication/perch_mlp_seed42.pt",
    "perch_fusion_s42": R / "outputs/v6_perch_fusion/replication/perch_fusion_seed42.pt",
    "perch_onnx": R / "outputs/v6_perch_fusion/third_party/perch_v2_embedding_only.onnx",
}


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


async def main():
    freeze = json.loads((R / "outputs/external_validation/wabad_final_report_v2/experiment_freeze_artifacts.csv")
                        .read_text(encoding="utf-8").splitlines()[1:]) if False else None
    rows = []
    for name, p in WEIGHTS.items():
        rows.append({"artifact": name, "sha256": sha(p), "size_mb": round(p.stat().st_size / 1024 / 1024, 2)})

    conn = await asyncpg.connect("postgresql://postgres:123456@localhost:5432/mambabird", timeout=8)
    tables = [r["tablename"] for r in await conn.fetch(
        "select tablename from pg_tables where schemaname='public' order by 1")]
    counts = {}
    for t in tables:
        counts[t] = await conn.fetchval(f"select count(*) from {t}")
    cols = [dict(r) for r in await conn.fetch(
        "select table_name, count(*) as n from information_schema.columns "
        "where table_schema='public' group by table_name order by table_name")]
    await conn.close()

    data = {"weights": rows, "tables": tables, "row_counts": counts,
            "column_counts": {c["table_name"]: int(c["n"]) for c in cols},
            "models_py_mtime": str((R / "web_app/backend/models.py").stat().st_mtime)}
    (OUT / "stage4_immutability.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"weights": rows, "tables": tables, "row_counts": counts}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
