# -*- coding: utf-8 -*-
"""阶段4：修改前备份（保留相对路径）并记录 SHA-256。"""
import hashlib
import json
from pathlib import Path

R = Path(r"D:\Projects\MambaBird")
SRC = R / "web_app" / "frontend" / "src"
DST = R / "outputs" / "system_model_integration_plan" / "backups_stage4"
DST.mkdir(parents=True, exist_ok=True)

FILES = [
    "views/Recognize.vue",
    "views/About.vue",
    "views/CompareView.vue",
    "views/ModelIntro.vue",
    "views/ExternalValidation.vue",
    "routers/index.ts",
    "layouts/MainLayout.vue",
    "api/index.ts",
    "components/RecognitionTimeline.vue",
    "components/AnalysisCharts.vue",
    "components/SpectrumViewer.vue",
]


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    rows = []
    for rel in FILES:
        src = SRC / rel
        if not src.is_file():
            print("  MISSING", rel)
            continue
        dst = DST / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        data = src.read_bytes()
        dst.write_bytes(data)
        rows.append({"path": f"web_app/frontend/src/{rel}", "sha256": hashlib.sha256(data).hexdigest(),
                     "bytes": len(data), "backup": str(dst.relative_to(R))})
        print(f"  {rel:44s} {len(data):7d} B  {rows[-1]['sha256'][:16]}")
    (DST / "backup_manifest.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [f"{r['sha256']}  {r['path']}" for r in rows]
    (DST / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  -> {len(rows)} files backed up to backups_stage4")


if __name__ == "__main__":
    main()
