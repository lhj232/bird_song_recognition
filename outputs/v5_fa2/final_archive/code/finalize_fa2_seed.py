# -*- coding: utf-8 -*-
"""
scripts/v5/finalize_fa2_seed.py

把自动命名的实验目录整理为规范布局，并生成任务要求的文件与校验清单：
  <target>/best.pt, last.pt, config_snapshot.yaml, train_log.csv, metrics.json,
  rng_state.json, branch_diagnostics.csv, SHA256SUMS.txt

用法：
  python scripts\\v5\\finalize_fa2_seed.py --src <自动命名目录> --target outputs/v5_fa2/runs/seed43
  python scripts\\v5\\finalize_fa2_seed.py --target outputs/v5_fa2/runs/seed43 --checksums-only
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=None)
    ap.add_argument("--target", required=True)
    ap.add_argument("--checksums-only", action="store_true")
    a = ap.parse_args()
    tgt = PROJECT_ROOT / a.target

    if not a.checksums_only:
        src = PROJECT_ROOT / a.src
        assert src.exists(), f"源目录不存在: {src}"
        if tgt.exists():
            raise SystemExit(f"目标已存在，拒绝覆盖: {tgt}")
        tgt.mkdir(parents=True, exist_ok=False)
        for item in src.iterdir():
            shutil.move(str(item), str(tgt / item.name))
        # 清理空的自动命名目录
        try:
            src.rmdir()
        except OSError:
            pass
        print(f"已迁移 {src.name} → {tgt}")

        # 任务要求的别名文件
        hist = tgt / "history.csv"
        if hist.exists() and not (tgt / "train_log.csv").exists():
            shutil.copy2(hist, tgt / "train_log.csv")
        diag = tgt / "lnrf_diagnostics.csv"
        if diag.exists() and not (tgt / "branch_diagnostics.csv").exists():
            shutil.copy2(diag, tgt / "branch_diagnostics.csv")

    # 校验清单
    files = sorted(p for p in tgt.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt")
    lines = [f"{sha256(p)}  {p.relative_to(tgt).as_posix()}" for p in files]
    (tgt / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"已写入 {tgt / 'SHA256SUMS.txt'}（{len(files)} 个文件）")
    for ln in lines:
        print("  " + ln)


if __name__ == "__main__":
    main()
