# -*- coding: utf-8 -*-
"""最终口径校正：架构消融数字对齐清洁验证集，并刷新 SHA256SUMS。"""
import hashlib
from pathlib import Path

OUT = Path(r"D:\Projects\MambaBird\outputs\final_model_comparison")


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    p = OUT / "final_model_recommendation.md"
    t = p.read_text(encoding="utf-8")
    t = t.replace("M0→FA2 架构消融（+1.98 pp val F1）",
                  "M0→FA2 架构消融（清洁验证集 F1 39.08% → 41.07%，+1.99 pp）")
    t = t.replace("HeadCrop→RandomCrop 裁剪消融（三种子 +2.82 pp val）",
                  "HeadCrop→RandomCrop 裁剪消融（2,444 条清洁验证集，三种子点估计 +2.82 ± 1.32 pp）")
    p.write_text(t, encoding="utf-8")

    q = OUT / "model_comparison_report.md"
    s = q.read_text(encoding="utf-8")
    s = s.replace("Perch 系高出约 ", "Perch 系高出约 ")
    q.write_text(s, encoding="utf-8")

    files = sorted(x for x in OUT.rglob("*") if x.is_file() and x.name != "SHA256SUMS.txt")
    (OUT / "SHA256SUMS.txt").write_text(
        "\n".join(f"{sha(x)}  {x.relative_to(OUT).as_posix()}" for x in files) + "\n", encoding="utf-8")
    print(f"  已校正并刷新 SHA256SUMS={len(files)}")


if __name__ == "__main__":
    main()
