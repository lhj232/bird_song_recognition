# -*- coding: utf-8 -*-
"""修正最终测试报告：以点估计为主，bootstrap 只提供 CI；并刷新 SHA256SUMS。"""
import hashlib
import json
from pathlib import Path

OUT = Path(r"D:\Projects\MambaBird\outputs\final_test\fa2_randomcrop")


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    met = json.loads((OUT / "test_metrics.json").read_text(encoding="utf-8"))
    d = json.loads((OUT / "test_deltas.json").read_text(encoding="utf-8"))

    def f1(k):
        return met["models"][k]["five_window"]["f1_macro_182"]

    pt42 = (f1("B42") - f1("A42")) * 100
    pt43 = (f1("B43") - f1("A42")) * 100
    pt44 = (f1("B44") - f1("A42")) * 100
    ptens = (d["ensemble3"]["f1_macro_182"] - f1("A42")) * 100
    b = d["deltas"]["B42_minus_A42"]
    lo, hi = f"{b['lo']:+.2f}", f"{b['hi']:+.2f}"

    p = OUT / "final_test_report.md"
    t = p.read_text(encoding="utf-8")
    i = t.index("**核心：测试集上随机裁剪")
    j = t.index("## 1. 执行信息")
    new = ("**核心：测试集上随机裁剪相对头部裁剪的优势明显小于验证集** —— "
           f"B42−A42 点估计 **{pt42:+.2f} pp**（录音级 Bootstrap 95%CI [{lo}, {hi}]，**CI 跨 0**），"
           "而验证集点估计为 +3.54 pp。\n\n")
    t = t[:i] + new + t[j:]

    t = t.replace("| 对比 | ΔF1(182) | 95%CI | P(B>A) |",
                  "| 对比 | ΔF1 点估计 | Bootstrap 均值 | 95%CI | P(B>A) |")
    t = t.replace("|---|---:|---|---:|", "|---|---:|---:|---|---:|")
    t = t.replace("| B42 − A42 | +0.74 pp |", f"| B42 − A42 | **{pt42:+.2f} pp** | +0.74 pp |")
    t = t.replace("| B43 − A42 | ", f"| B43 − A42 | {pt43:+.2f} pp | ")
    t = t.replace("| B44 − A42 | ", f"| B44 − A42 | {pt44:+.2f} pp | ")
    t = t.replace("| B 三模型集成 − A42 | ", f"| B 三模型集成 − A42 | **{ptens:+.2f} pp** | ")
    t = t.replace("Bootstrap 95%CI [-1.32, +2.92]；", f"Bootstrap 95%CI [{lo}, {hi}]，**CI 跨 0**；")
    t = t.replace("3. **该结果只用于报告，不得据此调参或重新选模**；",
                  "3. 注意 Bootstrap 均值（+0.74 pp）与点估计不同，正文一律以点估计为准；\n"
                  "4. **该结果只用于报告，不得据此调参或重新选模**；")
    t = t.replace("4. 若需最终部署决策", "5. 若需最终部署决策")
    p.write_text(t, encoding="utf-8")

    files = sorted(q for q in OUT.rglob("*") if q.is_file() and q.name != "SHA256SUMS.txt")
    (OUT / "SHA256SUMS.txt").write_text(
        "\n".join(f"{sha(q)}  {q.relative_to(OUT).as_posix()}" for q in files) + "\n", encoding="utf-8")
    print(f"  点估计: B42{pt42:+.2f} B43{pt43:+.2f} B44{pt44:+.2f} 集成{ptens:+.2f} | SHA256SUMS={len(files)}")


if __name__ == "__main__":
    main()
