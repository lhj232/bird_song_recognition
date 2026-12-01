# -*- coding: utf-8 -*-
"""检查 topo/quantization/mCAF 命中处的真实性质（实现 vs 注释/配置/遗留）。"""
import re
from pathlib import Path

R = Path(r"D:\Projects\MambaBird")
PAT = {"topo": r"topo_loss|topology_loss|topo_control|topo",
       "quant": r"quantiz|int8",
       "mcaf": r"mcaf"}


def main():
    for name, pat in PAT.items():
        print(f"\n=== {name} ===")
        for p in (R / "mambabird").rglob("*.py"):
            t = p.read_text(encoding="utf-8", errors="ignore")
            if not re.search(pat, t, re.I):
                continue
            for i, line in enumerate(t.splitlines(), 1):
                if re.search(pat, line, re.I):
                    print(f"  {p.relative_to(R)}:{i}: {line.strip()[:120]}")
    # 训练脚本中是否用到
    print("\n=== scripts/v5 中的引用 ===")
    for p in (R / "scripts").rglob("*.py"):
        t = p.read_text(encoding="utf-8", errors="ignore")
        for kw in ("topo_control", "distill", "quantiz", "mcaf"):
            if re.search(kw, t, re.I):
                for i, line in enumerate(t.splitlines(), 1):
                    if re.search(kw, line, re.I):
                        print(f"  {p.relative_to(R)}:{i}: {line.strip()[:110]}")
                break


if __name__ == "__main__":
    main()
