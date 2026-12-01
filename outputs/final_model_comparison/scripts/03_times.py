# -*- coding: utf-8 -*-
"""确认训练时长字段：Perch/Fusion history 结构 + FA2 训练日志。"""
import json
from pathlib import Path

R = Path(r"D:\Projects\MambaBird")
RCP = R / "outputs/v6_perch_fusion/replication"


def main():
    h = json.loads((RCP / "history_perch_mlp_seed42.json").read_text(encoding="utf-8"))
    print("history[0] =", json.dumps(h[0], ensure_ascii=False))
    print("history[-1] =", json.dumps(h[-1], ensure_ascii=False))
    print("keys:", list(h[0].keys()))
    # 汇总 epoch 时间
    tot = sum(x.get("epoch_time_s", x.get("time_s", 0)) for x in h)
    print(f"  若字段为 epoch_time_s，总计 {tot:.1f}s")

    print("\n=== FA2 训练日志中的耗时 ===")
    for p in (R / "outputs/v5_fa2/final_archive").rglob("*.log"):
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for line in txt.splitlines():
            if "训练耗时" in line or "训练完成" in line:
                print(f"  {p.name}: {line.strip()[:120]}")
    for p in (R / "outputs/v6_fa2_randomcrop/logs").glob("*.log"):
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for line in txt.splitlines():
            if "训练耗时" in line:
                print(f"  {p.name}: {line.strip()[:120]}")


if __name__ == "__main__":
    main()
