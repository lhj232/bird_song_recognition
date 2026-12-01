# -*- coding: utf-8 -*-
"""读取 run_summary.json / train.log 中的训练时长与显存，统一记录。"""
import json
from pathlib import Path

R = Path(r"D:\Projects\MambaBird")
OUT = R / "outputs" / "final_model_comparison"

RUNS = {
    "A42": R / "outputs/v5_fa2/runs/V5_FA2_LNRF_seed42_m0lnrf_s42_20261123_163105",
    "A43": R / "outputs/v5_fa2/runs/seed43",
    "A44": R / "outputs/v5_fa2/runs/seed44",
    "B42": R / "outputs/v6_fa2_randomcrop/runs/V5_FA2_RANDCROP_m0lnrf_s42_20261124_204936",
    "B43": R / "outputs/v6_fa2_randomcrop/runs/V5_FA2_RANDCROP_m0lnrf_s43_20261124_210631",
    "B44": R / "outputs/v6_fa2_randomcrop/runs/V5_FA2_RANDCROP_m0lnrf_s44_20261124_212456",
}


def main():
    rec = {}
    for k, d in RUNS.items():
        item = {"dir": str(d.relative_to(R)), "exists": d.is_dir()}
        for f in ("run_summary.json", "metrics.json", "split_record.json"):
            p = d / f
            if p.is_file():
                try:
                    item[f] = json.loads(p.read_text(encoding="utf-8"))
                except Exception as e:  # noqa: BLE001
                    item[f] = f"读取失败: {e}"
        log = d / "train.log"
        if log.is_file():
            txt = log.read_text(encoding="utf-8", errors="ignore")
            for line in txt.splitlines():
                if "训练耗时" in line or "best epoch" in line and "val" in line:
                    item.setdefault("log_lines", []).append(line.strip()[:160])
        rec[k] = item
        print(f"{k}: exists={item['exists']} files={[x for x in item if x.endswith('.json')]}")
        rs = item.get("run_summary.json")
        if isinstance(rs, dict):
            print("   run_summary keys:", list(rs.keys()))
            print("  ", {kk: rs[kk] for kk in list(rs)[:8] if not isinstance(rs[kk], (list, dict))})
        for l in item.get("log_lines", [])[:3]:
            print("   log:", l)
    (OUT / "train_record.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
