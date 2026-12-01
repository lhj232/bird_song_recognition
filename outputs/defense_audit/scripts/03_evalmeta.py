# -*- coding: utf-8 -*-
"""只读探查 3：评估脚本的数据来源、验证集规模、paired 文件、metrics 元数据。"""
import csv
import json
from pathlib import Path

ROOT = Path(r"D:\Projects\MambaBird")
FA2 = ROOT / "outputs" / "v5_fa2"


def main():
    print("=== 1. metrics.json 顶层元数据 ===")
    for d in ("eval", "eval_seed43", "eval_seed44"):
        j = json.loads((FA2 / d / "metrics.json").read_text(encoding="utf-8"))
        ck = j.get("checkpoints", {})
        brief = {}
        for k, v in ck.items():
            if isinstance(v, dict):
                brief[k] = {kk: v[kk] for kk in list(v)[:3]}
            else:
                brief[k] = str(v)[:80]
        print(f"  {d}: n_val={j.get('n_val')} n_windows={j.get('n_windows')} ckpts={brief}")
        print(f"      window_policy={j.get('window_policy')}")

    print("\n=== 2. per_recording_paired.csv 行数与列 ===")
    for d in ("eval", "eval_seed43", "eval_seed44"):
        p = FA2 / d / "per_recording_paired.csv"
        rows = list(csv.DictReader(open(p, encoding="utf-8")))
        cols = list(rows[0].keys())
        print(f"  {d}: {len(rows)} 行 | 列={cols[:12]}")
        # 头部窗口与平均是否齐备
        print(f"      样本: {json.dumps({k: rows[0][k] for k in cols[:8]}, ensure_ascii=False)}")

    print("\n=== 3. per_window_metrics.csv ===")
    for d in ("eval", "eval_seed43", "eval_seed44"):
        p = FA2 / d / "per_window_metrics.csv"
        rows = list(csv.DictReader(open(p, encoding="utf-8")))
        print(f"  {d}: {len(rows)} 行 | 列={list(rows[0].keys())}")
        for r in rows[:6]:
            print(f"      {json.dumps(r, ensure_ascii=False)}")

    print("\n=== 4. 评估脚本的数据来源 ===")
    for p in (ROOT / "scripts" / "v5" / "run_fa2_eval.py", ROOT / "scripts" / "v5" / "run_fa2_eval_seed.py"):
        if p.is_file():
            t = p.read_text(encoding="utf-8")
            print(f"  --- {p.name} ---")
            for line in t.splitlines():
                if any(k in line for k in ("split", "val", "test", "n_val", "metadata", "n_windows", "start_")):
                    s = line.strip()
                    if s.startswith("#") or len(s) > 150:
                        continue
                    print("    " + s)


if __name__ == "__main__":
    main()
