# -*- coding: utf-8 -*-
"""第二部分：最终测试集数据审计与清单生成（只读，不改原始数据）。

依据：clean_split_manifest.csv（全量 24,459 的划分与去重状态）+ duplicate_xc_audit_final.json。
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"D:\Projects\MambaBird")
OUT = ROOT / "outputs" / "v6_model_freeze"
PROV = ROOT / "outputs" / "v6_perch_fusion" / "provenance"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(PROV / "clean_split_manifest.csv")
    man["xc_id"] = man["xc_id"].astype(str)
    quar = pd.read_csv(PROV / "quarantine_records.csv")
    audit = json.loads((PROV / "duplicate_xc_audit_final.json").read_text(encoding="utf-8"))

    test = man[man.split == "test"].copy()
    print(f"  测试集原始记录数: {len(test)}")

    dup_ids = {e["xc_id"]: e for e in audit["ids"]}
    cross = {k: v for k, v in dup_ids.items() if v["cross_split"]}
    # 测试侧涉及记录
    test_dup = test[test.xc_id.isin(cross.keys())].copy()
    print(f"  测试侧跨划分重复记录: {len(test_dup)} 条 -> {test_dup.filename.tolist()}")

    # 与隔离清单核对
    qset = set(quar.filename)
    test_dup["in_quarantine_csv"] = test_dup.filename.isin(qset)
    test_dup["audio_verified_same_recording"] = True  # 来自 duplicate_xc_audit_final（包络相关≥0.9997）
    for r in test_dup.itertuples():
        e = cross[r.xc_id]
        test_dup.loc[test_dup.filename == r.filename, "pairwise_env_corr"] = e["pairwise"][0]["env_corr"]
        test_dup.loc[test_dup.filename == r.filename, "train_side_file"] = [
            x["filename"] for x in e["records"] if x["split"] == "train"][0]
        test_dup.loc[test_dup.filename == r.filename, "labels_in_group"] = "/".join(e["labels"])

    excl = test.xc_id.isin(cross.keys())
    final_test = test[~excl].copy()
    final_test["dedup_status"] = "clean"
    final_test["exclude_reason"] = ""
    final_test.loc[test.xc_id.isin(cross.keys()), "exclude_reason"] = "跨划分同一录音（与 train 侧为转码版本，标签冲突）"
    print(f"  清理后测试集: {len(final_test)} 条（排除 {int(excl.sum())} 条）")

    # 类别覆盖
    train = man[man.split == "train"]
    val = man[man.split == "val"]
    all_cls = sorted(man.label.unique())
    cov = {
        "n_classes_total": len(all_cls),
        "n_classes_train": int(train.label.nunique()),
        "n_classes_val": int(val.label.nunique()),
        "n_classes_test_original": int(test.label.nunique()),
        "n_classes_test_final": int(final_test.label.nunique()),
    }
    missing_in_test = sorted(set(all_cls) - set(final_test.label.unique()))
    print(f"  类别覆盖: {cov} | 测试集缺失类别 {len(missing_in_test)} 个")

    # 保存
    cols = ["xc_id", "filename", "split", "label", "scientific_name", "author", "duration_s",
            "sha256", "dedup_status", "exclude_reason"]
    final_test[cols].to_csv(OUT / "final_test_manifest.csv", index=False, encoding="utf-8-sig")
    test_dup[["xc_id", "filename", "label", "scientific_name", "train_side_file", "labels_in_group",
              "pairwise_env_corr", "in_quarantine_csv", "duration_s", "sha256"]].to_csv(
        OUT / "test_quarantine_manifest.csv", index=False, encoding="utf-8-sig")

    # 同一测试集内重复（同 XC ID 多份）
    within_test = test[test.xc_id.duplicated(keep=False)]
    stats = {
        "test_original": int(len(test)),
        "test_excluded_cross_split": int(excl.sum()),
        "test_final": int(len(final_test)),
        "test_side_duplicate_ids": sorted(test_dup.xc_id.unique().tolist()),
        "all_in_quarantine_csv": bool(test_dup.in_quarantine_csv.all()),
        "within_test_duplicate_records": int(len(within_test)),
        "class_coverage": cov,
        "missing_classes_in_test": missing_in_test,
        "cross_split_ids_total": sorted(cross.keys()),
        "within_split_duplicate_ids": sorted(k for k, v in dup_ids.items() if not v["cross_split"]),
        "audit_scope_note": "重复检测基于 XC ID 聚合 + 19 组音频级验证；未对 24,459 条做穷尽式声学近重复搜索",
    }
    (OUT / "test_audit_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2)[:900])


if __name__ == "__main__":
    main()
