# -*- coding: utf-8 -*-
"""快速指标实现（与 run_raw_pipeline_eval.evaluate 数值等价）+ 一致性校验。"""
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

LABELS = np.arange(182)


def fast_metrics(probs: np.ndarray, y: np.ndarray, present: np.ndarray | None = None, with_auc: bool = True) -> dict:
    if present is None:
        present = np.unique(y)
    pred = probs.argmax(1)
    acc = float((pred == y).mean())
    f1_182 = float(f1_score(y, pred, labels=LABELS, average="macro", zero_division=0))
    f1_174 = float(f1_score(y, pred, labels=present, average="macro", zero_division=0))
    wf1 = float(f1_score(y, pred, labels=present, average="weighted", zero_division=0))
    # AUC：仅 present 类，one-vs-rest macro
    if not with_auc:
        auc = float("nan")
        ce = float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)).mean())
        return {"accuracy": acc, "f1_macro_182": f1_182, "f1_macro_174": f1_174,
                "f1_weighted": wf1, "roc_auc_174": auc, "ce_on_probs": ce}
    try:
        y_bin = np.zeros((len(y), len(present)), dtype=np.int8)
        pos = {c: i for i, c in enumerate(present)}
        for i, c in enumerate(y):
            if c in pos:
                y_bin[i, pos[c]] = 1
        auc = float(roc_auc_score(y_bin, probs[:, present], average="macro", multi_class="ovr"))
    except Exception:
        auc = float("nan")
    ce = float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)).mean())
    return {"accuracy": acc, "f1_macro_182": f1_182, "f1_macro_174": f1_174,
            "f1_weighted": wf1, "roc_auc_174": auc, "ce_on_probs": ce}


if __name__ == "__main__":
    import sys
    from pathlib import Path

    import pandas as pd
    ROOT = Path(r"D:\Projects\MambaBird")
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "scripts" / "v5"))
    import run_raw_pipeline_eval as R

    man = pd.read_csv(ROOT / "outputs/v6_perch_fusion/provenance/clean_split_manifest.csv")
    val = man[(man.split == "val") & (~man.exclude_from_clean_eval)]
    keep = set(val.filename)
    z = np.load(ROOT / "outputs/v5_fa2/eval/predictions.npz", allow_pickle=True)
    files = z["filenames"].astype(str)
    idx = [i for i, f in enumerate(files) if f in keep]
    y = z["labels"].astype(np.int64)[idx]
    p = z["probs_FA2"].astype(np.float32)[:, idx, :].mean(0)
    ref = R.evaluate(p, y, np.unique(y), LABELS)[0]
    fast = fast_metrics(p, y)
    print("  字段一致性（ref vs fast）:")
    for k in fast:
        r = ref.get(k)
        print(f"    {k:16s} {float(r):.8f}  {fast[k]:.8f}  diff={abs(float(r)-fast[k]):.2e}")
