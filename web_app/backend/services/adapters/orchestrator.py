# -*- coding: utf-8 -*-
"""多模型比较调度：单个模型失败不影响其他模型。"""
from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any


def compare_models(models: dict[str, Any], audio_path: Path,
                   model_names: list[str]) -> list[dict[str, Any]]:
    """依次调用各模型；返回结果列表（失败项带 `error`）。"""
    results: list[dict[str, Any]] = []
    for name in model_names:
        m = models.get(name)
        if m is None:
            results.append({"model": name, "display_name": name,
                            "ok": False, "error": "未知模型"})
            continue
        if not getattr(m, "loaded", False):
            results.append({"model": name, "display_name": getattr(m, "display_name", name),
                            "ok": False,
                            "error": getattr(m, "load_error", None) or "模型未加载"})
            continue
        t0 = perf_counter()
        try:
            r = m.predict(audio_path)
            r["inference_ms"] = round((perf_counter() - t0) * 1000, 1)
            r["ok"] = True
            results.append(r)
        except Exception as e:  # noqa: BLE001
            results.append({"model": name,
                            "display_name": getattr(m, "display_name", name),
                            "family": getattr(m, "family", ""),
                            "ok": False,
                            "error": f"{type(e).__name__}: {e}",
                            "inference_ms": round((perf_counter() - t0) * 1000, 1)})
    return results


def compare_status(results: list[dict[str, Any]]) -> str:
    """all_ok / partial / all_failed。"""
    if not results:
        return "all_failed"
    ok = sum(1 for r in results if r.get("ok"))
    if ok == len(results):
        return "all_ok"
    return "partial" if ok > 0 else "all_failed"
