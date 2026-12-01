# -*- coding: utf-8 -*-
"""阶段2 综合测试：五路线加载/推理、ONNX 复用、Fusion 分支、懒加载、比较、失败隔离、兼容性、性能。"""
import json
import sys
import time
from pathlib import Path

R = Path(r"D:\Projects\MambaBird")
sys.path.insert(0, str(R / "web_app"))
sys.path.insert(0, str(R))
OUT = R / "outputs" / "system_model_integration_plan"
AUDIO = R / "data_raw" / "birdclef2024" / "unlabeled_soundscapes" / "1000170626.ogg"
results = {}


def rec(k, v):
    results[k] = v
    print(f"  {k}: {json.dumps(v, ensure_ascii=False)[:300]}")


def main():
    import torch
    from backend.services.adapters import onnx_session
    from backend.services.model_service import model_service

    print("audio:", AUDIO.name, AUDIO.is_file())
    t0 = time.time()
    model_service.load_all()
    rec("T1_load_all_seconds", round(time.time() - t0, 2))
    info = model_service.get_model_info()
    rows = []
    for m in info["models"]:
        rows.append({"name": m["name"], "loaded": m["loaded"], "weights_loaded": m["weights_loaded"],
                     "lazy": m["lazy"], "family": m["family"], "device": m["device"],
                     "n_params": m["n_params"], "size_mb": m["size_mb"], "error": m["load_error"]})
    rec("T1_models", rows)
    assert len(rows) == 5 and all(r["loaded"] for r in rows), "五模型未全部注册成功"

    # T2 五路线单模型推理
    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
    t2 = {}
    for name in ("v5_m0_specaug", "v5_fa2_lnrf", "v6_fa2_randomcrop", "perch_mlp_s42", "perch_fusion_s42"):
        t = time.time()
        r = model_service.predict(AUDIO, name)
        dt = (time.time() - t) * 1000
        t2[name] = {"ok": True, "num_windows": r["num_windows"], "top1": r["top5"][0]["label"],
                    "top1_conf": round(r["top5"][0]["confidence"], 4),
                    "probs_len": len(r["probs"]), "probs_sum": round(sum(r["probs"]), 4),
                    "inference_ms": r.get("inference_ms"), "wall_ms": round(dt, 1),
                    "family": r["family"], "device": r["device"],
                    "weights_loaded": r["weights_loaded"]}
    rec("T2_single_inference", t2)
    import soundfile as _sf
    _info = _sf.info(str(AUDIO))
    _win, _hop = 160000, 80000
    if _info.frames <= _win:
        _exp = 1
    else:
        _starts = list(range(0, _info.frames - _win + 1, _hop))
        if _starts[-1] != _info.frames - _win:
            _starts.append(_info.frames - _win)
        _exp = len(_starts)
    for k, v in t2.items():
        assert v["num_windows"] == _exp, f"{k} 窗口数异常 {v['num_windows']} != {_exp}"
        assert v["probs_len"] == 182 and abs(v["probs_sum"] - 1.0) < 0.01, f"{k} 概率异常"

    # T3 ONNX Session 复用
    perch = model_service.models["perch_mlp_s42"]._adapter
    fusion = model_service.models["perch_fusion_s42"]._adapter
    sess_before = onnx_session.session_create_count(perch.onnx_path)
    model_service.predict(AUDIO, "perch_mlp_s42")
    model_service.predict(AUDIO, "perch_fusion_s42")
    sess_after = onnx_session.session_create_count(perch.onnx_path)
    rec("T3_onnx_reuse", {"creates_before": sess_before, "creates_after": sess_after,
                          "same_session_object": perch._sess is fusion._sess,
                          "cache_size": onnx_session.cache_size()})
    assert sess_before == sess_after == 1 and perch._sess is fusion._sess

    # T4 Fusion A42 分支 SHA
    import hashlib
    a42 = R / "outputs/v5_fa2/runs/V5_FA2_LNRF_seed42_m0lnrf_s42_20261123_163105/checkpoints/best.pt"
    sha_a42 = hashlib.sha256(a42.read_bytes()).hexdigest()
    rec("T4_fusion_mamba_sha", {"adapter_sha": fusion.mamba_sha256_actual[:16],
                                "file_sha": sha_a42[:16],
                                "match": fusion.mamba_sha256_actual == sha_a42,
                                "is_A42_not_B42": fusion.mamba_sha256_actual != hashlib.sha256(
                                    (R / "outputs/v6_fa2_randomcrop/runs/V5_FA2_RANDCROP_m0lnrf_s42_20261124_204936/checkpoints/best.pt").read_bytes()).hexdigest()})
    assert fusion.mamba_sha256_actual == sha_a42

    # T5 Fusion 双分支完整性：移除 Perch 分支必须报错
    saved = fusion._sess
    fusion._sess = None
    err = ""
    try:
        fusion.predict(AUDIO)
    except Exception as e:  # noqa: BLE001
        err = f"{type(e).__name__}: {str(e)[:80]}"
    finally:
        fusion._sess = saved
    rec("T5_fusion_requires_both_branches", {"error_when_perch_missing": err, "raised": bool(err)})
    assert err

    # T6 懒加载复用：两次连续请求
    before = {"weights_loaded": perch.weights_loaded, "head_id": id(perch._head)}
    t = time.time(); model_service.predict(AUDIO, "perch_mlp_s42"); t_a = (time.time() - t) * 1000
    t = time.time(); model_service.predict(AUDIO, "perch_mlp_s42"); t_b = (time.time() - t) * 1000
    after = {"weights_loaded": perch.weights_loaded, "head_id": id(perch._head)}
    rec("T6_lazy_reuse", {"before": before, "after": after, "same_head": before["head_id"] == after["head_id"],
                          "first_ms": round(t_a, 1), "second_ms": round(t_b, 1)})
    assert before["head_id"] == after["head_id"]

    # T7 多模型比较
    names = ["v5_m0_specaug", "v5_fa2_lnrf", "v6_fa2_randomcrop", "perch_mlp_s42", "perch_fusion_s42"]
    t = time.time()
    res = model_service.predict_compare(AUDIO, names)
    cmp_ms = (time.time() - t) * 1000
    from backend.services.adapters.orchestrator import compare_status
    rec("T7_compare", {"n": len(res), "status": compare_status(res), "wall_ms": round(cmp_ms, 1),
                       "items": [{"model": r["model"], "ok": r.get("ok"), "top1": r.get("top5", [{}])[0].get("label"),
                                  "ms": r.get("inference_ms")} for r in res]})
    assert compare_status(res) == "all_ok"

    # T8 失败隔离：让一个模型的 predict 抛错
    victim = model_service.models["perch_mlp_s42"]._adapter
    orig = victim.predict
    victim.predict = lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("injected failure"))
    try:
        res2 = model_service.predict_compare(AUDIO, names)
        st2 = compare_status(res2)
    finally:
        victim.predict = orig
    rec("T8_failure_isolation", {"status": st2,
                                 "ok_count": sum(1 for r in res2 if r.get("ok")),
                                 "failed": [r["model"] for r in res2 if not r.get("ok")]})
    assert st2 == "partial" and sum(1 for r in res2 if r.get("ok")) == 4

    # T9 旧接口兼容
    r_old = model_service.predict(AUDIO, "v5_fa2_lnrf")
    old_keys = {"model", "display_name", "top5", "windows", "num_windows", "is_long_audio"}
    rec("T9_backward_compat", {"has_old_keys": old_keys.issubset(set(r_old)),
                               "extra_keys": sorted(set(r_old) - old_keys),
                               "info_fields": sorted(model_service.get_model_info()["models"][0].keys())})
    assert old_keys.issubset(set(r_old))

    # T10 端到端（60 s 全音频）+ 性能
    if torch.cuda.is_available():
        peak = torch.cuda.max_memory_allocated() / 1024 / 1024
    else:
        peak = None
    rec("T10_performance", {"full_audio_seconds": round(
        (R / "data_raw/birdclef2024/unlabeled_soundscapes/1000170626.ogg").stat().st_size, 0),
        "compare_all_5_wall_ms": round(cmp_ms, 1),
        "gpu_peak_mb": round(peak, 1) if peak else None,
        "cold_load_seconds": results["T1_load_all_seconds"]})
    (OUT / "stage2_test_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nALL TESTS PASSED")


if __name__ == "__main__":
    main()
