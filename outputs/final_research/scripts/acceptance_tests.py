# -*- coding: utf-8 -*-
"""V1.0 系统功能验收：真实 HTTP 测试（上传/预处理/五模型/比较/分段/权限/异常/长音频/协议一致性）。"""
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

BASE = "http://127.0.0.1:8010"
R = Path(r"D:\Projects\MambaBird")
AUD = R / "outputs/final_research/test_audio"
WABAD = R / "outputs/external_validation/wabad_pilot_3sites/DONG/Recordings/DONG_20210303_063000.wav"
OUT = R / "outputs/final_research"
RES = {}


def req(method, path, data=None, token=None, form=None):
    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    body = None
    if form is not None:
        b = "----acc"
        parts = []
        for k, v in form.items():
            if isinstance(v, tuple):
                fn, content = v
                parts.append(f"--{b}\r\nContent-Disposition: form-data; name=\"{k}\"; filename=\"{fn}\"\r\n"
                             f"Content-Type: application/octet-stream\r\n\r\n".encode() + content + b"\r\n")
            else:
                parts.append(f"--{b}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode())
        body = b"".join(parts) + f"--{b}--\r\n".encode()
        headers["Content-Type"] = f"multipart/form-data; boundary={b}"
    elif data is not None:
        body = json.dumps(data).encode()
        headers["Content-Type"] = "application/json"
    r = urllib.request.Request(BASE + path, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(r, timeout=600) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read())
        except Exception:
            return e.code, {"detail": "non-json"}


def upload(path, name, token, **fields):
    return req("POST", "/api/recognition/predict", token=token,
               form={"file": (name, path.read_bytes()), **fields})


def main():
    # T1 登录 / 注册
    s, d = req("POST", "/api/auth/login", {"username": "admin", "password": "admin123456"})
    at = d["access_token"]
    s_reg, _ = req("POST", "/api/auth/register", {"username": "accept_user", "password": "Accept#2026"})
    s_u, du = req("POST", "/api/auth/login", {"username": "accept_user", "password": "Accept#2026"})
    ut = du["access_token"]
    RES["T1_auth"] = {"admin_login": s, "user_register": s_reg, "user_login": s_u,
                      "admin_role": d["user"]["role"], "user_role": du["user"]["role"]}

    # T2 模型列表
    s, d = req("GET", "/api/system/models")
    RES["T2_models"] = {"status": s, "n": len(d["models"]), "default": d["default_model"],
                        "ids": [m["name"] for m in d["models"]],
                        "loaded": all(m["loaded"] for m in d["models"])}

    # T3 WAV 单模型
    t = time.time()
    s, d = upload(AUD / "sample_20s.mp3", "sample_20s.mp3", ut, model_name="v6_fa2_randomcrop")
    r = d["results"][0]
    RES["T3_mp3_single"] = {"status": s, "windows": r["num_windows"], "top1": r["top5"][0]["label"],
                            "saved": d.get("saved"), "ms": d.get("inference_ms"),
                            "wall_ms": round((time.time() - t) * 1000, 1)}

    # T4 各格式
    fmt = {}
    for f in ("sample_20s.flac", "sample_20s.mp3"):
        s, d = upload(AUD / f, f, ut, model_name="v6_fa2_randomcrop")
        fmt[f] = {"status": s, "windows": d.get("results", [{}])[0].get("num_windows"),
                  "format": d.get("info", {}).get("audio_format")}
    s, d = upload(R / "data_raw/birdclef2024/unlabeled_soundscapes/1000170626.ogg", "1000170626.ogg", ut,
                  model_name="v6_fa2_randomcrop")
    fmt["ogg"] = {"status": s, "windows": d.get("results", [{}])[0].get("num_windows"),
                  "format": d.get("info", {}).get("audio_format"),
                  "sample_rate": d.get("info", {}).get("sample_rate")}
    RES["T4_formats"] = fmt

    # T5 预处理：60 s / 48 kHz 源 → 重采样 32 kHz、23 窗
    s5, d5 = upload(WABAD, WABAD.name, ut, model_name="v6_fa2_randomcrop")
    RES["T5_preprocess"] = {"duration": d5.get("info", {}).get("duration"),
                            "src_sr": d5.get("info", {}).get("sample_rate"),
                            "windows": d5.get("results", [{}])[0].get("num_windows"),
                            "expect_windows": 23, "expect_sr": 48000}

    # T6 五模型单模型
    five = {}
    for m in ("v5_m0_specaug", "v5_fa2_lnrf", "v6_fa2_randomcrop", "perch_mlp_s42", "perch_fusion_s42"):
        t = time.time()
        s, d = upload(AUD / "sample_20s.wav", "sample_20s.wav", ut, model_name=m)
        r = d["results"][0] if d.get("results") else {}
        five[m] = {"status": s, "windows": r.get("num_windows"), "top1": (r.get("top5") or [{}])[0].get("label"),
                   "probs_len": len(r.get("probs") or []), "device": r.get("device"),
                   "ms": r.get("inference_ms"), "wall_ms": round((time.time() - t) * 1000, 1)}
    RES["T6_five_models"] = five

    # T7 多模型比较
    cmp = {}
    for label, names in (("2", "v6_fa2_randomcrop,perch_mlp_s42"),
                         ("3", "v5_fa2_lnrf,perch_mlp_s42,perch_fusion_s42"),
                         ("5", "v5_m0_specaug,v5_fa2_lnrf,v6_fa2_randomcrop,perch_mlp_s42,perch_fusion_s42")):
        s, d = upload(AUD / "sample_20s.wav", "sample_20s.wav", ut, models=names)
        rs = d.get("results") or []
        cmp[label] = {"status": s, "n": len(rs), "saved": d.get("saved"),
                      "windows_ok": all(r.get("num_windows") == 7 for r in rs if not r.get("error")),
                      "same_times": len({tuple(round(w["start"], 2) for w in r.get("windows", []))
                                         for r in rs if not r.get("error")}) <= 1}
    RES["T7_compare"] = cmp

    # T8 协议一致性：整段聚合概率 = 窗口均值；逐窗 Top-1 对齐
    z = np.load(R / "outputs/external_validation/wabad_temporal_stability_v1/unified_window_predictions.npz",
                allow_pickle=True)
    rec = WABAD.name
    mask = np.array([Path(str(x)).name == rec for x in z["recording_id"]])
    starts = z["window_start"][mask]
    order = np.argsort(starts)
    label_map = json.loads((R / "outputs/v6_perch_fusion/features/label_map.json").read_text(encoding="utf-8"))
    s, d = upload(WABAD, rec, ut,
                  models="v5_m0_specaug,v5_fa2_lnrf,v6_fa2_randomcrop,perch_mlp_s42,perch_fusion_s42")
    proto = {}
    for r in d.get("results", []):
        m = r["model"]
        if m not in ("v5_m0_specaug", "v5_fa2_lnrf", "v6_fa2_randomcrop", "perch_mlp_s42", "perch_fusion_s42"):
            continue
        frozen = z[m][mask][order].astype(np.float32)
        probs = np.array(r.get("probs") or [], dtype=np.float32)
        svc_tops = [w["top5"][0]["label"] for w in r["windows"]]
        frz_tops = [label_map[int(i)] for i in frozen.argmax(1)]
        agree = sum(1 for a, b in zip(svc_tops, frz_tops) if a == b)
        proto[m] = {"n_windows": r["num_windows"],
                    "aggregate_max_abs_diff": round(float(np.abs(probs - frozen.mean(0)).max()), 6),
                    "per_window_top1_agree": f"{agree}/{len(frz_tops)}",
                    "starts_match": bool(np.allclose([w["start"] for w in r["windows"]], starts[order], atol=1e-3))}
    RES["T8_protocol_vs_frozen"] = proto

    # T9 Fusion 分支
    fus = next((r for r in d.get("results", []) if r["model"] == "perch_fusion_s42"), {})
    RES["T9_fusion_branch"] = {"branch": fus.get("fusion_branch"),
                               "expected_a42_sha": "aabcbd0bde930e6654d5af0972220e0bfbbfb936977b3d6234e470389638b9ee"}

    # T10 长音频 180 s
    t = time.time()
    s, d = upload(AUD / "long_180s.wav", "long_180s.wav", ut, model_name="v6_fa2_randomcrop")
    r = d["results"][0]
    RES["T10_long_audio"] = {"status": s, "windows": r["num_windows"], "expect": 71,
                             "wall_ms": round((time.time() - t) * 1000, 1),
                             "top1": r["top5"][0]["label"]}

    # T11 确定性（B42 两次）
    s1, d1 = upload(AUD / "sample_20s.wav", "sample_20s.wav", ut, model_name="v6_fa2_randomcrop")
    s2, d2 = upload(AUD / "sample_20s.wav", "sample_20s.wav", ut, model_name="v6_fa2_randomcrop")
    p1 = np.array(d1["results"][0]["probs"]); p2 = np.array(d2["results"][0]["probs"])
    RES["T11_determinism"] = {"max_abs_diff": float(np.abs(p1 - p2).max()),
                              "same_top1": d1["results"][0]["top5"][0]["label"] == d2["results"][0]["top5"][0]["label"]}

    # T12 历史权限
    s_u, hu = req("GET", "/api/recognition/history?page=1&page_size=1", token=ut)
    s_a, ha = req("GET", "/api/recognition/history?page=1&page_size=1", token=at)
    RES["T12_history"] = {"user": {"status": s_u, "total": hu.get("total")},
                          "admin": {"status": s_a, "total": ha.get("total")},
                          "admin_gte_user": (ha.get("total") or 0) >= (hu.get("total") or 0)}

    # T13 异常处理
    errs = {}
    s, d = upload(AUD / "sample_20s.wav", "bad.txt", ut) if False else (None, None)
    # 伪造文本文件
    bad = OUT / "test_audio" / "bad.txt"
    bad.write_text("not audio", encoding="utf-8")
    s, d = upload(bad, "bad.txt", ut)
    errs["non_audio"] = {"status": s, "detail": (d.get("detail") or "")[:80]}
    s, d = upload(AUD / "sample_20s.wav", "sample_20s.wav", ut, model_name="not_a_model")
    errs["unknown_model"] = {"status": s, "detail": (d.get("detail") or "")[:80]}
    s, d = upload(AUD / "sample_20s.wav", "sample_20s.wav", ut, models="v6_fa2_randomcrop,not_a_model")
    errs["unknown_in_compare"] = {"status": s, "detail": (d.get("detail") or "")[:80]}
    RES["T13_errors"] = errs

    # T14 概率性质
    probs = np.array(d1["results"][0]["probs"])
    RES["T14_prob_properties"] = {"sum": round(float(probs.sum()), 6), "max": round(float(probs.max()), 4),
                                  "n": int(len(probs)), "note": "softmax 排序分数，未校准"}

    RES["env"] = {"backend": BASE, "audio_dir": str(AUD)}
    (OUT / "acceptance_results.json").write_text(json.dumps(RES, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(RES, ensure_ascii=False, indent=2)[:5000])


if __name__ == "__main__":
    main()
