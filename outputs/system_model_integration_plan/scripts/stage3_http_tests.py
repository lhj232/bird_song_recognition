# -*- coding: utf-8 -*-
"""阶段3 HTTP 联调测试：模型接口、识别、比较、权限、历史、WABAD 一致性。"""
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:8010"
AUDIO = Path(r"D:\Projects\MambaBird\outputs\system_model_integration_plan\tmp\supp_20s.wav")
OUT = Path(r"D:\Projects\MambaBird\outputs\system_model_integration_plan")
RES = {}


def req(method, path, data=None, token=None, form=None):
    url = BASE + path
    headers = {}
    body = None
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if form is not None:
        boundary = "----stage3boundary"
        parts = []
        for k, v in form.items():
            if isinstance(v, tuple):  # (filename, bytes)
                fn, content = v
                parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"; filename=\"{fn}\"\r\n"
                             f"Content-Type: audio/wav\r\n\r\n".encode() + content + b"\r\n")
            else:
                parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode())
        body = b"".join(parts) + f"--{boundary}--\r\n".encode()
        headers["Content-Type"] = f"multipart/form-data; boundary={boundary}"
    elif data is not None:
        body = json.dumps(data).encode()
        headers["Content-Type"] = "application/json"
    r = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(r, timeout=300) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read())
        except Exception:
            return e.code, {"detail": "non-json"}


def login(username, password):
    s, d = req("POST", "/api/auth/login", {"username": username, "password": password})
    return s, d


def main():
    # 1. /api/system/models
    s, d = req("GET", "/api/system/models")
    RES["T1_system_models"] = {"status": s, "n": len(d.get("models", [])),
                               "default": d.get("default_model"),
                               "ids": [m["name"] for m in d.get("models", [])],
                               "families": {m["name"]: m.get("family") for m in d.get("models", [])},
                               "has_new_fields": all(k in d["models"][0] for k in
                                                     ("family", "n_params", "size_mb", "lazy", "weights_loaded")),
                               "system_protocol": d.get("system_protocol")}
    print("T1", json.dumps(RES["T1_system_models"], ensure_ascii=False)[:400])

    # 2. /api/models/metadata
    s, d = req("GET", "/api/models/metadata")
    RES["T2_models_metadata"] = {"status": s, "n": len(d.get("models", [])),
                                 "default": d.get("default_model"),
                                 "has_protocol_note": "不是本系统实时识别准确率" in
                                                      json.dumps(d.get("system_protocol", {}), ensure_ascii=False)}
    print("T2", json.dumps(RES["T2_models_metadata"], ensure_ascii=False))

    # 3. /api/wabad/summary 与冻结 CSV 一致性
    s, d = req("GET", "/api/wabad/summary")
    import pandas as pd
    csv = pd.read_csv(Path(r"D:\Projects\MambaBird\outputs\external_validation\wabad_final_report_v2/bootstrap_percentile_bca.csv"))
    by = {s["site"]: s for s in d["sites"]}
    checks = {
        "DONG_B42_cmAP": (by["DONG"]["models"]["B42"]["cmAP"], 0.1588),
        "PITI_B42_cmAP": (by["PITI"]["models"]["B42"]["cmAP"], 0.3279),
        "POZO_B42_cmAP": (by["POZO"]["models"]["B42"]["cmAP"], 0.1303),
        "DONG_B42_AUROC": (by["DONG"]["models"]["B42"]["AUROC"], 0.6084),
    }
    RES["T3_wabad"] = {"status": s, "version": d.get("version"),
                       "n_windows": d["protocol"]["n_windows"],
                       "sites": [x["site"] for x in d["sites"]],
                       "pairs": len(d["pairs"]),
                       "positive_windows": d["protocol"]["positive_windows"],
                       "consistency": {k: {"api": a, "csv_expected": b,
                                           "match": abs(a - b) < 5e-4} for k, (a, b) in checks.items()}}
    print("T3", json.dumps(RES["T3_wabad"], ensure_ascii=False)[:400])

    # 4. 注册/登录普通用户
    s_reg, d_reg = req("POST", "/api/auth/register", {"username": "stage3_tester", "password": "Stage3#test2026"})
    s_u, d_u = login("stage3_tester", "Stage3#test2026")
    s_a, d_a = login("admin", "admin123456")
    RES["T4_auth"] = {"register_status": s_reg, "user_login": s_u,
                      "admin_login": s_a, "user_role": d_u.get("user", {}).get("role"),
                      "admin_role": d_a.get("user", {}).get("role")}
    print("T4", json.dumps(RES["T4_auth"], ensure_ascii=False))
    utoken, atoken = d_u["access_token"], d_a["access_token"]

    content = AUDIO.read_bytes()
    # 5. 单模型识别（普通用户，B42）
    t = time.time()
    s, d = req("POST", "/api/recognition/predict", token=utoken,
               form={"file": ("supp_20s.wav", content), "model_name": "v6_fa2_randomcrop"})
    RES["T5_single_user"] = {"status": s, "saved": d.get("saved"), "record_id": d.get("record_id"),
                             "model": d.get("primary_model"),
                             "top1": (d.get("results") or [{}])[0].get("top5", [{}])[0].get("label"),
                             "keys": sorted(d.keys()), "wall_ms": round((time.time() - t) * 1000, 1)}
    print("T5", json.dumps(RES["T5_single_user"], ensure_ascii=False)[:400])

    # 6. 多模型比较（普通用户）→ 不保存
    t = time.time()
    s, d = req("POST", "/api/recognition/predict", token=utoken,
               form={"file": ("supp_20s.wav", content), "compare_all": "true"})
    RES["T6_compare_user"] = {"status": s, "saved": d.get("saved"), "record_id": d.get("record_id"),
                              "n_results": len(d.get("results") or []),
                              "message": d.get("message"),
                              "wall_ms": round((time.time() - t) * 1000, 1),
                              "has_probs": len((d.get("results") or [{}])[0].get("probs") or [])}
    print("T6", json.dumps(RES["T6_compare_user"], ensure_ascii=False)[:400])

    # 7. 多模型比较（管理员）→ 保存
    s, d = req("POST", "/api/recognition/predict", token=atoken,
               form={"file": ("supp_20s.wav", content), "compare_all": "true"})
    rec_id = d.get("record_id")
    RES["T7_compare_admin"] = {"status": s, "saved": d.get("saved"), "record_id": rec_id,
                               "n_results": len(d.get("results") or [])}
    print("T7", json.dumps(RES["T7_compare_admin"], ensure_ascii=False))

    # 8. 记录详情：入库应为 top20
    if rec_id:
        s, d = req("GET", f"/api/recognition/{rec_id}", token=atoken)
        results = d.get("results") or d.get("data", {}).get("results") or []
        first = results[0] if results else {}
        RES["T8_record_top20"] = {"status": s, "n_results": len(results),
                                  "has_probs_top20": "probs_top20" in first,
                                  "top20_len": len(first.get("probs_top20") or []),
                                  "has_full_probs": "probs" in first,
                                  "has_top5": "top5" in first}
        print("T8", json.dumps(RES["T8_record_top20"], ensure_ascii=False))

    # 9. 历史记录
    s, d = req("GET", "/api/recognition/history?page=1&page_size=5", token=utoken)
    RES["T9_history"] = {"status": s, "total": d.get("total"), "n": len(d.get("items") or d.get("records") or [])}
    print("T9", json.dumps(RES["T9_history"], ensure_ascii=False))

    # 10. 管理员不保存
    s, d = req("POST", "/api/recognition/predict", token=atoken,
               form={"file": ("supp_20s.wav", content), "compare_all": "true", "save_result": "false"})
    RES["T10_admin_no_save"] = {"status": s, "saved": d.get("saved"), "record_id": d.get("record_id")}
    print("T10", json.dumps(RES["T10_admin_no_save"], ensure_ascii=False))

    (OUT / "stage3_http_results.json").write_text(json.dumps(RES, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nDONE")


if __name__ == "__main__":
    main()
