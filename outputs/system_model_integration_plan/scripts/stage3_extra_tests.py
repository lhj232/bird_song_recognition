# -*- coding: utf-8 -*-
"""阶段3 附加测试：模型子集比较 + 权限 + 旧接口 + WABAD 一致性复核。"""
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:8010"
AUDIO = Path(r"D:\Projects\MambaBird\outputs\system_model_integration_plan\tmp\supp_20s.wav")
OUT = Path(r"D:\Projects\MambaBird\outputs\system_model_integration_plan")
RES = {}


def req(method, path, data=None, token=None, form=None):
    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    body = None
    if form is not None:
        b = "----stage3extra"
        parts = []
        for k, v in form.items():
            if isinstance(v, tuple):
                fn, c = v
                parts.append(f"--{b}\r\nContent-Disposition: form-data; name=\"{k}\"; filename=\"{fn}\"\r\n"
                             f"Content-Type: audio/wav\r\n\r\n".encode() + c + b"\r\n")
            else:
                parts.append(f"--{b}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode())
        body = b"".join(parts) + f"--{b}--\r\n".encode()
        headers["Content-Type"] = f"multipart/form-data; boundary={b}"
    elif data is not None:
        body = json.dumps(data).encode()
        headers["Content-Type"] = "application/json"
    r = urllib.request.Request(BASE + path, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(r, timeout=300) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read())
        except Exception:
            return e.code, {"detail": "non-json"}


def main():
    _, da = req("POST", "/api/auth/login", {"username": "admin", "password": "admin123456"})
    _, du = req("POST", "/api/auth/login", {"username": "stage3_tester", "password": "Stage3#test2026"})
    at, ut = da["access_token"], du["access_token"]
    content = AUDIO.read_bytes()

    # A. 子集比较（普通用户，3 个模型）
    t = time.time()
    s, d = req("POST", "/api/recognition/predict", token=ut,
               form={"file": ("s.wav", content), "models": "v5_m0_specaug,v5_fa2_lnrf,v6_fa2_randomcrop"})
    RES["A_subset_compare_user"] = {
        "status": s, "saved": d.get("saved"), "n": len(d.get("results") or []),
        "models": [r["model"] for r in (d.get("results") or [])],
        "message": d.get("message"), "wall_ms": round((time.time() - t) * 1000, 1)}
    print("A", json.dumps(RES["A_subset_compare_user"], ensure_ascii=False))

    # B. 子集比较（管理员，2 个模型）→ 保存
    s, d = req("POST", "/api/recognition/predict", token=at,
               form={"file": ("s.wav", content), "models": "perch_mlp_s42,perch_fusion_s42"})
    rid = d.get("record_id")
    RES["B_subset_compare_admin"] = {"status": s, "saved": d.get("saved"), "record_id": rid,
                                     "n": len(d.get("results") or [])}
    print("B", json.dumps(RES["B_subset_compare_admin"], ensure_ascii=False))

    # C. 未知模型应 400
    s, d = req("POST", "/api/recognition/predict", token=ut,
               form={"file": ("s.wav", content), "models": "not_a_model"})
    RES["C_unknown_model"] = {"status": s, "detail": d.get("detail")}
    print("C", json.dumps(RES["C_unknown_model"], ensure_ascii=False))

    # D. 旧单模型路径（A42 兼容）
    s, d = req("POST", "/api/recognition/predict", token=ut,
               form={"file": ("s.wav", content), "model_name": "v5_fa2_lnrf"})
    RES["D_legacy_single"] = {"status": s, "saved": d.get("saved"), "model": d.get("primary_model"),
                              "top1": (d.get("results") or [{}])[0].get("top5", [{}])[0].get("label")}
    print("D", json.dumps(RES["D_legacy_single"], ensure_ascii=False))

    # E. 记录详情：入库仅 top20（管理员刚保存的记录）
    if rid:
        s, d = req("GET", f"/api/recognition/{rid}", token=at)
        rs = d.get("results") or []
        RES["E_db_top20"] = {"status": s, "n": len(rs),
                             "probs_top20_len": len((rs[0] or {}).get("probs_top20") or []),
                             "has_full_probs": "probs" in (rs[0] or {})}
        print("E", json.dumps(RES["E_db_top20"], ensure_ascii=False))

    # F. WABAD 与冻结 CSV 全量比对
    s, d = req("GET", "/api/wabad/summary")
    import pandas as pd
    csv = pd.read_csv(Path(r"D:\Projects\MambaBird\outputs\external_validation\wabad_final_report_v2/bootstrap_percentile_bca.csv"))
    api_pairs = {(p["site"], p["comparison"]): p for p in d["pairs"]}
    diffs = 0
    for r in csv.itertuples():
        key = (r.site, str(r.comparison).replace("−", "-").strip())
        p = api_pairs.get(key)
        if p is None:
            diffs += 1
            continue
        if abs((p["delta"] or 0) - float(r.delta_point)) > 1e-4:
            diffs += 1
    RES["F_wabad_full"] = {"status": s, "api_pairs": len(api_pairs), "csv_pairs": len(csv),
                           "mismatch": diffs,
                           "caveats": len(d.get("caveats") or []),
                           "strict": d["protocol"]["positive_windows"]["strict"],
                           "or": d["protocol"]["positive_windows"]["or"]}
    print("F", json.dumps(RES["F_wabad_full"], ensure_ascii=False))

    (OUT / "stage3_extra_results.json").write_text(json.dumps(RES, ensure_ascii=False, indent=2), encoding="utf-8")
    print("DONE")


if __name__ == "__main__":
    main()
