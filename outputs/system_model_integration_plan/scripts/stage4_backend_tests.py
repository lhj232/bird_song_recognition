# -*- coding: utf-8 -*-
"""阶段4 后端测试：五模型分段真实性、时间一致性、聚合一致性、比较组合、权限。"""
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

BASE = "http://127.0.0.1:8010"
AUDIO = Path(r"D:\Projects\MambaBird\outputs\system_model_integration_plan\tmp\supp_20s.wav")
OUT = Path(r"D:\Projects\MambaBird\outputs\system_model_integration_plan")
RES = {}
MODELS = ["v5_m0_specaug", "v5_fa2_lnrf", "v6_fa2_randomcrop", "perch_mlp_s42", "perch_fusion_s42"]


def req(method, path, data=None, token=None, form=None):
    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    body = None
    if form is not None:
        b = "----s4"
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
        with urllib.request.urlopen(r, timeout=600) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read())
        except Exception:
            return e.code, {"detail": "non-json"}


def main():
    content = AUDIO.read_bytes()
    _, du = req("POST", "/api/auth/login", {"username": "stage3_tester", "password": "Stage3#test2026"})
    _, da = req("POST", "/api/auth/login", {"username": "admin", "password": "admin123456"})
    ut, at = du["access_token"], da["access_token"]

    # A. 五模型单模型：分段真实性 + 聚合一致性
    per_model = {}
    for name in MODELS:
        t = time.time()
        s, d = req("POST", "/api/recognition/predict", token=ut,
                   form={"file": ("s.wav", content), "model_name": name})
        r = (d.get("results") or [{}])[0]
        wins = r.get("windows") or []
        probs = np.array(r.get("probs") or [], dtype=float)
        per_model[name] = {
            "status": s,
            "num_windows": r.get("num_windows"),
            "windows_len": len(wins),
            "times": [(round(w["start"], 2), round(w["end"], 2)) for w in wins],
            "window_top5_len": [len(w.get("top5") or []) for w in wins],
            "probs_len": int(probs.size),
            "probs_finite": bool(np.all(np.isfinite(probs))),
            "probs_sum": round(float(probs.sum()), 5) if probs.size else None,
            "top1": (r.get("top5") or [{}])[0].get("label"),
            "wall_ms": round((time.time() - t) * 1000, 1),
        }
        # 聚合一致性：整段 probs 应等于各窗口 top5 无法直接验证，这里验证窗口数>1 且每窗都有 top5
        per_model[name]["windows_ok"] = (
            len(wins) == r.get("num_windows") and len(wins) > 1
            and all(len(w.get("top5") or []) == 5 for w in wins)
        )
    RES["A_single_models"] = per_model
    print("A", json.dumps({k: {kk: v[kk] for kk in ("num_windows", "windows_len", "probs_len", "probs_finite", "top1", "windows_ok")}
                           for k, v in per_model.items()}, ensure_ascii=False))

    # B. 时间一致性：五模型窗口起止是否一致
    base = per_model[MODELS[0]]["times"]
    RES["B_time_consistency"] = {
        m: (per_model[m]["times"] == base) for m in MODELS
    }
    print("B", json.dumps(RES["B_time_consistency"], ensure_ascii=False))

    # C. 比较组合
    combos = {
        "M0+B42": ["v5_m0_specaug", "v6_fa2_randomcrop"],
        "B42+Perch": ["v6_fa2_randomcrop", "perch_mlp_s42"],
        "Perch+Fusion": ["perch_mlp_s42", "perch_fusion_s42"],
        "M0+A42+B42": ["v5_m0_specaug", "v5_fa2_lnrf", "v6_fa2_randomcrop"],
        "ALL5": MODELS,
    }
    cmpres = {}
    for label, names in combos.items():
        s, d = req("POST", "/api/recognition/predict", token=ut,
                   form={"file": ("s.wav", content), "models": ",".join(names)})
        rs = d.get("results") or []
        cmpres[label] = {
            "status": s, "n": len(rs), "saved": d.get("saved"),
            "ok": sum(1 for r in rs if not r.get("error")),
            "each_has_windows": all(len(r.get("windows") or []) > 1 for r in rs if not r.get("error")),
            "same_times": len({tuple((round(w["start"], 2), round(w["end"], 2)) for w in r["windows"])
                               for r in rs if not r.get("error")}) <= 1,
        }
    RES["C_combos"] = cmpres
    print("C", json.dumps(cmpres, ensure_ascii=False))

    # D. 失败隔离：包含未加载/未知模型 → 400 由后端拦截；注入不存在模型名验证
    s, d = req("POST", "/api/recognition/predict", token=ut,
               form={"file": ("s.wav", content), "models": "v5_m0_specaug,not_exist"})
    RES["D_unknown_in_combo"] = {"status": s, "detail": d.get("detail")}
    print("D", json.dumps(RES["D_unknown_in_combo"], ensure_ascii=False))

    # E. 权限：普通用户比较不落库 / 管理员保存
    s, d = req("POST", "/api/recognition/predict", token=ut,
               form={"file": ("s.wav", content), "models": "v6_fa2_randomcrop,perch_mlp_s42"})
    RES["E_user_compare"] = {"status": s, "saved": d.get("saved"), "record_id": d.get("record_id")}
    s, d = req("POST", "/api/recognition/predict", token=at,
               form={"file": ("s.wav", content), "models": "v6_fa2_randomcrop,perch_mlp_s42"})
    RES["E_admin_compare"] = {"status": s, "saved": d.get("saved"), "record_id": d.get("record_id")}
    print("E", json.dumps({k: RES[k] for k in ("E_user_compare", "E_admin_compare")}, ensure_ascii=False))

    (OUT / "stage4_backend_results.json").write_text(json.dumps(RES, ensure_ascii=False, indent=2), encoding="utf-8")
    print("DONE")


if __name__ == "__main__":
    main()
