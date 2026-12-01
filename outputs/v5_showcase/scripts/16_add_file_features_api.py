# -*- coding: utf-8 -*-
"""补丁：model_features 增加共享入口 run_extraction + windows_for；新增 /api/audio/features 路由。"""
from pathlib import Path

R = Path(r"D:\Projects\MambaBird")
MF = R / "web_app/backend/services/model_features.py"


def patch(path: Path, old: str, new: str, note: str) -> None:
    t = path.read_bytes().decode("utf-8").replace("\r\n", "\n")
    if new in t:
        print(f"  [SKIP] {note}")
        return
    if old not in t:
        print(f"  [FAIL] {note}: 锚点未找到")
        return
    t = t.replace(old, new, 1)
    path.write_bytes(t.replace("\n", "\r\n").encode("utf-8"))
    print(f"  [OK]   {note}")


SHARED = '''

def windows_for(duration: float, win: float = 5.0, hop: float = 2.5) -> List[Dict[str, Any]]:
    """与识别服务一致的窗口划分（5 s 窗 / 2.5 s 步长，末尾不足一窗补最后一个窗口）。"""
    if duration <= win:
        return [{"index": 0, "start": 0.0, "end": round(duration, 3)}]
    starts = []
    s = 0.0
    while s + win <= duration + 1e-6:
        starts.append(s)
        s += hop
    if not starts or abs(starts[-1] + win - duration) > 1e-6:
        starts.append(max(0.0, duration - win))
    return [{"index": i, "start": round(s0, 3), "end": round(s0 + win, 3)} for i, s0 in enumerate(starts)]


def run_extraction(y, sr: int, model_name: str, window_idx: int = 0,
                   win: float = 5.0, hop: float = 2.5,
                   record: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """统一入口：按模型类型提取特征，并附带窗口列表与记录信息（供两个路由共用）。"""
    from backend.services.model_service import model_service

    sm = model_service.models.get(model_name)
    if sm is None:
        raise KeyError(f"未知模型: {model_name}（可用: {list(model_service.models)}）")
    if not sm.loaded and not sm.load():
        raise RuntimeError(f"模型未加载: {sm.load_error}")
    wins = windows_for(len(y) / sr, win, hop)
    idx = max(0, min(int(window_idx), len(wins) - 1))
    w = wins[idx]
    if model_name.startswith("v5_fa2"):
        payload = extract_fa2(sm.model, y, sr, w["start"], win)
    else:
        payload = extract_m0(sm.model, y, sr, w["start"], win)
    payload["windows"] = wins
    payload["window_index"] = idx
    payload["record"] = record or {}
    payload["models_available"] = available_models()
    return to_jsonable(payload)
'''

t = MF.read_bytes().decode("utf-8").replace("\r\n", "\n")
if "def run_extraction(" not in t:
    t = t.rstrip("\n") + "\n" + SHARED
    MF.write_bytes(t.replace("\n", "\r\n").encode("utf-8"))
    print("  [OK]   model_features.py: 新增 windows_for() / run_extraction()")

NEW_ROUTER = '''# -*- coding: utf-8 -*-
"""
backend/routers/audio_features_api.py

【新增文件】"上传文件即取特征"的接口（识别页没有数据库记录 ID，无法用 /api/recognition/{id}/features）。

    POST /api/audio/features   (multipart: file, model, window)

- 与 `/api/audio/analyze` 同级、同样免登录；只做推理侧的前向特征提取，不写数据库。
- eval 模式 + torch.no_grad；SpecAugment 不生效；不改变任何模型参数与识别结果。
- 返回体与 `/api/recognition/{id}/features` 完全一致（同一 `model_features.run_extraction`）。
"""
from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from backend.services import audio_service, model_features
from backend.services.audio_spectra import to_jsonable

router = APIRouter(prefix="/api/audio", tags=["audio-features"])


def _window_cfg() -> tuple[float, float]:
    win, hop = 5.0, 2.5
    try:
        cfg = Path(__file__).resolve().parents[2] / "model_config.py"
        spec = importlib.util.spec_from_file_location("_mc_win_audio", cfg)
        mod = importlib.util.module_from_spec(spec)      # type: ignore[arg-type]
        spec.loader.exec_module(mod)                      # type: ignore[union-attr]
        win = float(getattr(mod, "WINDOW_SECONDS", win))
        hop = float(getattr(mod, "HOP_SECONDS", hop))
    except Exception:  # noqa: BLE001
        pass
    return win, hop


@router.post("/features", summary="对上传音频提取 V5 模型中间特征（M0 Mamba / FA2 LNRF）")
async def audio_features(
    file: UploadFile = File(...),
    model: str = Form("v5_fa2_lnrf"),
    window: int = Form(0),
) -> dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="缺少文件名")
    content = await file.read()
    try:
        path = audio_service.save_upload(file.filename, content)
    except audio_service.AudioError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    def _run() -> dict[str, Any]:
        y, sr = audio_service.load_audio(path)
        win, hop = _window_cfg()
        return model_features.run_extraction(
            y, sr, model, window, win, hop,
            record={"id": None, "filename": file.filename,
                    "duration": round(len(y) / sr, 3), "sample_rate": sr},
        )

    try:
        return await asyncio.to_thread(_run)
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"特征提取失败: {exc}") from exc
'''

out = R / "web_app/backend/routers/audio_features_api.py"
if not out.exists():
    out.write_bytes(NEW_ROUTER.replace("\n", "\r\n").encode("utf-8"))
    print("  [OK]   新增 routers/audio_features_api.py（POST /api/audio/features）")
else:
    print("  [SKIP] audio_features_api.py 已存在")

# 让记录版路由复用共享入口
patch(R / "web_app/backend/routers/model_features_api.py",
      '''        single = next(m for m in model_features.available_models() if m["name"] == model)
        from backend.services.model_service import model_service

        sm = model_service.models[model]
        if not sm.loaded and not sm.load():
            raise RuntimeError(f"模型未加载: {sm.load_error}")
        if single["kind"] == "m0":
            payload = model_features.extract_m0(sm.model, y, sr, w["start"], win)
        else:
            payload = model_features.extract_fa2(sm.model, y, sr, w["start"], win)
        payload["windows"] = wins
        payload["window_index"] = idx
        payload["record"] = {"id": record_id, "filename": filename,
                             "duration": round(len(y) / sr, 3), "sample_rate": sr}
        payload["models_available"] = model_features.available_models()
        payload["mel_params"] = audio_spectra.model_audio_params()
        return payload''',
      '''        return model_features.run_extraction(
            y, sr, model, idx, win, hop,
            record={"id": record_id, "filename": filename,
                    "duration": round(len(y) / sr, 3), "sample_rate": sr},
        )''',
      "记录版路由改用 run_extraction（保持返回结构一致）")

print("done")
