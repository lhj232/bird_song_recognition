# -*- coding: utf-8 -*-
"""修复 ndarray 序列化 + 主模型切换为 FA2（字节级替换，保持 CRLF）。"""
from pathlib import Path

R = Path(r"D:\Projects\MambaBird")
AS = R / "web_app/backend/services/audio_spectra.py"
ASV = R / "web_app/backend/services/audio_service.py"
MF = R / "web_app/backend/services/model_features.py"
API = R / "web_app/backend/routers/model_features_api.py"
MC = R / "web_app/model_config.py"


def patch(path: Path, old: str, new: str, note: str, count: int = 1) -> None:
    raw = path.read_bytes()
    t = raw.decode("utf-8").replace("\r\n", "\n")
    if new in t:
        print(f"  [SKIP] {path.name}: {note}")
        return
    if old not in t:
        print(f"  [FAIL] {path.name}: 锚点未找到 ({note})")
        return
    t = t.replace(old, new, count)
    path.write_bytes(t.replace("\n", "\r\n").encode("utf-8"))
    print(f"  [OK]   {path.name}: {note}")


def main():
    print("=== 1. audio_spectra：ndarray → list + 递归兜底 ===")
    patch(AS,
          '        "db": pooled, "row_stride": rs, "col_stride": cs, "n_rows": db.shape[0], "n_cols": db.shape[1],\n'
          '        "times": times[::cs], "mel_freqs_hz": freqs_hz.astype(float).tolist(),',
          '        "db": pooled.tolist(), "row_stride": int(rs), "col_stride": int(cs),\n'
          '        "n_rows": int(db.shape[0]), "n_cols": int(db.shape[1]),\n'
          '        "times": times[::cs].astype(float).tolist(), "mel_freqs_hz": freqs_hz.astype(float).tolist(),',
          "logmel_model: db/times 转 list")
    patch(AS,
          '        "db": pooled, "row_stride": rs, "col_stride": cs,',
          '        "db": pooled.tolist(), "row_stride": int(rs), "col_stride": int(cs),',
          "stft_spectrogram: db 转 list（本次报错的直接原因）")

    helper = '''
def to_jsonable(obj):
    """递归把 numpy 类型转换为可 JSON 序列化的原生类型（FastAPI/pydantic 不接受 ndarray）。"""
    import numpy as _np

    if isinstance(obj, _np.ndarray):
        return obj.tolist()
    if isinstance(obj, _np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return obj

'''
    raw = AS.read_bytes()
    t = raw.decode("utf-8").replace("\r\n", "\n")
    if "def to_jsonable(" not in t:
        anchor = "_FALLBACK = {"
        t = t.replace(anchor, helper + "\n" + anchor, 1)
        AS.write_bytes(t.replace("\n", "\r\n").encode("utf-8"))
        print("  [OK]   audio_spectra.py: 新增 to_jsonable()")
    else:
        print("  [SKIP] audio_spectra.py: to_jsonable 已存在")

    print("=== 2. audio_service.analyze：返回前兜底转换 ===")
    patch(ASV,
          '    return {\n        "info": info,',
          '    return audio_spectra.to_jsonable({\n        "info": info,',
          "analyze 返回包裹 to_jsonable")
    patch(ASV,
          '        "fft": fft,\n        "stft": stft,\n    }',
          '        "fft": fft,\n        "stft": stft,\n    })',
          "analyze 返回包裹 to_jsonable（收尾括号）")

    print("=== 3. model_features：返回前兜底转换 ===")
    patch(MF,
          'from typing import Any, Dict, List, Optional',
          'from typing import Any, Dict, List, Optional\n\nfrom backend.services.audio_spectra import to_jsonable',
          "导入 to_jsonable")
    patch(MF,
          '        return {\n            "kind": "m0",',
          '        return to_jsonable({\n            "kind": "m0",',
          "extract_m0 包裹 to_jsonable")
    patch(MF,
          '        return {\n            "kind": "fa2",',
          '        return to_jsonable({\n            "kind": "fa2",',
          "extract_fa2 包裹 to_jsonable")
    # 两处 return 的结尾：m0 的 return 以 "}" 结束于 finally 之前
    raw = MF.read_bytes()
    t = raw.decode("utf-8").replace("\r\n", "\n")
    n = 0
    for marker in ('            "window": {"start_s": float(start_s), "end_s": float(start_s + real_dur),\n'
                   '                       "duration_s": float(real_dur)},\n        }\n',
                   '            "caveat": "LNRF 响应强不等于该时频区域对最终分类有因果贡献；本图不是注意力图/因果解释图。",\n        }\n'):
        if marker in t:
            t = t.replace(marker, marker.replace("\n        }\n", "\n        })\n"), 1)
            n += 1
    if n:
        MF.write_bytes(t.replace("\n", "\r\n").encode("utf-8"))
        print(f"  [OK]   model_features.py: 补 {n} 处收尾括号")

    print("=== 4. 路由再兜底 ===")
    patch(API,
          '        return await asyncio.to_thread(_run)',
          '        return audio_spectra.to_jsonable(await asyncio.to_thread(_run))',
          "features 返回包裹 to_jsonable")
    patch(API,
          '    def _run() -> dict[str, Any]:\n        from backend.services import audio_spectra\n        from backend.services import audio_service',
          '    from backend.services import audio_spectra\n\n    def _run() -> dict[str, Any]:\n        from backend.services import audio_service',
          "把 audio_spectra 提到外层作用域")

    print("=== 5. 主模型：DEFAULT_MODEL → v5_fa2_lnrf，并让 FA2 排在首位 ===")
    raw = MC.read_bytes()
    t = raw.decode("utf-8").replace("\r\n", "\n")
    t = t.replace('DEFAULT_MODEL = "v5_m0_specaug"', 'DEFAULT_MODEL = "v5_fa2_lnrf"')
    # 交换两个注册项顺序：把 FA2 块移到 M0 块之前
    m0_start = t.index("    # ------------------------------------------------------------\n    # 模型一：V5-M0-SpecAug")
    fa_start = t.index("    # ------------------------------------------------------------\n    # 模型二：V5-FA2-LNRF")
    dict_end = t.index("\n}\n", fa_start)
    m0_block = t[m0_start:fa_start]
    fa_block = t[fa_start:dict_end + 1]
    if t.index("模型二：V5-FA2-LNRF") > t.index("模型一：V5-M0-SpecAug"):
        t = t[:m0_start] + fa_block + m0_block + t[dict_end + 1:]
        print("  [OK]   model_config.py: FA2 注册项移到首位")
    MC.write_bytes(t.replace("\n", "\r\n").encode("utf-8"))
    print("  [OK]   model_config.py: DEFAULT_MODEL = v5_fa2_lnrf")


if __name__ == "__main__":
    main()
