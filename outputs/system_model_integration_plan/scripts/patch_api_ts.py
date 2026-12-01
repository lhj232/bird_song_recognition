# -*- coding: utf-8 -*-
"""修补前端 API 客户端（按实际缩进精确替换）。"""
from pathlib import Path

p = Path(r"D:\Projects\MambaBird\web_app\frontend\src\api\index.ts")
t = p.read_text(encoding="utf-8")

if "modelsMetadata" not in t:
    t = t.replace("  models: '/api/system/models',",
                  "  models: '/api/system/models',\n"
                  "  modelsMetadata: '/api/models/metadata',\n"
                  "  wabadSummary: '/api/wabad/summary',", 1)

old = """  predict: (file: File, modelName = '', compareAll = false, deviceCode = '') => {
    const fd = new FormData()
    fd.append('file', file)
    fd.append('model_name', modelName)
    fd.append('compare_all', compareAll ? 'true' : 'false')
    if (deviceCode) fd.append('device_code', deviceCode)
    return post<PredictResponse>(URL.predict, fd, { timeout: 600_000 })
  },"""
new = """  predict: (
    file: File,
    modelName = '',
    compareAll = false,
    deviceCode = '',
    models = '',
    saveResult = true,
  ) => {
    const fd = new FormData()
    fd.append('file', file)
    fd.append('model_name', modelName)
    fd.append('compare_all', compareAll ? 'true' : 'false')
    if (models) fd.append('models', models)
    if (!saveResult) fd.append('save_result', 'false')
    if (deviceCode) fd.append('device_code', deviceCode)
    return post<PredictResponse>(URL.predict, fd, { timeout: 600_000 })
  },
  modelsMetadata: () => get<ModelsMetadataResponse>(URL.modelsMetadata),
  wabadSummary: () => get<WabadSummary>(URL.wabadSummary),"""
assert old in t, "predict block not found"
t = t.replace(old, new, 1)
p.write_text(t, encoding="utf-8")
print("api patched:", "modelsMetadata" in t, "wabadSummary" in t)
