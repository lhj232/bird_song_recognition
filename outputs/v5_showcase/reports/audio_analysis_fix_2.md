# 音频分析模块修复记录（第 2 轮）

修复时间：2026-11-23 22:10–22:30 ｜ 触发问题：`PydanticSerializationError: Unable to serialize unknown type: numpy.ndarray`

---

## 1. 报错根因

`audio_spectra.stft_spectrogram()` 返回的 `"db"` 是 **`numpy.ndarray`**（257×619 float32），
被 `audio_service.analyze()` 原样放进响应 dict；FastAPI 在 `serialize_response` 阶段用
`pydantic TypeAdapter.dump_python` 序列化 `dict` 返回值时，遇到 ndarray 直接抛错：

```
pydantic_core._pydantic_core.PydanticSerializationError: Unable to serialize unknown type: <class 'numpy.ndarray'>
```

次要放大因素：`analyze()` 里 `np.asarray(logmel).tolist()` 会把 float32 还原成 19 位长小数
（`-45.22999954223633`），使响应体膨胀到 **5.6–7.5 MB**。

**复现证据**：`find_ndarray(analyze(...))` → `[('root.stft.db', (257, 619), 'float32')]`。

---

## 2. 修改内容

| 文件 | 改动 |
|---|---|
| `web_app/backend/services/audio_spectra.py` | ① `logmel_model()` 的 `db` / `times` 改为 list；② `stft_spectrogram()` 的 `db` 改为 list（**直接修复项**）；③ 新增递归函数 `to_jsonable()`（ndarray→list、np.generic→item、dict/list 递归）；④ 矩阵尺寸与精度收敛：`MAX_MEL_COLS 1200→800`、`MAX_STFT_COLS 900→500`、`MAX_STFT_ROWS 257→129`，取整时先 `astype(np.float64)`（避免 float32 尾数膨胀） |
| `web_app/backend/services/audio_service.py` | `analyze()` 返回前统一 `audio_spectra.to_jsonable({...})`；`logmel` 改为 `np.round(np.asarray(...), 2).tolist()`；`logmel_freq_bins` 取 1 位小数 |
| `web_app/backend/services/model_features.py` | `extract_m0()` / `extract_fa2()` 返回值统一 `to_jsonable()`（防未来 ndarray 泄漏） |
| `web_app/backend/routers/model_features_api.py` | 返回前再兜底一次 `to_jsonable()`；把 `audio_spectra` 导入提到 `_run()` 外层 |
| `web_app/model_config.py` | **主模型切换**：`DEFAULT_MODEL = "v5_fa2_lnrf"`；注册表顺序改为 **FA2 第一、M0 第二**（识别页默认选中 FA2） |

> 仍未改动：`recognition.py`、`schemas.py`、`model_service.py`、模型与 LNRF 代码、checkpoint、数据库。

---

## 3. 验证结果

| 检查 | 结果 |
|---|---|
| `analyze()` 中 ndarray 残留 | 三种音频均为 **无** |
| `TypeAdapter(dict)` / `TypeAdapter(Dict[str, Any])` | 均 **OK**（此前抛 PydanticSerializationError） |
| `json.dumps(..., allow_nan=False)` | **OK** |
| `/api/audio/analyze` 真实路由函数调用 | **RESULT_OK 1093 KB / 12 个顶层字段** |
| 响应体体积 | 5.6–7.5 MB → **1.05–1.23 MB**（18.55 s / 6.69 s / 123 s） |
| `mel_params` 来源 | `config_snapshot.yaml:v5_m0_specaug`（32000/1024/1024/320/128/0–16000） |
| FFT | 1025 bins（0–16 kHz，15.6 Hz 分辨率） |
| STFT | 129 × 464（线性频率轴） |
| 模型特征 JSON | M0 **141 KB** / FA2 **425 KB**，logits 一致性 `max|Δ| = 0.0e+00` |
| `/api/system/models` | `default=v5_fa2_lnrf`，顺序 `[v5_fa2_lnrf, v5_m0_specaug]`，两者均 loaded |

---

## 4. 生效方式

**必须重启 uvicorn**（当前运行的进程是改动前启动的，不会自动加载新代码）：

```powershell
# 在 web_app 目录下
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

前端 `vite dev` 会自动热更新；若是生产构建需重新 `npm run build`。

---

## 5. 备份（可回滚）

| 文件 | 备份 |
|---|---|
| `audio_spectra.py` | `outputs/v5_showcase/backups/audio_spectra.py.bak` |
| `model_features.py` | `outputs/v5_showcase/backups/model_features.py.bak` |
| `model_features_api.py` | `outputs/v5_showcase/backups/model_features_api.py.bak` |
| `model_config.py` | `outputs/v5_showcase/backups/model_config.v2.py.bak` |
| `audio_service.py` / `AnalysisCharts.vue` / `index.ts` / `History.vue` | 同一 backups 目录（第一轮备份） |
