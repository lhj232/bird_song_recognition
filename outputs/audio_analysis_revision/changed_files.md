# 变更文件清单

日期：2026-11-23 ｜ 根目录：`D:\Projects\MambaBird`

---

## 新增文件

| 文件 | 作用 |
|---|---|
| `web_app/backend/routers/audio_windows_api.py` | `POST /api/audio/windows`：逐窗双模型识别 + 各自耗时（免登录、不写库） |
| `web_app/frontend/src/components/RecognitionTimeline.vue` | 波形 + 窗口带 + 逐窗双模型结果表 + Top-5 + 片段试听 |
| `web_app/frontend/src/components/SpectrumViewer.vue` | 主频谱：STFT / Log-Mel 切换、频率范围、缩放、恢复默认 |
| `web_app/frontend/src/components/AcousticsPanel.vue` | 折叠：声学指标 + FFT 平均谱 + RMS |
| `web_app/frontend/src/components/AdvancedDiagnostics.vue` | 折叠：M0 特征图 / FA2 修正量 + 数值统计 |
| `web_app/frontend/src/views/AnalysisPreview.vue` | 开发用免登录预览页（截图用，无菜单入口） |
| `web_app/frontend/public/preview/*.ogg` | 预览页用的 3 条测试音频副本 |
| `outputs/audio_analysis_revision/scripts/*` | 补丁、预览服务、CDP 截图与求值脚本 |
| `outputs/audio_analysis_revision/{audit_report,implementation_report,test_report,changed_files}.md` | 本次交付文档 |
| `outputs/audio_analysis_revision/screenshots/*.png` | 5 张真实页面截图 |

## 修改文件

| 文件 | 改动 |
|---|---|
| `web_app/backend/services/audio_spectra.py` | 新增 `acoustics_metrics()`（峰值/RMS/静音比例/过零率/质心/带宽/滚降） |
| `web_app/backend/services/audio_service.py` | `analyze()` 追加 `acoustics` 字段（其余字段不变） |
| `web_app/backend/services/model_service.py` | `predict_compare()` 为每个模型记录真实 `inference_ms`（新增导入 `perf_counter`） |
| `web_app/backend/schemas.py` | `SinglePredictResult` 增加可选字段 `inference_ms` |
| `web_app/frontend/src/components/AnalysisCharts.vue` | **重写为编排组件**：识别时间轴 → 频谱 → 声学指标 → 高级诊断 |
| `web_app/frontend/src/components/ModelFeatureCharts.vue` | 保留但不再被页面引用（由 `AdvancedDiagnostics.vue` 取代） |
| `web_app/frontend/src/views/Recognize.vue` | 传入 `results`（逐窗结果），移除旧特征组件引用 |
| `web_app/frontend/src/views/History.vue` | 传入 `detail.results` 与 `recordId` |
| `web_app/frontend/src/api/index.ts` | 新增 `audioWindows()`；`RecordDetail.results` 兼容逐窗字段 |
| `web_app/frontend/src/routers/index.ts` | 新增公开路由 `/preview-analysis`（开发用） |

## 未修改（重要）

- 模型与训练侧：`mambabird/**`、所有 checkpoint、标签映射、数据集划分
- 识别主链路：`/api/recognition/predict` 的请求/返回语义（仅新增一个可选 `inference_ms`）
- 数据库结构与历史记录写入逻辑
- `recognition.py` 的鉴权、`model_config.py` 的模型注册与默认模型（仍为 `v5_fa2_lnrf`）

## 备份（可回滚）

| 文件 | 备份 |
|---|---|
| `audio_spectra.py` / `audio_service.py` / `model_service.py` / `schemas.py` | `outputs/audio_analysis_revision/backups/*.bak` |
| `AnalysisCharts.vue` / `SpectrumViewer.vue` / `AcousticsPanel.vue` / `AdvancedDiagnostics.vue` | 同上（`.bak2`） |
| `Recognize.vue` / `History.vue` / `api/index.ts` / `routers/index.ts` | 同上 |
| 上一轮（`ModelFeatureCharts.vue` 等） | `outputs/v5_showcase/backups/` |
