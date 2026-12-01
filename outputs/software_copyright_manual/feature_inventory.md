# 功能真实性审计清单（feature_inventory）

软件名称：MambaBird鸟类声音识别系统 ｜ 版本：V1.0 ｜ 审计日期：2026-11-24
审计方式：读取代码 + 实际启动（后端 127.0.0.1:8000，前端 127.0.0.1:5173）+ 真实操作

---

## 1. 运行环境实测

| 项 | 实测值 |
|---|---|
| 后端启动 | `uvicorn backend.main:app --host 0.0.0.0 --port 8000`（需 `DATABASE_URL`、`JWT_SECRET_KEY` 环境变量） |
| 前端启动 | `npm run dev`（Vite） |
| 数据库 | PostgreSQL，库名 `mambabird`，`localhost:5432` |
| 模型加载 | 启动时加载 2 个模型（`v5_fa2_lnrf`、`v5_m0_specaug`），设备 `cuda` |
| 登录 | `admin / admin123456`（实测通过，角色 admin） |

---

## 2. 逐项功能审计

> "可实现"= 代码存在且已接入前端；"实测"= 本次真实操作验证。

| # | 功能 | 页面 | 前端组件 | 后端接口 | 已实现 | 实测 | 写入手册 | 截图 |
|---|---|---|---|---|---|---|---|---|
| 1 | 用户登录与身份验证 | `/login` | `views/Login.vue` | `POST /api/auth/login`、`GET /api/auth/me` | ✅ | ✅ 登录成功，令牌写入本地存储 | ✅ 第三章 | `01_login.png` |
| 2 | 系统首页（数据概览） | `/overview` | `views/Overview.vue` | `GET /api/stats/overview`、`/api/stats/charts` | ✅ | ✅ 显示 34 条记录、趋势图、复核分布、鸟种 Top10 | ✅ 第三章 | `02_home.png` |
| 3 | 左侧导航菜单 | 全局 | `layouts/MainLayout.vue` | — | ✅ | ✅ 数据概览/声音识别/识别记录/鸟类科普/后台管理 | ✅ 第三章 | `03_navigation.png` |
| 4 | 音频上传 | `/recognize` | `views/Recognize.vue`（el-upload） | `POST /api/recognition/predict`（multipart） | ✅ | ✅ 上传 `XC721325.ogg` 成功 | ✅ 第四章 | `04_audio_upload.png`、`04b_file_selected.png` |
| 5 | 格式与大小限制 | `/recognize` | 同上（提示文案） | `ALLOWED_AUDIO_EXT`、`MAX_UPLOAD_MB` | ✅ | ✅ 支持 wav/mp3/flac/ogg/oga；上限 20 MB（配置值） | ✅ 第四章 | — |
| 6 | 单模型识别 | `/recognize` | `Recognize.vue` + `components/ResultPanel.vue` | `POST /api/recognition/predict` | ✅ | ✅ 机鹩 69.9%，7 窗 | ✅ 第四章 | `05_recognition.png` |
| 7 | 模型选择与切换 | `/recognize` | `Recognize.vue`（el-select） | `GET /api/system/models` | ✅ | ✅ 可选 V5-FA2-LNRF / V5-M0-SpecAug | ✅ 第四章 | `06_model_selection.png` |
| 8 | 多模型对比 | `/recognize` | `Recognize.vue`（对比开关 + 结果页签） | `POST /api/recognition/predict`（`compare_all=true`） | ✅ | ✅ FA2 69.9% / M0 59.6%，同屏对比 | ✅ 第五章 | `07_multi_model_compare.png` |
| 9 | Top-5 候选类别 | `/recognize` | `ResultPanel.vue` | 同上（`top5` 字段） | ✅ | ✅ 机鹩 69.9%、林鹩 7.6%、小鹪鹩 7.1%、夜鹭 3.4%、黑水鸡 2.1% | ✅ 第四章 | `08_topk_result.png` |
| 10 | 置信度展示 | `/recognize` | `ResultPanel.vue` | 同上（`confidence`） | ✅ | ✅ 百分比 + 条形长度 | ✅ 第四章 | `05`、`07` |
| 11 | 滑窗分段结果 | `/recognize` | `ResultPanel.vue` | 同上（`windows[]`） | ✅ | ✅ 7 段，逐段 Top-1 与置信度 | ✅ 第四章 | `05_recognition.png` |
| 12 | 音频分析（波形/频谱/Log-Mel/声学指标） | `/recognize`（特征分析区） | `AnalysisCharts.vue`、`RecognitionTimeline.vue`、`SpectrumViewer.vue`、`AcousticsPanel.vue` | `GET /api/recognition/{id}/analysis`、`POST /api/audio/windows` | ✅ | ✅ 波形+时间轴、STFT/Log-Mel 切换、声学指标 | ✅ 第六章 | `09_audio_analysis.png` |
| 13 | 高级模型诊断（折叠） | `/recognize` | `AdvancedDiagnostics.vue` | `POST /api/audio/features` | ✅ | ✅ 展开后显示中间特征 | ⚠️ 仅列为"高级诊断"，不作为普通用户主流程 | — |
| 14 | 识别历史记录列表 | `/history` | `views/History.vue` | `GET /api/recognition/history` | ✅ | ✅ 列表 + 筛选 + 分页 | ✅ 第七章 | `10_history.png` |
| 15 | 历史记录详情 | `/history`（抽屉） | `History.vue` | `GET /api/recognition/{id}` | ✅ | ✅ 抽屉显示 Top-5、分段、复核状态 | ✅ 第七章 | — |
| 16 | 复核状态流转（管理员） | `/history` 抽屉 | `History.vue` | `PUT /api/recognition/{id}/review` | ✅ | ✅ 待复核 → 可信 → 已确认 | ✅ 第七章（管理员） | — |
| 17 | 鸟类科普 | `/species`、`/species/:label` | `views/Species.vue`、`SpeciesDetail.vue` | `GET /api/species/*` | ✅ | ✅ 列表 + 详情 | ✅ 简要提及 | `03_navigation.png` |
| 18 | 设备管理（管理员） | `/admin/devices` | `views/AdminDevices.vue` | `GET/POST /api/devices` | ✅ | ✅ 列表可见 | ✅ 第八章（管理员） | — |
| 19 | 用户管理（管理员） | `/admin/users` | `views/AdminUsers.vue` | `GET /api/auth/users` | ✅ | ✅ 列表可见 | ✅ 第八章（管理员） | — |
| 20 | 系统信息页 | — | `views/SystemInfo.vue`（**未挂载到路由**） | `GET /api/system/info` | ⚠️ 组件存在但无入口 | ❌ 页面无法访问 | ❌ **不写入章节**，仅在第八章说明"模型信息在识别页可见" | — |

---

## 3. 明确"不存在 / 不写入手册"的功能

| 项 | 结论 |
|---|---|
| 系统信息独立页面 | `SystemInfo.vue` 存在但未注册路由，用户无法进入；**不写入手册章节** |
| 音频片段导出/下载 | 代码中无导出接口，**不写入** |
| 历史记录批量删除/导出 | 仅有单条删除（记录详情底部），**不写批量操作** |
| 音频文件在线播放（历史页） | 仅识别页有播放器（上传后的本地文件），历史页无播放能力 |
| 模型训练/数据处理/调试接口 | 属开发工具，**不作为用户功能** |
| 高级诊断中的中间特征图 | 定位为"高级诊断"，普通用户可不使用；手册只作简要说明 |

---

## 4. 审计中发现的问题（如实记录）

1. **`/api/audio/windows` 与前端识别结果互不共享**：分析区的时间轴使用 `/api/audio/windows` 重新推理一次（每模型一遍），与识别请求不是同一次推理；功能正确但会产生重复计算。
2. **系统信息页缺路由**：`SystemInfo.vue` 未被 `routers/index.ts` 引用。
3. **历史页无音频播放**：历史记录只有分析图，无试听。
4. **前端生产构建失败**：`npm run build` 先执行 `vue-tsc`，存在 8 个既有的类型错误（`ResultPanel` 的 `display_name`、`Overview` 的 `textAlign`、`Recognize`/`History` 图标类型），开发模式（`npm run dev`）不受影响。
5. 识别耗时随音频长度增长（18.5 s 音频单模型约 0.9–2.3 s，首次含 CUDA 预热）。

以上问题均**未修改项目代码**，仅记录。
