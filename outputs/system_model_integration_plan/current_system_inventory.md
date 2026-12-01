# 当前系统盘点（current_system_inventory）

盘点时间：2026-11-25 ｜ **只读检查，未修改任何系统代码**

## 1. 技术栈与启动方式

| 层 | 技术 | 入口 | 启动 |
|---|---|---|---|
| 后端 | FastAPI + SQLAlchemy(async) + PostgreSQL | `web_app/backend/main.py`（`app = FastAPI(title="MambaBird 鸟类声音识别系统")`） | `uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload` |
| 前端 | Vue 3 + TypeScript + Vite + Element Plus + ECharts | `web_app/frontend/src/main.ts` | `npm run dev`（vite）/ `npm run build` |
| 推理环境 | Conda `mamba`（torch 2.1.1+cu118, mamba_ssm 1.1.3） | `mambabird/v5/*` | 后端进程内加载 |

## 2. 后端路由

| 路由文件 | 职责 |
|---|---|
| `routers/recognition.py` | `POST /predict`（上传识别，支持 `model_name` 与多模型对比）、`GET /history`、`GET /{record_id}`、`GET /{record_id}/analysis` |
| `routers/audio.py`、`audio_windows_api.py`、`audio_features_api.py`、`bird_audio.py` | 音频上传/切片/特征分析 |
| `routers/species.py`、`stats.py`、`system.py`、`auth.py`、`devices.py` | 物种库、统计、系统信息、认证、设备 |
| `routers/model_features_api.py` | 模型特征可视化数据 |

## 3. 前端页面（现有）

| 路由 | 组件 | 说明 |
|---|---|---|
| `/overview` | `Overview.vue` | 总览 |
| `/recognize` | `Recognize.vue` | **识别页：已有模型下拉 + “多模型对比”开关 + 对比表** |
| `/history` | `History.vue` | 历史记录（含多模型结果） |
| `/species`、`/species/:label` | `Species.vue`、`SpeciesDetail.vue` | 物种库 |
| `/admin/devices`、`/admin/users` | 管理页 |
| `/preview-analysis` | `AnalysisPreview.vue` | 声学分析预览 |

> **不存在“外部验证”页面**（路由表中无 WABAD/外部验证相关视图）。

## 4. 当前注册的两个模型（真实身份）

配置来源：`web_app/model_config.py` → `MODELS`；默认 `DEFAULT_MODEL = "v5_fa2_lnrf"`。

| 注册名 | 显示名 | 真实 checkpoint | SHA256（前 16） | 架构 |
|---|---|---|---|---|
| `v5_fa2_lnrf` | V5-FA2-LNRF（局部非线性频率残差） | `outputs/v5_fa2/runs/V5_FA2_LNRF_seed42_m0lnrf_s42_20261123_163105/checkpoints/best.pt` | `aabcbd0bde93…` | **M0 + LNRF，固定头部裁剪（A42）** |
| `v5_m0_specaug` | V5-M0-SpecAug（AudioMamba 基础对照） | `outputs/v5_raw_pipeline_ab/runs/v5_182cls_m0-specaug-headraw_s42_20261123_135156/checkpoints/best.pt` | `5f2cb4ac8c67…` | M0 + SpecAugment（A′） |

### ⚠ 关键结论

**系统里的“FA2”是 A42（固定头部裁剪的对照模型），不是最终推荐的 B42（随机裁剪）。**
B42 的 SHA256 为 `171038164da3b21e5a6d9667381856422bbf70827d2cd49fdbf027833e66b89b`，
当前注册表**没有**它。因此“系统默认模型 = 最终模型”这一说法目前**不成立**，必须先接入 B42。

## 5. 模型注册/加载/推理机制

| 环节 | 实现 | 位置 |
|---|---|---|
| 注册 | `MODELS` 字典，字段 `display_name/checkpoint/experiment_yaml/metadata_csv/build/extra` | `web_app/model_config.py` |
| 加载 | `SingleModel._do_load()`：读 checkpoint + 实验 YAML + 训练元数据 → 按 `build` 分支构建 → `load_state_dict` → `.to(device)` | `backend/services/model_service.py` |
| build 分支 | `bird_sound_classifier` / `legacy_audiomamba` / `topology_fusion` / `v5_m0` / `v5_fa2` | 同上 |
| 单模型推理 | `predict()`：5 s 窗、hop 2.5 s、逐窗 softmax、**概率算术平均**、Top-5 | 同上 |
| 多模型对比 | `predict_compare()`：对 `model_names` 逐个调用 `predict()`，各带 `inference_ms` | 同上 |
| 设备 | `DEVICE="auto"` → 有 CUDA 用 cuda | `model_config.py` |

## 6. 音频预处理

| 步骤 | 实现 |
|---|---|
| 解码 | `soundfile.read` → 多声道取均值 → float32 |
| 重采样 | `librosa.resample(orig_sr=sr, target_sr=self.sample_rate)`，采样率来自实验 YAML 的 `data.sample_rate`（32 kHz） |
| 切窗 | `WINDOW_SECONDS=5.0`、`HOP_SECONDS=2.5`；不足 5 s 补零；最后一窗对齐到 `len-n` |
| 特征 | 模型内部 `frontend`（LogMel 128/1024/320/1024），**不在服务层** |

> 注意：系统用的是**滑窗+概率平均**（长音频得到多个重叠窗），与论文/报告中“五窗口等间隔（0/25/50/75/100%）”**不是同一协议**。

## 7. 结果展示

- 单模型：`top5` + 分窗结果 + `inference_ms` + `hardware/device`；
- 多模型：对比表（模型 / Top-1 / 置信度 / 耗时），可切换查看各模型详情；
- 历史记录保存 `model_name`/`display_name`（切换模型不影响旧记录展示）。
