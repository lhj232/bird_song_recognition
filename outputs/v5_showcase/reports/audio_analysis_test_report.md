# 音频分析模块升级 — 功能与回归测试报告

测试时间：2026-11-23 ｜ 测试音频：`comsan/XC721325.ogg`（18.55 s）、`comkin1/XC397189.ogg`（6.69 s）、`grewar3/XC182937.ogg`（123.00 s）

---

## 1. 结论

| 检查项 | 结果 |
|---|---|
| Log-Mel 与模型参数一致 | ✅ 32000/1024/1024/320/128/0–16000，参数来自部署模型 `config_snapshot.yaml`（`source=config_snapshot.yaml:v5_m0_specaug`） |
| FFT 是真 FFT（非改名） | ✅ Hann 窗、2048 点、单边谱、578 帧平均、15.6 Hz 分辨率、0–16 kHz |
| STFT 时间轴正确 | ✅ 0–18.54 s（与音频时长一致），线性频率轴 0–16 kHz |
| M0 特征来自真实 Mamba 输出 | ✅ 本次提取 `backbone.mamba_layers[3]` 残差和 → `final_norm`；logits `max|Δ| = 0.0e+00` |
| FA2 特征来自真实 LNRF | ✅ `model.lnrf` 的 `normalize/local/out/beta`；logits `max|Δ| = 0.0e+00` |
| 残差正确乘 β | ✅ `X' − (X + β·R) = 0`（独立复算） |
| 增强后特征满足残差公式 | ✅ 同上 |
| 模型窗口时间与标注一致 | ✅ 特征图标题与窗口选择器均显示真实起止秒 |
| **预测结果是否变化** | ✅ **完全未变**（3 文件 × 2 模型，Top-5 与概率逐位一致） |
| checkpoint 是否变化 | ✅ 两个 SHA256 均与改动前一致 |
| 前端是否引入新编译错误 | ✅ 改前 8 个 `vue-tsc` 错误，改后仍 8 个（唯一差异是同一处既有错误的行号位移） |

---

## 2. 基础音频图测试

### 2.1 Log-Mel

| 音频 | 帧数（显示） | 频带数 | 频率上限 | dB 范围 |
|---|---:|---:|---:|---|
| XC721325 (18.55 s) | 928 | 128 | 16,000 Hz | 峰值 35.0 ~ −45.0 dBFS |
| XC397189 (6.69 s) | 334 | 128 | 16,000 Hz | — |
| XC182937 (123.0 s) | 1200（池化） | 128 | 16,000 Hz | — |

- 时间轴：0 → 音频时长（实测 0.00 ~ 18.54 s，误差 < 1 帧）；
- 频率轴：由 mel 滤波器组反推的 128 个中心频率，实测 31 Hz ~ 15,539 Hz；
- 色标：固定"相对峰值 0 ~ −80 dB"，不同音频可直接比较。

### 2.2 FFT 平均幅度谱

| 项 | 值 |
|---|---|
| n_fft | 2,048（分辨率 15.6 Hz） |
| 窗函数 | Hann，50% 重叠 |
| 平均帧数 | 578（18.55 s 音频） |
| 频点 | 1,025（0 ~ 16,000 Hz，单边） |
| 纵轴 | 幅度 dB，0 dB = 全谱最强分量 |
| 观察到的真实特征 | `XC721325` 在 ~5.2 kHz 有清晰窄峰；~14.9 kHz 以上能量骤降（**源音频带宽限制，非绘图错误**） |

### 2.3 STFT

- 形状：257 频点 × 619 帧（池化后），时间 0 ~ 18.54 s；
- 与 Log-Mel 的差异在图上明确标注（线性 Hz vs Mel 频带）。

### 2.4 波形 / RMS

- 波形保留（2000 点降采样）；
- RMS 曲线改为带真实时间轴（1,158 点 @ 18.55 s），旧字段 `rms` 仍为纯数值数组，前端兼容。

---

## 3. 模型特征图测试

### 3.1 M0（`v5_m0_specaug`）

| 项 | 值 |
|---|---|
| 提取位置 | `backbone.mamba_layers[3]` 残差和 → `backbone.final_norm`（pooled 之前） |
| 原始形状 | 128 通道 × 501 帧（5 s @ 100 帧/s） |
| 显示 | 128 × ≤160 帧（时间最大值池化，步长 4） |
| 一致性 | 重算 logits 与 `model(x)` 的 `max|Δ| = 0.0e+00` |
| 激活统计（窗口 5） | 均值 −0.012、标准差 2.274、绝对值最大 9.75 |

### 3.2 FA2（`v5_fa2_lnrf`）

| 项 | 值 |
|---|---|
| 提取位置 | `model.frontend` 输出 + `model.lnrf`（`normalize/local/out/beta`） |
| β（checkpoint 实值） | **2.5157** |
| μ / σ | −23.4226 / 20.9156 |
| 残差/输入范数比 | 45.7%（窗口 0） / 46.4%（窗口 5） |
| 残差 RMS | 10.33 / 10.36 dB |
| 残差范围（窗口 5） | min **1.87**、max **50.53** → **本窗口残差全为正** |
| 一致性 | `X'` 重跑主干 vs `model(x)`：`max|Δ| = 0.0e+00` |
| 公式校验 | `X' − (X + β·R) = 0.0e+00` |

**如实说明**：本次检查的这两个窗口上，`β·R` **全部为正**（0 个负值），因此"以 0 为中心的发散色标"呈现为单侧（浅粉→红），图上已明确标注"本窗口残差全为正"。这说明当前 LNRF 在该音频上主要表现为**逐 (频带, 时间) 的正向加性偏置**，而不是零均值的带通式滤波。这一点是真实数据结果，未做修饰。

---

## 4. 回归测试（最重要）

### 4.1 预测一致性

| 音频 | 模型 | 改动前 Top-1（概率） | 改动后 Top-1（概率） | Top-5 完全一致 |
|---|---|---|---|---|
| XC721325.ogg | v5_m0_specaug | comsan (0.596479) | comsan (0.596479) | ✅ |
| XC721325.ogg | v5_fa2_lnrf | comsan (0.699031) | comsan (0.699031) | ✅ |
| XC397189.ogg | v5_m0_specaug | comkin1 (0.859448) | comkin1 (0.859448) | ✅ |
| XC397189.ogg | v5_fa2_lnrf | comkin1 (0.826765) | comkin1 (0.826765) | ✅ |
| XC182937.ogg | v5_m0_specaug | grewar3 (0.513249) | grewar3 (0.513249) | ✅ |
| XC182937.ogg | v5_fa2_lnrf | grewar3 (0.516161) | grewar3 (0.516161) | ✅ |

- 逐窗结果、窗口数量也完全一致；
- 详细记录：`outputs/v5_showcase/summary/regression_after_viz.json`、`prediction_baseline_before_viz.json`。

### 4.2 checkpoint

| 模型 | SHA256（改动前 = 改动后） |
|---|---|
| v5_m0_specaug | `5f2cb4ac8c67c40681055adf9c045a230876c94dd34f66e39eebc2212794c575` |
| v5_fa2_lnrf | `aabcbd0bde930e6654d5af0972220e0bfbbfb936977b3d6234e470389638b9ee` |

### 4.3 原有功能

| 功能 | 状态 | 依据 |
|---|---|---|
| 单模型识别 | ✅ 未改代码路径 | `model_service.predict` 未被修改；回归测试走同一入口 |
| 双模型对比 | ✅ 未改 | `predict_compare` 与 `/api/recognition/predict` 未修改 |
| 历史记录 | ✅ 未改 | 无数据库变更；`History.vue` 仅新增一个组件挂载 |
| 音频上传 | ✅ 未改 | `audio_service.save_upload` 未修改 |
| 旧分析接口 | ✅ 向后兼容 | `/api/audio/analyze` 与 `/{id}/analysis` 的旧字段（`waveform/logmel/rms/logmel_freq_bins/logmel_time_frames`）全部保留 |

### 4.4 前端编译

- `vue-tsc --noEmit`：**改动前 8 个错误 → 改动后 8 个错误**，无新增；
- 8 个错误均为**既有问题**（`ResultPanel.vue` 的 `display_name`、`Overview.vue` 的 `textAlign`、`Recognize.vue`/`History.vue` 的图标类型），与本次改动无关；
- 提示：项目脚本 `npm run build` 会先跑 `vue-tsc --noEmit`，因此**该命令在改动前就已失败**；开发模式（`vite dev`）不受影响。

---

## 5. 交付图（`outputs/v5_showcase/reports/analysis_v2/`）

| 文件 | 内容 |
|---|---|
| `compare_logmel_before_after.png` | **改进前后 Log-Mel 对比**（同一音频，上=旧 22050 管线，下=新模型同源管线） |
| `XC721325_basic.png` | 波形 / Log-Mel / FFT / STFT（18.55 s，窗口 5 用绿框标出） |
| `XC721325_m0.png` | M0 Mamba 时序特征（窗口 5：12.5–17.5 s） |
| `XC721325_fa2.png` | FA2 三联图（X / β·R / X′，窗口 5） |
| `XC397189_basic.png` / `_m0.png` / `_fa2.png` | 同上（6.69 s，窗口 0） |
| `XC182937_basic.png` / `_m0.png` / `_fa2.png` | 同上（123 s，窗口 38：95–100 s） |
| `figures_manifest.json` | 每个图的数值元数据（形状、参数、一致性差值、β、残差比等） |

> 说明：这些 PNG 是**服务端等价渲染**——使用与前端完全相同的数组、相同的色带、相同的 dB 范围与坐标范围（由 `audio_spectra.py` / `model_features.py` 直接产出）。前端 ECharts 代码按同一套范围与色带绘制，因此视觉一致。**未使用任何伪造数据或示意图。**

---

## 6. 未完成 / 限制（如实说明）

1. **未在浏览器中截图**：本环境无法驱动浏览器渲染 ECharts 画布，故提供的是"同源数据 + 同样色标"的服务端渲染图。前端代码已按相同参数实现，但**最终像素级外观仍需你在浏览器里确认一次**。
2. **后端需重启**才能提供新接口与新字段（当前运行中的 uvicorn 进程是在改动前启动的）。重启后：
   - `GET /api/system/info` 的 `supported_formats` 会包含 ogg；
   - `GET /api/recognition/{id}/analysis` 会返回 `fft` / `stft` / `mel_params`；
   - `GET /api/recognition/{id}/features?model=v5_fa2_lnrf&window=0` 可用。
3. **模型特征接口需要登录 + 记录归属**（沿用 `apply_scope`），未做匿名调试入口。
4. **FFT 分辨率**取 2048 点（15.6 Hz），比模型的 1024 点更细；这是分析视图的刻意选择，已在图标题标注，**不参与推理**。
5. 残差色标为"窗口内对称范围"，跨音频不可直接比色（数值范围已在每张图标题上标出，可按需对齐）。
