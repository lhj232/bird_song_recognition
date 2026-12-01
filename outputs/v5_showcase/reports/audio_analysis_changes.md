# 音频分析模块修改说明

修改时间：2026-11-23 ｜ 范围：音频分析（基础频谱 + V5 模型特征可视化）｜ **不涉及训练、checkpoint、识别路径**

---

## 1. 文件清单

### 新增（5 个）

| 文件 | 作用 |
|---|---|
| `web_app/backend/services/audio_spectra.py` | 与模型同源的 Log-Mel、真正的 FFT 平均幅度谱、STFT 线性频谱、RMS |
| `web_app/backend/services/model_features.py` | V5-M0 的 Mamba 时序特征、V5-FA2 的 LNRF 三联特征（真实 forward + 一致性校验） |
| `web_app/backend/routers/model_features_api.py` | `GET /api/recognition/{id}/features?model=&window=`（自动发现注册） |
| `web_app/frontend/src/components/ModelFeatureCharts.vue` | 模型特征面板（模型选择 + 窗口选择 + M0/FA2 图表 + β 统计） |
| `outputs/v5_showcase/scripts/*.py` | 可复现脚本（特征、选样、出图、回归、补丁） |

### 修改（4 个，均已备份）

| 文件 | 改动 | 备份 |
|---|---|---|
| `web_app/backend/services/audio_service.py` | `_logmel()` 改为复用 `audio_spectra`（模型同源参数）；`_rms_curve()` 增加时间轴；`analyze()` 追加 `mel_params / fft / stft / rms_time` 字段（**旧字段名与语义保持不变**） | `outputs/v5_showcase/backups/audio_service.py.bak` |
| `web_app/frontend/src/components/AnalysisCharts.vue` | Log-Mel 改用真实 Hz 轴 + 固定 dB 色标 + 连续色带 + 高容器；新增 FFT 曲线图与 STFT 热图；波形/RMS 保留 | `.../AnalysisCharts.vue.bak` |
| `web_app/frontend/src/api/index.ts` | 新增 `URL.recordFeatures` 与 `api.recordFeatures(id, model, window)`；`AudioAnalyzeResponse` 追加可选字段 | `.../index.ts.bak` |
| `web_app/frontend/src/views/History.vue` | 在"音频特征分析"区块下挂载 `<ModelFeatureCharts>`（页签内按需触发） | `.../History.vue.bak` |

> 未修改：`recognition.py` 的识别逻辑、`schemas.py`、数据库、`model_service.py`、`mambabird/v5/**`（模型与 LNRF 代码）、任何 checkpoint。

---

## 2. 关键改动细节

### 2.1 Log-Mel：从"另一套参数"改为"模型同源"

**改动前**（`audio_service.py` 原 L74-85）：

```python
y_res = librosa.resample(y, orig_sr=sr, target_sr=22050)
mel   = librosa.feature.melspectrogram(y=y_res, sr=22050, n_fft=2048, hop_length=512, n_mels=128, power=2.0)
logmel = librosa.power_to_db(mel, ref=np.max)     # 默认 top_db=80，且按本条音频峰值归一
```

**改动后**：

```python
res = audio_spectra.logmel_model(y, sr)           # torchaudio，参数从部署模型的 config_snapshot.yaml 读取
# sample_rate=32000, n_fft=1024, win_length=1024, hop_length=320, n_mels=128, fmin=0, fmax=16000
# AmplitudeToDB(stype="power", top_db=80)  → dBFS（相对 1.0），与 LogMelFrontend 完全一致
```

效果（`comsan/XC721325.ogg`，18.55 s）：

| 项 | 改动前 | 改动后 |
|---|---|---|
| 采样率 | 22,050 Hz | **32,000 Hz** |
| 频率上限 | **11,025 Hz** | **16,000 Hz** |
| n_fft / win / hop | 2048 / 2048 / 512 | **1024 / 1024 / 320** |
| 时间帧（原生） | 799（43 帧/s） | **1,855（100 帧/s）** |
| 前端实际显示列数 | 200（最近邻抽样，步长 4） | **928（时间最大值池化，步长 2）** |
| dB 定义 | `ref=np.max`（每条音频自适应） | **dBFS + top_db=80**（跨音频可比） |

前端渲染同时修正：

- y 轴由"Mel 索引 0–127"改为**真实 Hz**（由 mel 滤波器组反推的 128 个中心频率）；
- x 轴由"按比例反推"改为**真实帧时间**；
- 色标固定为**相对峰值 0 ~ −80 dB**（不再按单文件极值拉伸）；
- 色带由 5 段离散色改为 **11 段连续梯度**；
- 去掉最近邻二次抽样（服务端已按块取最大值池化）；
- 容器高度 260 → **340 px**。

### 2.2 新增 FFT 平均幅度谱（真正的 FFT）

```python
win  = np.hanning(n_fft)                      # n_fft = 2048
spec = np.fft.rfft(seg * win)                 # 单边谱
acc += np.abs(spec) / win.sum()               # 幅度归一化（正弦波幅度≈1）
mag  = acc / n_frames                         # 跨帧平均（50% 重叠）
mag_db = 20*log10(mag / mag.max())            # 0 dB = 最强分量
```

- 横轴 **频率 (Hz)**，0–16,000 Hz（32 kHz 的奈奎斯特频率），分辨率 **15.6 Hz**（2048 点）；
- 纵轴 **幅度 (dB)**，同时返回 `mag_lin`（线性幅度）；
- 18.55 s 音频用于平均的帧数：**578**；
- **与 Log-Mel 的本质区别**：这是线性频率轴上的加窗 FFT，**不做 Mel 滤波、不做对数频率压缩**；Log-Mel 是 mel 频带上的功率谱取对数。两者数值不可互换，图上标题/单位已明确区分。

### 2.3 新增 STFT 频谱图（时间 × 线性频率）

- `n_fft=1024`、`hop=320`、Hann 窗（**与模型 hop 一致**），线性频率轴 0–16 kHz；
- 幅度 dB 相对全图峰值（0 ~ −80 dB）；
- 与 Log-Mel 的区别：**纵轴是 Hz 而非 Mel**，展示频率随时间的连续结构。

### 2.4 V5-M0 特征图（Mamba 时序特征）

提取位置（**未修改模型代码**，只按 `AudioMamba.forward` 的同一顺序调用其子模块）：

```
frontend → (B,1,128,501) → permute/flatten → backbone.input_proj (B,501,128)
        → for blk, norm in zip(bb.mamba_layers, bb.layer_norms): y = blk(norm(x)); x = x + y
        → backbone.final_norm(x)            ← **在此取特征 (B,501,128)**
        → mean(dim=1) → classifier_head → logits
```

- 展示：128 通道 × 时间帧的热图（时间方向最大值池化到 ≤160 帧）；
- 显示时可选**逐通道 z-score**（面板上明确标注；原值不改变）；
- 另给"各通道均值/标准差"与"各帧平均激活"两条曲线；
- **一致性校验**：用同一路径重算 logits，与 `model(x)` 比对，实测 `max|Δ| = 0.0e+00`。

### 2.5 V5-FA2 特征图（LNRF 三联图）

计算式（全部来自真实模块）：

```
Z  = (X − μ) / σ                                     # μ,σ 为 checkpoint 内 buffer
U  = GELU(Conv2d(1→8, k=(5,1), pad=(2,0), replicate)(Z))
R  = Conv2d(8→1, k=(1,1))(U)
X' = X + β·R                                          # ← 残差贡献 β·R 与增强后特征
```

- **A. 原始 Log-Mel `X`**（dBFS，窗口内）；
- **B. LNRF 残差贡献 `β·R`**：以 0 为中心的对称色标（±max(|负|,|正|)），并标注实测 min/max；
- **C. 增强后 `X' = X + β·R`**；
- 三图共用同一窗口、同一时间轴、同一 Mel 频带轴；
- 参数面板显示 `β / μ / σ / LNRF 响应均值与标准差 / 残差 RMS / 残差-输入范数比`；
- **一致性校验**：用 `X'` 重跑主干再与 `model(x)` 比对，实测 `max|Δ| = 0.0e+00`；同时 `X' − (X + β·R) ≡ 0`。

### 2.6 窗口对齐

- 基础图（波形/Log-Mel/FFT/STFT/RMS）覆盖**整段音频**；
- 模型特征图只对应**实际送入模型的 5 s 窗口**，标题明确写"窗口 k：start–end s"；
- 新增窗口选择下拉（窗口编号 + 起止时间），切换后同步刷新全部模型特征图；
- 窗口划分与识别服务完全一致：`WINDOW_SECONDS=5.0` / `HOP_SECONDS=2.5`，末尾不足一窗补零。

---

## 3. 性能与开销

| 项 | 实测 |
|---|---|
| 基础分析（波形+Log-Mel+FFT+STFT+RMS，18.55 s 音频） | 亚秒级（含解码） |
| M0 特征提取（1 个 5 s 窗口） | 首次 ~266 ms（含 CUDA 预热），后续 ~50–90 ms |
| FA2 特征提取（1 个 5 s 窗口） | ~88 ms |
| 中间特征 JSON 体积 | M0 `map` ≈ 131 KB；FA2 三图 ≈ 424 KB |
| 普通识别请求 | **无新增开销**（特征接口独立，按需触发） |

---

## 4. 回滚方式

```powershell
Copy-Item D:\Projects\MambaBird\outputs\v5_showcase\backups\audio_service.py.bak `
          D:\Projects\MambaBird\web_app\backend\services\audio_service.py -Force
Copy-Item D:\Projects\MambaBird\outputs\v5_showcase\backups\AnalysisCharts.vue.bak `
          D:\Projects\MambaBird\web_app\frontend\src\components\AnalysisCharts.vue -Force
Copy-Item D:\Projects\MambaBird\outputs\v5_showcase\backups\index.ts.bak `
          D:\Projects\MambaBird\web_app\frontend\src\api\index.ts -Force
Copy-Item D:\Projects\MambaBird\outputs\v5_showcase\backups\History.vue.bak `
          D:\Projects\MambaBird\web_app\frontend\src\views\History.vue -Force
# 新增文件可直接删除（audio_spectra.py / model_features.py / model_features_api.py / ModelFeatureCharts.vue）
```

---

## 5. 生效方式

- **后端**：需要重启 uvicorn（新模块 `audio_formats.py`、`model_features_api.py`、`audio_spectra.py`、`model_features.py` 才会被导入；`main.py` 的路由自动发现只在启动时执行一次）。
- **前端**：`vite dev` 会自动热更新；若是生产构建，需要重新 `npm run build`。
- 数据库中已有记录**无需重新识别**即可查看新图（分析数据是按需从原始音频重算的）。
