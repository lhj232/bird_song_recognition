# 音频分析模块审计报告（Log-Mel 不清晰的真因）

审计时间：2026-11-23 ｜ 对象：`D:\Projects\MambaBird` 现有音频分析模块 ｜ 方式：只读读代码 + 实测数据

---

## 0. 一句话结论

**Log-Mel 图"糊"的主因不是配色，而是后端用了和模型完全不同的分析参数**：
`22050 Hz / n_fft=2048 / hop=512`（模型是 `32000 Hz / n_fft=1024 / win=1024 / hop=320 / n_mels=128 / fmax=16000`），
所以图上**根本看不到 11–16 kHz**（模型却看得到），时间分辨率也只有模型的 1/2.3；
前端再把 128×T 的矩阵**降采样到约 200×128 且用最近邻抽样**，第二次丢细节。

---

## 1. 现有链路（真实代码位置）

```
前端 Recognize.vue / History.vue
        │  api.recordAnalysis(recordId)  →  GET /api/recognition/{id}/analysis
        ▼
backend/routers/recognition.py L471-494  record_analysis()
        │  asyncio.to_thread(audio_service.analyze, Path(stored_path), filename)
        ▼
backend/services/audio_service.py
        ├─ load_audio()          soundfile 读取 → 单声道 float32（保留原始采样率）
        ├─ _downsample_waveform() 降到 2000 点
        ├─ _logmel()  L74-85     **librosa.resample → 22050 Hz**
        │                        melspectrogram(n_fft=2048, hop=512, n_mels=128, power=2.0)
        │                        power_to_db(ref=np.max)（默认 top_db=80）
        ├─ _rms_curve()           frame_length=2048, hop=512 → 再降到 1000 点
        └─ analyze()             返回 {info, waveform, logmel(128×T), rms,
                                     logmel_freq_bins, logmel_time_frames}
        ▼
前端 components/AnalysisCharts.vue
        ├─ toMatrix()  统一成 [mel][time]
        ├─ L207-210    tStep = ceil(T/240), fStep = ceil(F/128)  ← **最近邻降采样**
        ├─ heatmap     category 轴（x 是"秒"标签，y 是 Mel 索引 0..127）
        └─ visualMap   min/max 取**本条音频自身极值**，5 段色带
```

---

## 2. 逐项核对（对应任务第二节的 10 个检查点）

| # | 检查项 | 实测结论 | 严重度 |
|---|---|---|---|
| 1 | 图像分辨率过低 | 容器 260 px 高却要显示 128 个 Mel 行（≈2 px/行）；`useECharts.ts` 用 `echarts.init(dom)` **未指定 devicePixelRatio**，高分屏/缩放后发虚 | 中 |
| 2 | 前端容器压缩/拉伸 | `.viz.tall { height: 260px }` 固定高、宽度 100%，无固定宽高比；长音频（18.5 s）横向被拉长、纵向被压扁 | 中 |
| 3 | 时间帧数不足 | 后端 22050/512 ≈ **43 帧/s**；模型 32000/320 = **100 帧/s**。18.5 s：分析 797 帧 vs 模型 1852 帧 | **高** |
| 4 | Mel 频率轴是否正确 | 频轴上界是 22050/2 = **11,025 Hz**，而模型 fmax=**16,000 Hz** → 11–16 kHz 整段不存在于图中（鸟类高频鸣声密集区） | **高（最严重）** |
| 5 | 不合理的 dB 归一化 | `power_to_db(ref=np.max)` 默认 `top_db=80`；前端 `visualMap.min/max` 又取**本音频极值** → 每条音频色阶不同、弱结构被压到最暗端 | 高 |
| 6 | 幅度谱/功率谱/dB 混用 | 后端 `power=2.0` → `power_to_db`（功率→dB，10log10）；**标题写"Log-Mel 频谱"但 Y 轴是 Mel 索引**；不存在真正的 FFT 幅度谱图 | 中 |
| 7 | 色彩范围过大/过小 | 5 段线性色带 `#0b211a→#1d5a43→#5aa98a→#fbf1d9→#d9a441`，最暗色与卡片底色接近，弱信号区看起来"糊成一片" | 中 |
| 8 | 错误插值/缩放/压缩 | ECharts heatmap 每格 1 个值、无 `progressive`，25k+ 单元格；前端**最近邻抽样**（`m[fi*fStep][ti*tStep]`）会丢瞬态 | 中 |
| 9 | 坐标轴与刻度 | x 轴用 `(ti*tStep/T)*duration` **比例反推**时间（非 `frames_to_time`）；y 轴是 0–127 的 Mel 索引而非频率；无单位标注 | 中 |
| 10 | 是否与训练参数一致 | **不一致**：分析 22050/2048/512 vs 模型 32000/1024/1024/320 | **高（根因）** |

---

## 3. 实测证据（同一文件 `comsan/XC721325.ogg`，18.5 s）

| 项 | 现有分析管线 | V5 模型实际输入 |
|---|---|---|
| 采样率 | 22,050 Hz（重采样） | 32,000 Hz |
| n_fft / win | 2,048 / 2,048 | 1,024 / 1,024 |
| hop | 512 | 320 |
| n_mels | 128 | 128 |
| 频率上限 | **11,025 Hz** | **16,000 Hz** |
| 时间帧数（18.5 s） | 797 | **1,852** |
| dB 参考 | `ref=np.max`，top_db=80 | `AmplitudeToDB`（相对 1.0，绝对 dBFS） |

**结论**：现有 Log-Mel 图**不是模型看到的特征**，两者在频率范围与时间分辨率上都不同；
用户看到的"糊"主要是"高频被截 + 时间被压 + 前端二次抽样 + 色阶按单文件自适应"四者叠加。

---

## 4. V5 模型与 LNRF 的真实数据流（审计结果，供特征可视化用）

### 4.1 V5-M0-SpecAug（`mambabird/v5/specaugment.py::SpecAugModel`）

```
waveform (B,160000)
  → LogMelFrontend        (B,1,128,501)     n_mels=128, n_fft=1024, hop=320, fmin=0, fmax=16000, sr=32000
  → SpecAugment（仅 self.training）→ eval 时关闭
  → AudioMamba.forward     permute(0,3,1,2) → view(B,501,128) → input_proj Linear(128→128)
  → 4 × [ LayerNorm → SelectiveSSMBlock → x = x + y ]      ← 可提取每层输出 (B,501,128)
  → final_norm → dropout → mean(dim=1) → classifier_head Linear(128→182)
```

**可提取的中间特征**：`mamba_layers[i]` 之后的残差和 `x_i ∈ R^{B×501×128}`（最后一层 `x_4` 即 pooled 之前的主干输出）。
审计确认：`mambabird/v5/models.py::audiomamba_hidden()` 已提供 `block_out_hook` 接口，但**它返回的是 block 输出 `y` 而非残差和**；
本任务将按 `models.py` 的同一顺序自行循环调用 `model.backbone` 的内部模块（**不改模型代码**），并对 logits 做一致性校验。

### 4.2 V5-FA2-LNRF（`mambabird/v5/freq_nonlinear.py`）

```
X (B,1,128,501)
  → Zn(X): norm="fixed" → (X − μ)/σ          μ=−23.422598, σ=20.915640（checkpoint 内 persistent buffer）
  → local: Conv2d(1→8, k=(5,1), pad=(2,0), padding_mode="replicate")
  → GELU
  → out:   Conv2d(8→1, k=(1,1))
  → R = out(·)      （零初始化，训练后非零）
  → X' = X + β·R    β 为可学习标量（实测 ~2.5164 @ seed42 best）
  → 之后与 M0 完全相同（input_proj → 4×Mamba → …）
```

**可提取量**（全部为真实前向中间结果）：
- `X`：进入 LNRF 前的 Log-Mel（= SpecAugment 之后）
- `R`：1×1 collapse 输出（未乘 β）
- **残差贡献 `β·R`**（乘 β，正是加到主干的量）
- `X' = X + β·R`：增强后特征
- `μ, σ, β`：来自 checkpoint

---

## 5. 影响面与风险

| 风险 | 说明 |
|---|---|
| 修改 `audio_service._logmel` 会改变 `/api/audio/analyze` 与 `/{id}/analysis` 的 `logmel` 数值 | **不影响识别**：识别走 `model_service.predict → frontend(waveform)`，与 `audio_service` 无关（已核对 `model_service._do_load` 与 `predict` 全部使用模型自带 frontend） |
| 响应体积 | 128×1852 的二维数组 ≈ 24 万浮点；需降采样或分块传输 |
| 中间特征提取开销 | M0 需一次完整前向（≤50 ms/窗）；FA2 需一次前向 + 4 个小张量；仅在用户展开"模型特征"时触发 |

---

## 6. 修复方案（本次实施）

1. **分析参数与模型对齐**：新增 `backend/services/audio_spectra.py`，从**当前部署模型**的 `config_snapshot.yaml` 读取真实前端参数（不写死），
   用 `torchaudio` 复刻 `LogMelFrontend` 得到与模型**逐位同源**的 Log-Mel（dBFS，非 `ref=np.max`）。
2. **新增真正的 FFT 平均幅度谱**：Hann 窗、单边谱、1024 点 FFT、50% 重叠、跨帧平均；同时给出线性幅度与 dB，独立于 Log-Mel。
3. **新增 STFT 线性频率谱图**（横轴时间、纵轴 Hz），与 Log-Mel（纵轴 Mel）严格区分。
4. **前端重绘**：固定色标范围（相对峰值 −80~0 dB）、色带改为连续多段（magma 风格）、y 轴显示真实 Hz、x 轴用真实帧时间、
   提高容器高度、`devicePixelRatio` 显式设置、去掉最近邻二次抽样（改为按块取最大值/均值）。
5. **新增模型特征接口**（新路由，自动发现，不改既有识别接口）：`GET /api/recognition/{id}/features?model=&window=`
6. **新增前端组件** `ModelFeatureCharts.vue`：模型选择 + 窗口选择 + M0/FA2 各自图表 + beta 统计。
7. **回归**：改动前后对同一音频/同一窗口/同一 checkpoint 比对 Top-1/Top-5/概率。

> 显示用的归一化与配色**只在展示层**使用；模型推理路径（`model_service.predict`）与 `LogMelFrontend` 均不改动。
