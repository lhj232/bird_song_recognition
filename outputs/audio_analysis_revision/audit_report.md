# 音频分析模块重构 — 审计报告

日期：2026-11-23 ｜ 对象：`D:\Projects\MambaBird` 音频分析模块 ｜ 方式：读代码 + 实测数据

---

## 1. 现状结构

```
前端
  Recognize.vue（识别页）        ── <AnalysisCharts> + <ModelFeatureCharts>（本轮之前是内联旧图）
  History.vue（历史详情抽屉）    ── 同上
  components/AnalysisCharts.vue  ── 波形 / Log-Mel / FFT / STFT / RMS 五张图垂直堆叠
  components/ModelFeatureCharts.vue ── 单张热图（M0 特征 或 FA2 残差）

后端
  routers/audio.py        POST /api/audio/analyze            → audio_service.analyze
  routers/recognition.py  GET  /api/recognition/{id}/analysis → 同上
                          POST /api/recognition/predict      → model_service.predict_compare
  services/audio_service.py   analyze() = waveform + logmel + rms + fft + stft
  services/audio_spectra.py   模型同源 Log-Mel / FFT 平均谱 / STFT
  services/model_features.py  M0 主干特征、FA2 LNRF 三联量
  routers/audio_features_api.py  POST /api/audio/features（上传文件取特征）
  routers/model_features_api.py  GET  /api/recognition/{id}/features
```

---

## 2. 为什么 Log-Mel 模糊

| # | 原因 | 证据 |
|---|---|---|
| 1 | **早期用错采样率与 FFT 参数**（22050 Hz / n_fft=2048 / hop=512），频率上限只有 11,025 Hz，时间分辨率 43 帧/秒；模型是 32000/1024/1024/320（100 帧/秒，16 kHz） | `audio_service._logmel` 旧实现；已在本系列前几轮改为从模型 `config_snapshot.yaml` 读参数 |
| 2 | **长音频被池化**：服务端为控制 JSON 体积把矩阵压到 ≤800 列（18.5 s → 619 列，123 s → 769 列），块内取最大值 | `audio_spectra.MAX_MEL_COLS=800` |
| 3 | **显示区太矮**：128 个 Mel 带挤在 340 px 高的容器里，每带约 2.6 px | `AnalysisCharts.vue: .viz.tall{height:340px}` |
| 4 | **画布未设 devicePixelRatio**：`echarts.init(dom)` 默认按 CSS 像素渲染，高分屏/缩放时整体发虚 | `utils/useECharts.ts:29` |
| 5 | **热力图用 category 轴逐格绘制**，格子数 = 列数×128（619×128 ≈ 7.9 万），浏览器缩放时先渲染再缩放，产生插值模糊 | `AnalysisCharts.vue heatOption()` |

结论：分辨率本身不是主因，**参数一致性 + 单位面积像素数 + DPR** 才是。

---

## 3. 为什么 STFT 和 Log-Mel 看起来一样

两者是同一份 STFT 幅度的两种投影：

```
STFT 幅度 |X(t,f)|  ──原样显示（线性频率轴）──→ STFT 图
                   └─× Mel 滤波器组 + 取对数──→ Log-Mel 图
```

- 纵轴虽然一个是 Hz、一个是 Mel 带，但 Mel 滤波器在 0–16 kHz 上近似单调映射，**图案形状天然一致**；
- 两者都由同一 hop=320 的时间切片得到，时间轴完全重合；
- 结果：并排两张图传达的是同一条信息（"能量在何时何频段"），只是坐标刻度不同。

---

## 4. 为什么 LNRF 图无法显示 / 内容太少

**(a) 显示不出来 —— 渲染时序 bug**

旧代码：

```ts
data.value = r        // loading 仍为 true
await nextTick()      // 此时模板还停在「正在计算…」
draw()                // 容器不在 DOM → ref 为 undefined → setOption 空操作
```

模板是 `v-if="loading" / v-else`，`loading` 为 true 时图表容器根本不会挂载。
这解释了"三张图和两张小图全部空白"。已在上一轮修正为 `loading=false → nextTick → draw`。

**(b) 显示出来也几乎没内容 —— 数据本身是单侧的**

实测 `comsan/XC721325.ogg` 窗口 5：

| 量 | 实测 |
|---|---|
| β | 2.5157 |
| β·F(X) 最小值 | **+1.87 dB** |
| β·F(X) 最大值 | +50.53 dB |
| 负值占比 | **0 / 64128 = 0%** |
| 全窗口均值 | +8.6 dB |

残差**全部为正**（LNRF 学成了"逐频带正向偏置"），用"以 0 为中心的发散色标"渲染时，
整张图落在色带正半边 → 视觉上是一片浅色，"看起来什么都没有"。
这不是渲染 bug，而是数据性质；必须如实呈现（或改用单侧色标并标注范围）。

**(c) 展示价值低**

三张并列图（X / βF(X) / X′）里，X 与 X′ 肉眼几乎无差别（残差占输入范数 46%，但 dB 域上大多是整体抬升），
信息密度低，且缺少"这对识别意味着什么"的联结。

---

## 5. 重复的图表

| 重复对 | 原因 | 处理 |
|---|---|---|
| Log-Mel ↔ STFT | 同一 STFT 的两种投影，图案几乎相同 | 合并为一个"主频谱区"，视图切换 |
| FFT 平均谱 ↔ STFT | FFT 平均谱 = STFT 沿时间取平均 | FFT 移入"声学指标"折叠区 |
| 波形 ↔ RMS | 都是能量随时间变化 | RMS 折线并入声学指标；波形保留（要叠加识别时间轴） |

5 张图实际只讲 3 件事：**能量随时间**（波形）、**能量随时频分布**（STFT/Log-Mel）、**整体频谱分布**（FFT）。

---

## 6. 值得保留 / 应移到高级区

### 保留在主界面

1. 波形（叠加**识别时间轴**，这是"鸟声识别工具"与"看图工具"的分界线）
2. 主频谱区（STFT 默认 / Log-Mel 切换，共享时间范围）
3. 双模型识别结果（Top-1/Top-5/分数/一致性）
4. 声学指标（时长、采样率、声道、RMS、峰值、静音比例）—— 折叠

### 移到"高级模型诊断"（折叠，默认不展开、不计算）

5. FFT 平均幅度谱（低频价值仍在，但占版面太大）
6. M0 Mamba 时序特征热图（可读性一般，且需要额外一次前向）
7. FA2 LNRF 量（单侧残差，需配数值统计；仅在需要解释模型行为时看）

### 建议不做

- 三张并列的 FA2 图：X 与 X′ 差异肉眼看不出，改为"残差一张 + 数值统计"
- 通道/帧级统计折线：对使用者无决策价值

---

## 7. 现有实现的其它问题

| 问题 | 影响 |
|---|---|
| `/api/recognition/predict` 的 `inference_ms` 只在单模型时写入 | 双模型对比拿不到各自的耗时 |
| 分析接口没有声学指标（峰值、静音比例、质心等） | 无法支撑"声学指标"区域 |
| `WindowResult` 无"两模型是否一致"信息 | 前端需要自己对齐两份 windows 数组（可做，但易错） |
| 页面把所有图一次铺开 | 首屏很长，加载/绘制开销大 |
| 无时间轴联动、无局部放大、无片段试听 | 无法定位"哪一段被识别成什么" |

---

## 8. 结论与实施要点

1. 频谱：**一个区域 + 两个视图（STFT 默认 / Log-Mel）**，共享时间范围与缩放。
2. 增加**识别时间轴**：按真实 `WINDOW_SECONDS/HOP_SECONDS` 读取配置，逐窗标注 M0/FA2 的 Top-1 与一致性。
3. 双模型对比表与 Top-5、分数、耗时（需后端补 per-model `inference_ms`）。
4. 声学指标折叠区（含 FFT 平均谱、峰值、静音比例、过零率、质心、带宽、滚降）。
5. 高级诊断折叠区（按需计算）：M0 特征图 + 数值统计；FA2 残差图 + 数值统计（单侧时如实标注）。
6. 不做 `X′` 并列图（无可读性），改为残差 + 数值。
7. 所有中间特征仍走 eval + no_grad，不改变模型输入与预测结果。
