# 特征面板简化与"两张小图不显示"的修复（第 4 轮）

时间：2026-11-23 22:55–23:05

---

## 1. 两张小图为什么是空的

**渲染时序问题**，不是数据问题：

```ts
data.value = r          // ← 数据刚赋值
renderM0()              // ← 同一 tick 内立即 setOption
```

此时 Vue 还没把 `<div ref="chEl">` / `<div ref="tpEl">` 渲染出来（它们在 `v-if="data"` 分支里），
`useECharts` 的 `ensure()` 拿到的 `el.value` 是 `undefined` → `setOption` 变成空操作，图永远不出现。

**修复**：赋值后 `await nextTick()` 再绘制（`ModelFeatureCharts.vue` L136）。同时去掉"需要手动点按钮"的流程，面板出现即自动计算。

---

## 2. 文案简化（去掉代码、公式与长说明）

### 删掉的内容

| 原内容 | 处理 |
|---|---|
| `提取位置 backbone.mamba_layers[3] 的残差和 → backbone.final_norm` | 删除 |
| `一致性 logits max|Δ| = 0.0e+0` | 删除 |
| `数据源：AudioMamba 主干：4×[LayerNorm→SSM→残差] 之后、final_norm 之后、mean 池化之前；显示时按通道标准化（(x−μ_c)/σ_c），原值不变` | 删除 |
| `横轴时间帧（126 帧 / 4 时间步每帧），纵轴 128 个特征通道；特征形状原始 128×501，显示时按时间做最大值池化` | 删除 |
| `A. 原始 Log-Mel X（dBFS）` / `B. LNRF 残差贡献 β·R` / `C. 增强后特征 X′ = X + β·R` | 改为「原始特征 / LNRF 修正量 / 修正后特征」 |
| `LNRF 响应强不等于该时域区域对分类有因果贡献…不是注意力图` 长注 | 删除 |
| Log-Mel / FFT / STFT 下方的参数长句（`sr=32000 n_fft=1024 win=1024 hop=320 n_mels=128 fmax=16000 …`） | 改为 `32000 Hz · 0–16 kHz · 128 个频带 · 越亮越强` 等一行短句 |

### 现在的面板文字（全部）

```
模型特征                        [仅展示模型看到的特征，不影响识别结果]
  [模型下拉] [第 N 段 · 起–止 s] [刷新]

M0：  Mamba 时序特征            越亮＝该通道在该时刻响应越强
      各通道强度 / 各时刻强度

FA2： LNRF 强度 β | 修正量 / 原特征 | 修正范围
      原始特征 / LNRF 修正量（蓝＝减弱，红＝增强）/ 修正后特征
```

基础图区也同步缩短：`模型输入特征`、`整段平均`、`时间 × 频率` 三个副标题，
下方各一行 `32000 Hz · 0–16 kHz · 128 个频带 · 越亮越强` / `0–16 kHz · 频率分辨率 16 Hz` / `0–16 kHz · 越亮越强`。

---

## 3. 验证

| 项 | 结果 |
|---|---|
| 两张小图的容器与绘制 | `chEl` / `tpEl` 存在，绘制前 `await nextTick()`（L136） |
| `vue-tsc --noEmit` | **8 个错误**（与改动前基线相同，无新增） |
| 数据接口 | 不变：`POST /api/audio/features`（识别页）、`GET /api/recognition/{id}/features`（历史页），返回结构一致 |
| 自动加载 | 面板出现时自动计算（文件与记录两种场景都自动） |

---

## 4. 生效方式

- **前端**：vite dev 自动热更新，浏览器 **Ctrl+F5** 一次即可。
- **后端**：若还没重启过，需要重启一次以加载 `/api/audio/features`：
  ```powershell
  cd D:\Projects\MambaBird\web_app
  uvicorn backend.main:app --host 0.0.0.0 --port 8000
  ```

---

## 5. 备份

| 文件 | 备份 |
|---|---|
| `ModelFeatureCharts.vue` | `outputs/v5_showcase/backups/ModelFeatureCharts.vue.bak`（上一版） |
| `AnalysisCharts.vue` | `outputs/v5_showcase/backups/AnalysisCharts.v2.vue.bak`（简化前） |
