# 为什么"新加的图一个都没有" — 代码级定位与修复（第 3 轮）

时间：2026-11-23 22:35–22:55

---

## 1. 结论：**代码确实加了，但只加在了历史页；识别页用的是另一份内联实现**

| 检查 | 结果 |
|---|---|
| `AnalysisCharts.vue` 是否含新图 | ✅ 含 `FFT 频谱`2 处、`STFT 频谱图`2 处、`fftEl`/`stftEl`/`heatOption` 各 3 处（15.6 KB，20:58 修改） |
| `History.vue` 是否挂载新组件 | ✅ `ModelFeatureCharts` 2 处（模板 + import） |
| `ModelFeatureCharts.vue` | ✅ 存在（14.2 KB） |
| `api/index.ts` | ✅ 有 `recordFeatures`（URL + 方法） |
| 后端 `audio_service.analyze` | ✅ 返回 `fft / stft / mel_params / rms_time` |

**但**关键发现：

```
Recognize.vue（识别页）  →  **没有 import AnalysisCharts**（旧代码：自己内联了一套
                             波形 / Log-Mel / RMS 三张图，约 240 行重复实现，
                             用的是旧参数、没有 FFT/STFT、也没有模型特征）
History.vue（历史详情抽屉）→  使用 AnalysisCharts 组件 ← 我之前的改动只影响这里
```

所以：**新图确实写进了代码，但识别页根本没有引用那个组件** —— 你在识别页看到的是它自己的旧图。

运行时也排除了"服务没更新"：
- vite dev（5173）返回的 `AnalysisCharts.vue` 模块含 `FFT 频谱` / `STFT 频谱图` / `fftEl`；
- 后端 `POST /api/audio/analyze` 实测返回 `fft(1025 bins) / stft(129×464) / mel_params(32000,1024,320,16000)`。

---

## 2. 已修复

### 2.1 识别页改为共用组件

`web_app/frontend/src/views/Recognize.vue`：

```diff
-            <div class="viz-block"><h4>波形</h4> ... </div>       ← 内联旧实现（3 张图）
-            <div class="viz-block"><h4>Log-Mel 频谱</h4> ... </div>
-            <div class="viz-block"><h4>RMS 能量</h4> ... </div>
+            <AnalysisCharts :analysis="analysis" />                ← 波形/Log-Mel/FFT/STFT/RMS
+            <ModelFeatureCharts v-if="analysis" :file="file" />    ← M0 / FA2 模型特征
```

并新增两行 import。识别页现在与历史页共用同一套图表实现。

### 2.2 新增"上传文件即取特征"接口（识别页没有记录 ID）

- 新文件 `web_app/backend/routers/audio_features_api.py` → `POST /api/audio/features`（multipart: file/model/window，免登录，与 `/api/audio/analyze` 同级）
- `model_features.py` 新增共享入口 `windows_for()` / `run_extraction()`，两个路由（文件版、记录版）返回结构完全一致
- `api/index.ts` 新增 `api.audioFeatures(file, model, window)`
- `ModelFeatureCharts.vue` 支持 `file` 属性（有 file 时自动加载一次，无需点按钮）

### 2.3 历史页条件渲染修正

原来 `<p v-else>` 被我的插入挤到 `ModelFeatureCharts` 之后，语义错位。已改为：

```vue
<template v-if="analysis">
  <AnalysisCharts :analysis="analysis" />
  <ModelFeatureCharts :record-id="detail.id" />
</template>
<p v-else class="muted small">点击右上角按钮，查看波形、Log-Mel、FFT/STFT 频谱与模型特征。</p>
```

---

## 3. 验证

| 项 | 结果 |
|---|---|
| 路由注册 | `/api/audio/analyze`、**`/api/audio/features`**、`/api/recognition/{id}/features` 均在（总 28 条） |
| `POST /api/audio/features`（进程内真实调用） | FA2：**426 KB**、`kind=fa2`、窗口 12.5–17.5 s、7 个窗口、logits Δ=0；M0：**142 KB**、`kind=m0`、Δ=0 |
| `vue-tsc` | 改前 8 个错误 → 改后仍 **8 个**（同一批既有错误，无新增） |
| 识别结果 | 未触及推理路径；此前的回归测试仍是 Top-1/Top-5/概率完全一致 |

---

## 4. 你现在需要做的两件事

1. **重启后端**（新增了 `/api/audio/features` 路由，进程不重启不会加载）：
   ```powershell
   cd D:\Projects\MambaBird\web_app
   uvicorn backend.main:app --host 0.0.0.0 --port 8000
   ```
2. **刷新浏览器**（Ctrl+F5）。vite dev 有 HMR，但模板级改动偶尔需要硬刷新。

之后在**识别页**：选文件 → 点「特征分析」→ 应依次出现
波形 → **Log-Mel（mel 频带轴，到 16 kHz）** → **FFT 频谱（0–16 kHz 线性轴）** → **STFT 频谱图** → RMS → **模型特征分析面板**（含模型/窗口选择、M0 热图或 FA2 三联图 + β 统计）。

---

## 5. 遗留说明（如实）

- `Recognize.vue` 里那 240 行内联绘图代码**没有再删除**（`noUnusedLocals: false`，不影响编译），但它们引用的 DOM 已不存在，`setOption` 会变成空操作；`renderAnalysis()` 仍会在 analysis 变化时跑一遍解析（几毫秒级浪费，无功能影响）。
- 识别页的模型特征面板需要先有 `analysis`（即先点一次「特征分析」），因为它需要音频时长来算窗口列表。
- 若音频 > 5 s，面板里可用"窗口"下拉切换；切换会重新调用 `/api/audio/features`。
