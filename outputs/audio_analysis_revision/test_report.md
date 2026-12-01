# 音频分析模块重构 — 测试报告

日期：2026-11-23 ｜ 环境：Windows 10 / conda `mamba` / torch 2.1.1+cu118 / RTX 4060 Laptop ｜ 未重训、未改 checkpoint

---

## 1. 测试音频

| 文件 | 时长 | 采样率 | 用途 |
|---|---|---|---|
| `comsan__XC721325.ogg` | 18.55 s | 32 kHz | 主用例（单次鸣叫 + 长静默） |
| `comkin1__XC397189.ogg` | 6.69 s | 32 kHz | 短音频（2 个窗口） |
| `grewar3__XC182937.ogg` | 123.00 s | 32 kHz | 长音频（49 个窗口） |

---

## 2. 功能测试

| # | 检查项 | 结果 | 依据 |
|---|---|---|---|
| 1 | STFT / Log-Mel 切换 | ✅ | 截图 `01_main_stft.png`、`02_logmel.png`（同一页面切换） |
| 2 | 频谱清晰 | ✅ | 关闭 `progressive` 后热图满幅渲染；0–16 kHz 线性轴 |
| 3 | 两视图时间轴一致 | ✅ | 同一 `times` 数组 / 同一 `duration`，x 轴标签一致 |
| 4 | 识别时间轴对应真实窗口 | ✅ | 7 窗 = ceil((18.546−5)/2.5)+1，起止 0–5 / 2.5–7.5 / … / 13.546–18.546 |
| 5 | Top-5 数据正确 | ✅ | 与 `/api/audio/windows` 返回逐窗 top5 完全一致（同一响应） |
| 6 | 双模型对比正确 | ✅ | 逐窗比较，7/7 一致；第 3 窗 woosan 24% 标为"低分需复核" |
| 7 | 点击窗口片段播放 | ⚠️ 仅上传文件场景 | 浏览器 Web Audio 本地切片；预览页无真实 File 时按钮不出现 |
| 8 | 高级特征不影响预测 | ✅ | 特征接口独立，`eval + no_grad`；回归见第 4 节 |
| 9 | 原有波形/RMS/识别正常 | ✅ | 波形在 B 区、RMS 在 E 区；预测回归全等 |
| 10 | 不同宽度显示 | ⚠️ 部分验证 | 1440 px 下正常；组件用 flex/grid + `minmax()`，未在 1024/1920 实测 |

---

## 3. 接口测试

| 接口 | 结果 |
|---|---|
| `POST /api/audio/analyze`（ogg） | 200；返回 `waveform/logmel/logmel_freq_bins/logmel_time_frames/rms/rms_time/fft/stft/mel_params/acoustics` |
| `POST /api/audio/windows` | 200；`config={window_seconds:5.0,hop_seconds:2.5}`，两模型各 7 窗，`inference_ms` 分别为 739.1 / 56.2 ms（首次，含预热） |
| `POST /api/audio/features`（FA2） | 200；426 KB；`kind=fa2`；β=2.5157；logits `max|Δ|=0` |
| `POST /api/audio/features`（M0） | 200；142 KB；`kind=m0`；logits `max|Δ|=0` |
| 序列化 | `TypeAdapter(dict)`、`json.dumps(allow_nan=False)` 均通过（无 ndarray 泄漏） |
| 完整应用启动 | ⚠️ 本机 PostgreSQL 不可用 → `lifespan` 失败；分析类接口不依赖数据库，已用临时服务验证 |

---

## 4. 预测回归（同一 checkpoint / 音频 / 窗口）

```
comsan/XC721325.ogg  M0  comsan 0.596479  → comsan 0.596479  ✅
comsan/XC721325.ogg  FA2 comsan 0.699031  → comsan 0.699031  ✅
comkin1/XC397189.ogg M0  comkin1 0.859448 → comkin1 0.859448 ✅
comkin1/XC397189.ogg FA2 comkin1 0.826765 → comkin1 0.826765 ✅
grewar3/XC182937.ogg M0  grewar3 0.513249 → grewar3 0.513249 ✅
grewar3/XC182937.ogg FA2 grewar3 0.516161 → grewar3 0.516161 ✅

Top-5 逐项一致 = True ｜ checkpoint SHA256 未变 = True
```

---

## 5. 性能

| 项 | 值 |
|---|---|
| 分析 + 双模型（含首次预热） | 1400–2600 ms |
| 单模型耗时（同次推理内测量） | FA2 1100–2500 ms（首次）/ M0 50–80 ms |
| 频谱切换 | 前端即时 |
| 高级诊断（展开时一次） | M0 141 KB / FA2 425 KB，约 90–270 ms |
| 普通识别请求新增开销 | **0**（未增加推理调用） |

---

## 6. 类型检查与构建

- `vue-tsc --noEmit`：**8 个错误**，与改动前基线完全相同（`ResultPanel` 的 `display_name`、`Overview` 的 `textAlign`、`Recognize`/`History` 的图标类型），无新增。
- 因此 `npm run build`（先跑 vue-tsc）在改动前即失败；开发模式（vite dev）不受影响。
- 截图使用 `vite dev` + 无头 Chrome（CDP）完成，未执行生产构建。

---

## 7. 未完成 / 限制（如实说明）

1. **窗口试听**只在"有上传文件"的识别页可用；历史记录页没有原文件对象，不显示试听按钮（未新增音频流接口）。
2. **宽度自适应**只验证了 1440 px；组件为流式布局，但未逐档实测。
3. **完整应用**因本机 PostgreSQL 连接失败无法启动，故用只挂载分析路由的临时服务验证；数据库、鉴权、历史记录链路本次未跑通（代码未改动这些部分）。
4. 高级诊断的 M0/FA2 图**可读性有限**（M0 是 128×501 的高维特征，FA2 残差单侧），因此放在折叠区并配数值统计，不放在主界面。
5. `grewar3`（123 s）的窗口表有 49 行，页面会较长；未做分页。
