# 阶段4 执行报告：识别页整合与音频分析统一化

执行时间：2026-11-25 ｜ 项目：`D:\Projects\MambaBird` ｜ 仅修改 Web 系统

---

## 1. 修改前检查结果

| 检查项 | 结果 |
|---|---|
| 页面/路由 | 阶段3 存在 `/compare`、`/models`、`/external-validation` 三个独立页面及菜单 |
| 音频分析入口 | `POST /api/audio/analyze`（**与模型无关**）：返回 waveform / stft / logmel / RMS / info |
| 音频分析组件 | `AnalysisCharts.vue` → `RecognitionTimeline` + `SpectrumViewer` + `AcousticsPanel` + `AdvancedDiagnostics` |
| 分段数据来源 | 识别接口 `results[*].windows`（由适配器产生） |
| Perch 是否返回分段 | **后端已返回**：`PerchMLPAdapter.predict` 逐窗推理并组装 `windows[]` |
| 前端分段表 | `RecognitionTimeline.vue` **硬编码两列** `V5-FA2-LNRF` / `V5-M0-SpecAug`，按 `model.includes('fa2')` / `('m0')` 过滤 |
| 前端频谱 | `SpectrumViewer` 标注 “模型输入（Mel 频带）” |
| 默认模型 | `model_config.DEFAULT_MODEL = v6_fa2_randomcrop`，`/api/system/models` 返回一致 |

**结论**：问题不在推理链路，而在前端展示层——分段表绑定 FA2/M0 两个模型名，导致选择 Perch/Fusion 时表格为空；分析面板把“模型特征”与“音频特征”耦合。

## 2. 修改文件清单

| 文件 | 操作 | 说明 |
|---|---|---|
| `web_app/frontend/src/components/AudioWaveform.vue` | **新增** | 模型无关波形组件（窗口刻度、分段选择） |
| `web_app/frontend/src/components/SegmentTable.vue` | **新增** | 动态模型列的分段结果表 + 选中段 Top-5 |
| `web_app/frontend/src/components/AnalysisCharts.vue` | 重写 | 顺序：波形 → Log-Mel → 分段；移除模型专属诊断面板 |
| `web_app/frontend/src/components/RecognitionTimeline.vue` | **删除** | 旧的硬编码双模型组件 |
| `web_app/frontend/src/components/SpectrumViewer.vue` | 改（文案） | Log-Mel 标注为“统一分析特征，非 Perch 输入” |
| `web_app/frontend/src/views/Recognize.vue` | 重写 | 单模型/多模型入口分离；统一结果区；无标签页 |
| `web_app/frontend/src/views/About.vue` | 重写 | 四部分内容 + 自然绿视觉 |
| `web_app/frontend/src/views/CompareView.vue` | **删除** | 独立比较页下线 |
| `web_app/frontend/src/views/ModelIntro.vue` | **删除** | 独立模型介绍页下线 |
| `web_app/frontend/src/views/ExternalValidation.vue` | **删除** | 外部验证页下线（研究数据保留） |
| `web_app/frontend/src/routers/index.ts` | 改 | 移除三条路由 |
| `web_app/frontend/src/layouts/MainLayout.vue` | 改 | 移除三项菜单 |
| `web_app/frontend/src/api/index.ts` | 改（类型） | `PredictResponse.saved`、`record_id: number \| null` |

**后端未改动**：`recognition.py`、`system.py`、`models_meta.py`、`wabad.py`、适配器、`model_config.py` 均未修改（阶段3 已满足需求）。

## 3. 修改前备份清单与 SHA-256

统一存放于 `outputs/system_model_integration_plan/backups_stage4/`（保留相对路径，含 `backup_manifest.json`、`SHA256SUMS.txt`）：

| 文件 | SHA-256（前 16） | 大小 |
|---|---|---:|
| `views/Recognize.vue` | `8016aff93f3e3a7d` | 22,752 B |
| `views/About.vue` | `fc84988259d8b4ec` | 3,254 B |
| `views/CompareView.vue` | `10881011c24cdf2e` | 5,171 B |
| `views/ModelIntro.vue` | `a8a8ab23a36da57e` | 4,277 B |
| `views/ExternalValidation.vue` | `187e6af3b3df9a26` | 6,185 B |
| `routers/index.ts` | `47f05d3f562e69dd` | 4,015 B |
| `layouts/MainLayout.vue` | `abdeef3c7db3f61d` | 10,811 B |
| `api/index.ts` | `97b24f8fb0fc2879` | 18,981 B |
| `components/RecognitionTimeline.vue` | `58ae5e9bfabc3e04` | 9,497 B |
| `components/AnalysisCharts.vue` | `b726ef2ecef53eb4` | 1,368 B |
| `components/SpectrumViewer.vue` | `f53b2c61add2f6fc` | 5,945 B |

> 本次为**先备份后修改**；`backups_stage3/` 未覆盖。

## 4. 三个页面删除情况

| 页面 | 组件 | 路由 | 菜单 | 残留引用 |
|---|---|---|---|---|
| `/compare` | 已删除 | 已移除 | 已移除 | 无 |
| `/models` | 已删除 | 已移除 | 已移除 | 无 |
| `/external-validation` | 已删除 | 已移除 | 已移除 | 无 |

- 构建产物中已无 `CompareView` / `ModelIntro` / `ExternalValidation` chunk；
- 全量搜索确认无组件引用；
- **保留**：多模型比较功能（识别页内）、`/api/models/metadata`、`/api/wabad/summary`、WABAD 全部研究产物；
- 访问 `/compare` 等旧地址时，SPA 兜底返回 `index.html`，客户端路由重定向到 `/overview`。

## 5. Perch 缺少特征和分段结果的根因

1. **特征**：不是没有数据，而是 `AnalysisCharts` 把“音频特征”与“模型特征”混在一起；`AdvancedDiagnostics`/`AcousticsPanel` 按 Mamba 设计，Perch 场景无对应实现，且 `RecognitionTimeline` 的两列固定为 FA2/M0；
2. **分段**：`RecognitionTimeline` 用 `results.find(r => r.model.includes('fa2'))` 与 `includes('m0')` 取数，Perch 模型 ID 为 `perch_mlp_s42`，无法匹配 → 表格为空、`hasWindows=false`；
3. 后端 `PerchMLPAdapter` / `FusionAdapter` **本来就逐窗推理**并返回 `windows[]`，不存在“只返回整段聚合”的问题。

## 6. 统一音频分析层实现

| 层 | 实现 |
|---|---|
| 音频解码/波形/STFT/Log-Mel | 后端 `POST /api/audio/analyze`（模型无关，一次调用） |
| 波形与窗口刻度 | `AudioWaveform.vue`（仅依赖 analysis + windows 时间轴） |
| Log-Mel 可视化 | `SpectrumViewer.vue`（标注“统一分析特征，非 Perch 输入”） |
| 滑窗分段 | `SegmentTable.vue`（动态模型列，按窗口索引对齐） |
| 模型输入 | Mamba：模型内部 LogMel；Perch：原始波形 → ONNX；Fusion：A42 特征 + Perch 特征（未改动） |

**未改变**：`window=5.0 s`、`hop=2.5 s`、采样率、末窗处理、概率平均聚合、模型权重与预处理参数。

## 7. 五个模型的单模型分段测试

样例：`supp_20s.wav`（20 s，非 BirdCLEF 测试集、非 WABAD），预期 7 窗。

| 模型 | 窗口数 | 分段条目 | 每段 Top-5 | probs 维度 | NaN/Inf | 整段 Top-1 |
|---|---:|---:|---|---:|---|---|
| M0-SpecAug | 7 | 7 | 5 | 182 | 无 | eurcoo |
| A42 HeadCrop | 7 | 7 | 5 | 182 | 无 | grnwar1 |
| B42 RandomCrop | 7 | 7 | 5 | 182 | 无 | labcro1 |
| Perch-MLP | 7 | 7 | 5 | 182 | 无 | crseag1 |
| Fusion | 7 | 7 | 5 | 182 | 无 | crseag1 |

**时间一致性**：五个模型的 7 个窗口起止时间**完全一致**（`[0,5] [2.5,7.5] … [15,20]`）。
**聚合**：整段 `probs` 为各窗口 softmax 的算术平均（沿用原实现，未改算法）。

## 8. 多模型组合测试

| 组合 | 结果 | 模型数 | 均有分段 | 时间一致 | 落库（普通用户） |
|---|---|---:|---|---|---|
| M0 + B42 | 200 | 2 | ✅ | ✅ | 否 |
| B42 + Perch-MLP | 200 | 2 | ✅ | ✅ | 否 |
| Perch-MLP + Fusion | 200 | 2 | ✅ | ✅ | 否 |
| M0 + A42 + B42 | 200 | 3 | ✅ | ✅ | 否 |
| 五模型全部 | 200 | 5 | ✅ | ✅ | 否 |

- 组合中含未知模型 → **400** `未知模型:not_exist`；
- 单模型失败不影响其他模型（阶段3 已实现 orchestrator 隔离，本阶段未改）。

## 9. 权限测试

| 场景 | 结果 |
|---|---|
| 普通用户单模型识别 | 200，`saved=true`（行为不变） |
| 普通用户多模型比较 | 200，`saved=false`，`record_id=null` |
| 管理员多模型比较 | 200，`saved=true`，`record_id=58` |
| 权限校验 | 后端 JWT `current_user.role`，非前端隐藏 |

## 10. 前端构建结果

| 项 | 结果 |
|---|---|
| `npm run build` | ✅ 通过（`vue-tsc --noEmit && vite build`，7.47 s） |
| 产物 | `About 3.16 KB`、`AnalysisCharts 10.10 KB`（含波形/分段）、`Recognize 13.24 KB` |
| 已删除页面 chunk | 无 `CompareView` / `ModelIntro` / `ExternalValidation` |
| 预览服务 | `/`、`/recognize`、`/history`、`/about`、`/species` 均 HTTP 200 |

## 11. 浏览器测试是否完成

**未完成真实浏览器交互验证**（本环境无浏览器自动化）。
已完成的是：TypeScript 类型检查、Vite 构建、产物资源可达性、路由/菜单源码检查。
**不能据此宣称“浏览器渲染通过”**；需人工打开页面确认视觉效果与控制台。

## 12. 数据库与模型权重未修改的证明

**权重 SHA-256**（与冻结清单完全一致）：

| 权重 | SHA-256 |
|---|---|
| A42 | `aabcbd0bde930e66…` |
| B42 | `171038164da3b21e…` |
| M0 | `5f2cb4ac8c67c406…` |
| Perch-MLP | `7b3ebf600d89c71c…` |
| Fusion | `651f415796d759f2…` |
| Perch ONNX | `26ec3494adc6aa69…` |

**数据库**：表结构未变（`bird_audio / bird_species / devices / recognition_records / segments / users`），未执行迁移；`models.py` 未修改。仅有测试产生的记录增量（`recognition_records=45`、`users=4`，含阶段3 测试账号）。

## 13. 已知问题与风险

| # | 问题 | 影响 | 建议 |
|---|---|---|---|
| 1 | 未做浏览器渲染验证 | 视觉/交互未知 | 人工打开 `/recognize`、`/about` 检查 |
| 2 | 旧地址 `/compare` 等仍返回 200（SPA 兜底） | 用户可能看到自动跳转 | 可接受；如需 404 需改路由兜底 |
| 3 | 分段表在 5 模型时列较多 | 横向滚动 | 可加“只看所选模型”筛选 |
| 4 | 分析接口与识别接口各解码一次 | 少量重复解码 | 阶段内可接受；如需优化可合并接口 |
| 5 | 删除页面后 `modelsMetadata`/`wabadSummary` 前端方法暂未使用 | 无害 | 保留后端兼容 |
| 6 | `stage3_tester` 测试账号仍在库 | 无害 | 可保留或由管理员删除 |

## 14. 回滚说明

```powershell
# 恢复被修改的文件（含已删除的三个页面与旧组件）
Copy-Item outputs\system_model_integration_plan\backups_stage4\views\*.vue `
          web_app\frontend\src\views\ -Force
Copy-Item outputs\system_model_integration_plan\backups_stage4\components\*.vue `
          web_app\frontend\src\components\ -Force
Copy-Item outputs\system_model_integration_plan\backups_stage4\routers\index.ts `
          web_app\frontend\src\routers\index.ts -Force
Copy-Item outputs\system_model_integration_plan\backups_stage4\layouts\MainLayout.vue `
          web_app\frontend\src\layouts\MainLayout.vue -Force
Copy-Item outputs\system_model_integration_plan\backups_stage4\api\index.ts `
          web_app\frontend\src\api\index.ts -Force

# 删除本阶段新增组件
Remove-Item web_app\frontend\src\components\AudioWaveform.vue, `
            web_app\frontend\src\components\SegmentTable.vue -Force

# 重建
cd web_app\frontend; npm run build
```

> 后端未改动，无需回滚；数据库无需回滚。

---

**结论**：Perch/Fusion 的分段与特征问题已定位为前端硬编码并修复；五个模型均返回真实滑窗结果且时间一致；三个独立页面已下线、导航精简为 首页/声音识别/识别历史/鸟类图谱/关于系统；多模型比较保留在识别页内并由后端权限控制。


---

## 修订记录（阶段4b，按审阅意见返工）

用户指出阶段4 的识别页布局被破坏（单/多模型入口分离、结果与特征混排、样式改动）。返工如下：

| 项 | 处理 |
|---|---|
| `views/Recognize.vue` | 从 `backups_stage4/` **还原**，仅新增「识别模式」单选组（单模型 / 多模型可多选）与对应取数逻辑；结果区恢复原双标签（识别结果 / 音频特征） |
| `components/RecognitionTimeline.vue` | **还原**后仅把写死的 FA2/M0 两列改为按所选模型动态列；CSS/字号/表格样式未改 |
| `components/AnalysisCharts.vue` | **还原**为原结构（波形 + 特征表 + 频谱 + 声学面板） |
| `components/SpectrumViewer.vue` | **还原**原文案 |
| `views/About.vue` | **删除**（文件 + `/about` 路由 + 菜单项） |
| `components/AudioWaveform.vue`、`SegmentTable.vue` | **删除**（阶段4 新增，不再使用） |
| 其他页面与后端接口 | **未改动** |

改动规模：`Recognize.vue` +35/−13 行、`RecognitionTimeline.vue` +31/−54 行（均为功能替换，无样式改动）。

`npm run build` 通过；产物中无 About chunk；`/about` 无路由，访问会由兜底路由跳转 `/overview`。
**仍未做真实浏览器交互验证。**
