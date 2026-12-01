# GUI 改造方案

生成时间：2026-11-25 ｜ 设计稿

## 1. 识别页（Recognize.vue）

### 1.1 模型下拉：按系列分组

| 分组 | 选项 | 展示标签 |
|---|---|---|
| 自研 Mamba | M0-SpecAug、FA2-HeadCrop A42、**FA2-RandomCrop B42（默认）** | 附 `507,248 参数 / 6.12 MB / GPU` |
| 迁移学习对照 | Perch-MLP（seed42） | 附 `883,382 头 / ONNX 43 MB / CPU 编码器 / **无独立测试成绩**` |
| 融合对照 | Fusion（seed42） | 附 `477,624 头 + 冻结 Mamba / 无独立测试成绩` |

### 1.2 需要修改的展示项

| 项 | 现状 | 改为 |
|---|---|---|
| FA2 显示名 | “V5-FA2-LNRF” | “FA2-HeadCrop A42（对照）” |
| 默认模型 | A42 | **B42** |
| 对比表列 | 模型/Top-1/置信度/耗时 | 增加 **参数量、权重大小、设备、是否有测试成绩** |
| 结果卡 | 只显示 Top-5 | 增加 **family / device / 窗口数 / 警告**（如 Perch 为 CPU、Fusion 双分支） |

## 2. 新增“外部验证”页面（只读）

- 路由：`/external-validation`，菜单加在“物种库”之后；
- 数据源：`web_app/frontend/src/data/wabad_metrics.json`（**静态**，构建时内置，不触发推理）；
- 内容：

| 区块 | 内容 |
|---|---|
| 指标卡 | DONG cmAP 0.159 / AUROC 0.608；PITI 0.328 / 0.707；POZO 0.130 / 0.556 |
| 协议说明 | 1,548 个 5 s 窗口；严格规则（overlap≥0.5 s）为主分析；OR 规则为敏感性分析 |
| 数据说明 | 多标签窗口保留多热标签；`annotated_no_target_event` ≠ 确定无鸟声 |
| 警告标签 | POZO：**低支持度探索性结果**（仅 1 物种 ≥5 正样本） |
| 对照表 | 严格 vs OR 的 cmAP/AUROC（同一页面切换） |

## 3. 页面文案红线

1. 不得把 WABAD 的 cmAP/AUROC 与 BirdCLEF 的 Macro-F1 放同一张对比图；
2. 不得写“系统在 WABAD 上准确率 X%”；
3. Perch-MLP/Fusion 的卡片必须标“**无独立测试成绩**”；
4. B43/B44 若展示，标注“同架构不同随机种子”。

## 4. 实施顺序（建议）

| 步骤 | 文件 | 内容 |
|---|---|---|
| 1 | `web_app/model_config.py` | 重命名 A42；新增 B42 并设默认；补 `family/expected_sha256/reported` |
| 2 | `web_app/backend/services/model_service.py` | 新增 `perch_mlp` / `perch_fusion` 分支（复用 `fusion_model.py`，ONNX 单例） |
| 3 | `web_app/backend/routers/recognition.py` | `/predict` 返回 `family/device/n_params/size_mb` |
| 4 | `web_app/frontend/src/views/Recognize.vue` | 下拉分组 + 对比表新列 + 结果卡 |
| 5 | `web_app/frontend/src/api/index.ts` | `ModelInfoItem` 增字段 |
| 6 | 新增 `views/ExternalValidation.vue` + `routers/index.ts` + 菜单 | 外部验证页 |
| 7 | 新增 `src/data/wabad_metrics.json` | WABAD 静态指标 |
