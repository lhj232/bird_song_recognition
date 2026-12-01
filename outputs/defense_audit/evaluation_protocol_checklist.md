# 评价协议与数据划分核验清单（evaluation_protocol_checklist）

核验日期：2026-11-24 ｜ 方式：只读检查评估脚本、metrics.json、CSV、checkpoint 元数据

| # | 核验项 | 结论 | 证据 |
|---|---|---|---|
| 1 | 数据集是否为 BirdCLEF2024 | ✅ 已核实 | `config_snapshot.yaml → data.raw_data_dir = data_raw/birdclef2024`，`metadata_csv = train_metadata.csv`，`audio_subdir = train_audio` |
| 2 | 总类别数是否为 182 | ✅ 已核实 | 6 个 checkpoint 的 `label_names` 长度均为 182；6 份标签映射 SHA256 前缀完全一致（`4649309f0c01c5e2`） |
| 3 | 验证集录音数是否为 2,445 | ✅ 已核实 | 三个评估目录 `metrics.json → n_val = 2445`；`per_recording_paired.csv` 行数均为 **2445**；`window_offsets.csv` 行数一致 |
| 4 | M0 与 FA-2 是否使用同一份验证集 | ✅ 已核实 | 评估脚本对两个模型使用同一 `va` 列表（同一 `split_metadata(df, 0.8, 0.1, 0.1, 42)` 调用）与同一份 `per_recording_paired.csv`（2445 行、文件名与标签逐行配对） |
| 5 | 是否使用相同类别映射 | ✅ 已核实 | `label_names` 哈希 6/6 一致；评估用 `build_label_mapping(metadata_csv, 'primary_label')` 单一映射 |
| 6 | 是否使用相同五个窗口位置 | ✅ 已核实 | 三个评估目录 `window_offsets.csv` 的 SHA256 完全相同（`42d4e14e343291a0`）；窗口策略 `start_i = round(i*(L−n)/4), i=0..4`，即 0/25/50/75/100% 覆盖 |
| 7 | 是否使用相同概率平均方式 | ✅ 已核实 | 脚本 `res[tag]["avg"] = R.evaluate(probs[tag].mean(0), ...)`，即 5 个窗口 softmax 概率的算术平均（非 logits 平均） |
| 8 | 验证/推理阶段是否关闭 SpecAugment | ✅ 已核实（依据代码与数值） | 评估脚本 `m.to(device).eval()`；SpecAugment 仅在 `self.training` 分支生效；且 checkpoint 内 `val_metrics`（如 FA2-42 acc=0.5648261758691207）与 `per_window_metrics.csv` 的 **window 0** 数值**完全一致**，说明评估时未施加随机遮挡 |
| 9 | 是否误将测试集结果混入验证集 | ✅ 未发现混入 | 脚本执行 `tr, va, te = split_metadata(...,0.8,0.1,0.1,42)` 后仅对 `va` 推理；`n_val=2445` 与 val 划分一致；仓库中未见测试集评估产物 |
| 10 | 模型选择与评估协议是否一致 | ⚠️ **部分一致（需在答辩中说明）** | checkpoint 的 `selection_metric = f1_macro`，其 `val_metrics` 为**单窗口（头部窗口）**指标（如 FA2-42 `f1_macro=0.3703`）；而报告中引用的 `0.4105` 是**五窗口平均**指标。即"选择用单窗口 F1，汇报用五窗口平均 F1"。两者同属验证集，比较对两个模型对称，但**选择口径与汇报口径不同**，不能混为一谈 |

## 五窗口协议说明（重要）

- 不是"固定步长 2.5 s 滑窗全扫描"，也不是"每 5 s 逐帧覆盖"；
- 实际是**每条录音取 5 个位置**：`start_i = round(i × (L − n) / 4)`，i=0…4（L 为总帧数，n 为一个窗口的帧数），即覆盖 0%、25%、50%、75%、100% 的可用区间；
- 录音短于一个窗口时全部取 0 并末尾补零；
- 因此对长录音而言，5 个窗口彼此**不重叠**，窗口间距随录音长度变化。

## 未能在现有记录中确认的事项

| 项 | 说明 |
|---|---|
| 训练时的随机种子是否写入 checkpoint | ❌ 未写入（checkpoint 只有 `epoch / model_state_dict / optimizer_state_dict / val_metrics / selection_metric / model_type / label_names`）；种子仅能从目录名与 `config_snapshot.yaml → experiment.seed` 推得 |
| checkpoint 是否内含训练配置 | ❌ 未内含；配置以独立的 `config_snapshot.yaml` 存放于 run 目录 |
| Bootstrap 的随机种子与重采样实现细节 | ⚠️ 仅能从脚本注释与 CSV 列推断（按录音重采样、400 次），未逐行核验 |
| 测试集划分是否从未被访问 | ⚠️ 只能证明评估脚本未使用 `te`；无法证明历史过程中是否曾有过测试集实验 |
