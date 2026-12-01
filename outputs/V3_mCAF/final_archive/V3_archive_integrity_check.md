# V3 mCAF 归档完整性核查记录

日期：2026-11-28
性质：只读核查；未训练、未评估、未修改任何原始实验文件
核查数据：`outputs/V3_mCAF/final_archive/integrity_data.json`

---

## 1. 核查范围

| 类别 | 对象 |
|---|---|
| 正式训练 | `formal_main/status.json`、9 个 run 目录、best.pt、config、history、metrics |
| 验证统计 | `V3_formal_main_results.csv`、`V3_formal_main_stats.json`、`V3_formal_main_report.md` |
| 统计审计 | `audit/V3_statistics_audit.md`、`V3_statistics_recheck.json`、`C_candidate_freeze_manifest.json` |
| 冻结 | `final_freeze/V3_final_freeze_manifest.json`、`verification.json` |
| 测试 | `final_test/status.json`、3 个 C run 的 metrics/per-class/confusion/predictions、`V3_final_test_report.md`、`V3_final_test_results.csv`、`V3_final_test_stats.json` |
| 保护对象 | `mambabird/`、`web_app/`、`configs/`、`scripts/`、`outputs/v5_*`、`outputs/v6_*` |

---

## 2. 正式实验记录

| 检查项 | 结果 |
|---|---|
| 正式 run 数 | 9 |
| 状态 | 9/9 `ok` |
| 组别 | A、B、C 各 3 |
| seeds | 42、43、44 |
| 原始训练记录 `test_evaluated` | 仅 `[False]`（9 个 run 全部未测试） |
| B 组保留 | B42/B43/B44 的 checkpoint、配置、日志、验证结果均存在 |
| C 冻结对应 | C42 best_epoch 25、C43 24、C44 25，与冻结清单一致 |

**结论**：正式训练与验证记录完整，未被测试流程改写。

---

## 3. 最终冻结哈希

| run | checkpoint SHA256 匹配 | config SHA256 匹配 | seed |
|---|---|---|---|
| C_s42 | ✅ | ✅ | 42 |
| C_s43 | ✅ | ✅ | 43 |
| C_s44 | ✅ | ✅ | 44 |

| 代码/数据 | 哈希匹配 |
|---|---|
| `models/sinkhorn.py` | ✅ |
| `models/mcaf.py` | ✅ |
| `scripts/train_v3.py` | ✅ |
| `scripts/eval_v3.py` | ✅ |
| `scripts/eval_test_v3.py` | ✅ |
| `audio_cleaning.py` | ✅ |
| `label_parser.py` | ✅ |
| `birdclef_dataset.py` | ✅ |
| `random_crop.py` | ✅ |

在线核对结果与 `V3_final_freeze_manifest.json` 完全一致；未重新生成冻结清单。

---

## 4. 最终测试记录

| 检查项 | 结果 |
|---|---|
| 测试 run 数 | 3（仅 C42、C43、C44） |
| `test_evaluated` | 3/3 为 true（仅 `final_test/status.json`） |
| 测试样本数 | 2,447（三组一致） |
| train/test 交集 | 0 |
| val/test 交集 | 0 |
| 类别顺序 | 182 类，哈希与冻结清单一致 |
| 五窗口 | 0%、25%、50%、75%、100%（代码与数据形状） |
| 五窗口平均 | `test_probs_mean.npy` 与 `test_probs_windows.npy.mean(1)` 逐元素一致（atol 1e-6） |
| 标签一致 | 三组 test_labels 与固定划分标签完全一致 |
| 概率行和 | 0.99999976–1.00000036 |

测试集名称哈希：`cbb6e0cdcbe9c43a…`
测试标签哈希：`0406eddcbff345dc…`
类别顺序哈希：`4649309f0c01c5e2…`

---

## 5. 报告与统计一致性

| 检查 | 结果 |
|---|---|
| `V3_final_test_results.csv` 与 status/stats | 一致（差 <1e-12） |
| `V3_final_test_report.md` 数字 | 与 stats 一致 |
| `V3_formal_main_report.md` 与正式统计 | 一致 |
| `V3_statistics_audit.md` 与复核 JSON | 一致 |
| 测试/验证结果是否混算 | 否，分别报告 |
| Bootstrap 口径 | seed42 记录层重采样，未与跨 seed 均值混用 |

---

## 6. 文件修改核查

以冻结时间 `2026-11-28 13:04:10` 为界，检查：

- `mambabird/`
- `web_app/`
- `configs/`
- `scripts/`
- `outputs/v5_fa2`
- `outputs/v6_fa2_randomcrop`
- `outputs/v6_model_freeze`
- `outputs/v6_perch_fusion`

结果：**0 个文件在冻结后被修改**。
V3 测试阶段只写入 `outputs/V3_mCAF/formal_main/final_test/` 与本次 `final_archive/`，未触碰 V5/V6/V7。

---

## 7. 已发现的问题

1. **B44 训练 wall time 异常**：主机休眠约 10 小时，B44 训练耗时记录为 692 min；模型完成 30 epoch，验证指标正常。该异常只影响资源统计，不影响指标；未重训、未改 seed。
2. **内部测试集**：2,447 条来自 BirdCLEF2024 训练集的固定划分，不是竞赛隐藏测试集；报告已注明。
3. 其余无哈希不一致、无文件缺失、无统计口径冲突。

---

## 8. 核查结论

**通过。** 9 次正式训练、统计审计、C 冻结、3 次一次性测试评估均可追溯；原始实验文件与 V5/V6/V7 未被修改；测试仅评估 C42/C43/C44。

本记录只新增于 `outputs/V3_mCAF/final_archive/`，未覆盖任何已有内容。
