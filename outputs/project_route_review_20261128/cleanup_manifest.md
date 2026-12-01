# 清理记录（2026-11-28）

## 1. 清理原则

- 只删除**缓存、临时文件、失败/中断运行**；
- 不删除任何 final checkpoint、正式日志、指标 JSON、最终报告；
- 不删除被冻结清单/SHA/报告引用的归档副本；
- 删除清单：`cleanup_manifest.json`。

## 2. 已删除

| 类别 | 数量 | 说明 |
|---|---:|---|
| `__pycache__` / `.pytest_cache` / `.mypy_cache` / `.ruff_cache` / `.ipynb_checkpoints` | 289 个目录 | Python 缓存 |
| `.pyc`、`Thumbs.db`、`.DS_Store`、`~$*` | 1 个文件 | 临时/锁文件 |
| 失败或中断的 run 目录 | 3 个 | 无 `run_summary.json`，不构成最终结果 |
| 失败重定向日志 | 1 个 | `V4_dynamic_topology/pilot/run.log` |
| **合计** | 约 26.8 MB | — |

具体路径见 `cleanup_manifest.json`。

### 删除的失败/中断目录

- `outputs/V4_dynamic_topology/pilot/runs/v4_A_s42_20261128_151248_pilot`（无 summary）
- `outputs/V3_mCAF/runs/mcaf_sinkhorn_s42_20261127_154243_smoke`（无 summary）
- `outputs/V3_mCAF/runs/mcaf_free_s44_20261128_114252_formal_B_s44_retry`（无 summary）

## 3. 未删除的“重复报告”及原因

仓库里存在一些内容相同的报告副本，例如：

- `outputs/v5_fa2/` 与 `outputs/v5_fa2/final_archive/reports/`；
- `outputs/final_model_comparison/metadata_corrections.md` 与 `final_archive/` 副本；
- V3/V4 的阶段报告与最终归档报告；
- 实验 run 内重复的 `split.json`、`load_report.json`、`topology_cache_used.json`。

这些副本**没有删除**，因为：

1. 它们是冻结清单/SHA/报告链接的一部分；
2. 删除会破坏归档可追溯性；
3. 结项报告只引用最终版本，不再引用旧副本；
4. 真正的“失败/中断副本”已删除。

如果后续希望做“只保留最终报告”的发布包，建议**复制**最终文件到 `结项材料/`，而不是删除原始实验目录。

## 4. 保留的最终证据

- V3 正式实验、统计、冻结、最终测试；
- V4 Pilot、η 诊断、最终归档；
- V5/V6/V7 冻结结果、外部验证、系统验收；
- 所有 best checkpoint、正式日志、指标 JSON、最终报告；
- 结项报告内容稿、大纲、材料目录。

## 5. 结论

清理后无 `__pycache__` 残留；原始实验证据完整；结项报告只引用最终版本。
