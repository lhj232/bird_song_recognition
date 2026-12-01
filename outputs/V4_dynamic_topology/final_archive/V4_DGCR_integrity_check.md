# V4 DGCR 归档完整性核查

日期：2026-11-28
性质：只读核查；未训练、未评估、未修改原始结果
核查数据：`outputs/V4_dynamic_topology/final_archive/integrity_data.json`

---

## 1. 结论

**全部核查通过（all_ok=true）。**

- 14/14 单元测试通过；
- D0/D2 历史复用来源与指标可核实；
- D1/D3 checkpoint、config、日志、验证预测、逐类指标完整；
- 四组配置与 η 对应关系正确；
- 四组 `test_evaluated=false`；
- 日志无 Traceback/NaN/OOM 记录；
- 未发现 V4 目录中的 `test_evaluated=true`。

---

## 2. 单元测试

`outputs/V4_dynamic_topology/metrics/unit_tests.json`：

```json
{"tests": 14, "failures": 0, "errors": 0, "skipped": 0, "ok": true}
```

覆盖：图形状/TopK/非负/对称/度/static/零输入；η=0 恒等、能量下降、手算能量；模型参数量/输出/η=0 基线等价/batch 独立/梯度。

---

## 3. 四组运行记录

| 组 | η | 来源 | run dir | best epoch | 参数量 | test_evaluated |
|---|---:|---|---|---:|---:|---|
| D0 | 0.00 | 历史 A42 | `pilot/runs/v4_A_s42_20261128_151522_pilot` | 22 | 507,190 | false |
| D1 | 0.05 | 本次新训 | `diagnostics_eta/runs/v4_C_s42_20261128_163911_eta005` | 29 | 507,190 | false |
| D2 | 0.10 | 历史 C42 | `pilot/runs/v4_C_s42_20261128_154846_pilot` | 26 | 507,190 | false |
| D3 | 0.20 | 本次新训 | `diagnostics_eta/runs/v4_C_s42_20261128_171419_eta020` | 26 | 507,190 | false |

指标与 `V4_eta_diagnostic_metrics.json` / 报告一致。

### D0 的 η 字段说明

D0 是 A42 基线，模型本身**没有图/收缩**；其 config 中的 `v4.eta` 字段不参与计算。把 D0 标为 η=0 是概念上的等价基线，不是“训练了一个 η=0 的图模型”。η=0 与 A 的逐元素等价已由单元测试验证。

---

## 4. 历史 D0/D2 复用

`diagnostics_eta/historical_reuse.json` 记录：

- checkpoint 路径；
- checkpoint SHA256；
- config SHA256；
- `metrics_val.json` 指标；
- best epoch、参数量、`test_evaluated=false`。

D0/D2 未重新训练、未重新评估。

---

## 5. 配置与 η 对应

| 组 | config 中的 η | 其他配置 |
|---|---:|---|
| D1 | 0.05 | 与 D2 逐字典相同（除 v4） |
| D2 | 0.10 | 基准 |
| D3 | 0.20 | 与 D2 逐字典相同（除 v4） |

D1/D3 只改 η；k=8、stride=4、τ=1、γ=0.5、`lambda_dir=0`、`mu_edge=0` 不变。

---

## 6. 逐类与预测文件

四组均存在：

- `per_class_f1.csv`：182 行；
- `val_probs_mean.npy`、`val_labels.npy`；
- `metrics_val.json`；
- `confusion_matrix.csv`（eval_v4 生成）。

汇总：`V4_eta_per_class_f1.csv`（182 行，含 support、D0–D3、delta）。

---

## 7. 测试集与低 SNR

- 四组 `test_evaluated=false`；
- 未发现 V4 `test_evaluated=true`；
- 未访问 V4 测试集；
- 未开展低 SNR。

---

## 8. 日志检查

D1/D3 训练/评估日志中未发现：

- `Traceback`；
- `NaN`/`Infinity`；
- `CUDA out of memory`。

`log_issues=[]`。

---

## 9. 关键文件 SHA256

完整值见 `V4_DGCR_archive_manifest.json`；摘要：

| 文件 | SHA256（前 16） |
|---|---|
| D0 checkpoint | `7b0f944a38509ffe` |
| D1 checkpoint | `7dded2280fc81d3c` |
| D2 checkpoint | `b754613b5adcd395` |
| D3 checkpoint | `e21a29452e3a46ee` |
| D0/D2 config | `eb1988487f981e9c` |
| D1 config | `2c646569b543224b` |
| D3 config | `ee177eaac1bd3edf` |

代码文件、测试文件、归档文档的完整 SHA256 在 manifest 中。

---

## 10. 保护范围

- 未修改 V3 正式实验/最终测试；
- 未修改 V5/V6/V7；
- 未修改 `mambabird/v5/models.py`、registry、API、Web；
- 未修改数据集/划分/类别映射；
- 未升级环境；
- 未删除/覆盖任何原始结果。

---

## 11. 归档状态

**STOPPED_AND_ARCHIVED**

本核查只新增于 `outputs/V4_dynamic_topology/final_archive/`；原始实验文件未被修改。
