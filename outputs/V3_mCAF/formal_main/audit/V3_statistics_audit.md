# V3 正式主实验统计复核报告

日期：2026-11-28
范围：A/B/C × seeds 42/43/44 正式主实验（9 runs）
原则：只读复核；不训练、不评估测试集、不修改正式结果
审计目录：`outputs/V3_mCAF/formal_main/audit/`

---

## 0. 复核结论

**全部复核项通过（all_pass=true）。**
- 9/9 正式 run 状态为 ok，全部 `test_evaluated=false`；
- A42/B42/C42 的验证预测与标签文件可复现原始指标；
- Bootstrap、McNemar、seed 层统计与正式报告一致（差异 < 1e-9）；
- C42/C43/C44 checkpoint、配置、代码可追溯；
- 已生成 `C_candidate_freeze_manifest.json`。

---

## 1. Bootstrap 复核

### 1.1 输入文件与一致性

| 项 | 结果 |
|---|---|
| 文件 | `val_probs_mean.npy`、`val_labels.npy`（A42/B42/C42） |
| 样本数 | 三组均为 2,445 |
| 标签顺序 | 完全一致（sha256 `895e46c4…b7952`） |
| 概率形状 | (2445, 182)，float32，全部有限 |
| 行和 | 0.99999970–1.00000036（五窗口 softmax 平均的数值误差） |
| 五窗口平均实现 | `eval_v3.py`：`mean_p = probs.mean(axis=1)` 后保存；与评估协议一致 |

### 1.2 原始 Macro-F1 重算（seed42，记录级 argmax）

| 组 | 重算 Acc | 重算 Macro-F1 | 重算 Weighted-F1 | 与 metrics_val 差 |
|---|---:|---:|---:|---:|
| A42 | 0.5967 | 0.3876 | 0.5768 | 0.0 |
| B42 | 0.6360 | 0.4032 | 0.6152 | 0.0 |
| C42 | 0.6413 | 0.4218 | 0.6246 | 0.0 |

### 1.3 Bootstrap 复现（seed=20261127，B=1000，记录级重采样）

| 量 | Bootstrap 均值 | 95% CI |
|---|---:|---:|
| A | 0.385353 | [0.360030, 0.411327] |
| B | 0.406264 | [0.381361, 0.431146] |
| C | 0.425578 | [0.400682, 0.452682] |
| B−A | +2.091 pp | [−0.441, 4.831] |
| C−A | +4.023 pp | [1.651, 6.758] |
| C−B | +1.931 pp | [−0.221, 4.230] |

与正式 `V3_formal_main_stats.json` 的 bootstrap 结果逐项对比：均值/区间差异均为 **0.0**（同一 seed、同一重采样索引、同一实现）。

### 1.4 点估计与置信区间的关系

- Bootstrap **均值不是原始点估计**：A 原始 0.3876 vs bootstrap 均值 0.38535；B 0.4032 vs 0.40626；C 0.4218 vs 0.42558。有限样本 bootstrap 均值与原始 F1 存在小幅偏差，属正常现象，不应把 bootstrap 均值当作原始 Macro-F1 报告。
- Bootstrap 区间由 2.5%/97.5% 分位数给出，针对 **seed42 的记录层抽样不确定性**；它不包含 seed 间变异。
- 跨 seed 均值（A 0.38539、B 0.41860、C 0.42400）与 bootstrap 均值是不同量；A 的 0.38535 与跨 seed 0.38539 接近属于巧合，报告已分开表述。

**结论**：Bootstrap 输入确为五窗口平均概率；原始指标、bootstrap 点估计、区间计算均正确；不存在把跨 seed 均值误写为 seed42 点估计的问题。

---

## 2. McNemar 复核

使用同一批 2,445 条验证记录、同一标签、同一五窗口平均预测。

| 对比 | b（前者对、后者错） | c（前者错、后者对） | 不一致数 | p |
|---|---:|---:|---:|---:|
| C vs A | 278 | 169 | 447 | 2.857e-7 |
| B vs A | 269 | 173 | 442 | 5.746e-6 |
| C vs B | 147 | 134 | 281 | 0.4741 |

**语义说明**：McNemar 检验的是**配对分类正确性**的差异（argmax 是否正确），不是 Macro-F1 的显著性检验。
因此：
- C vs A 的 p 极小，支持“C 的正确率高于 A”；
- C vs B 的 p=0.474，说明两者正确率无显著差异；
- 不能把 McNemar 的显著性直接写成“Macro-F1 显著提升”；Macro-F1 的推断看第 3 节的 seed 层区间与 bootstrap。

---

## 3. seed 层统计复核

### 3.1 均值 ± 标准差（n=3，ddof=1）

| 组 | Acc | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|
| A | 59.509 ± 0.472% | 38.539 ± 0.296% | 57.451 ± 0.588% |
| B | 64.008 ± 0.455% | 41.860 ± 1.378% | 61.922 ± 0.402% |
| C | 64.390 ± 0.634% | 42.400 ± 0.573% | 62.449 ± 0.523% |

### 3.2 配对差（pp）与 t 检验（df=2，tcrit=4.30265）

| 对比 | Acc | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|
| B−A | +4.50 [3.20, 5.80], p=0.00446 | +3.32 [−0.47, 7.12], p=0.0638 | +4.47 [2.87, 6.07], p=0.00685 |
| C−A | +4.88 [3.90, 5.86], p=0.00215 | +3.86 [2.64, 5.08], p=0.00535 | +5.00 [4.52, 5.48], p=0.00049 |
| C−B | +0.38 [−0.45, 1.21], p=0.1856 | +0.54 [−2.34, 3.42], p=0.5052 | +0.53 [−0.65, 1.70], p=0.1936 |

复核项：
- 标准误 = 逐 seed 差值的样本标准差 / √3；
- 95% CI = 均值 ± t(0.975,2) × SE；
- 双侧 p 由 t 分布计算；
- 与 `V3_formal_main_stats.json` 逐项差异为 0；
- **n=3，检验能力很低**；区间跨 0 只能说明“在这 3 个 seed 下无显著证据”，不能证明“无差异”。

---

## 4. 原始结果与汇总报告的一致性

| 检查 | 结果 |
|---|---|
| `V3_formal_main_results.csv` 与 status/run_summary | 9 行一致 |
| `V3_formal_main_stats.json` 与原始 metrics | 均值/标准差/配对差/p 一致 |
| 正式报告 `V3_formal_main_report.md` 与统计 JSON | 数值一致（本审计未覆盖/修改报告） |
| B44 训练时间 | 692 min（主机休眠），指标正常；资源统计需剔除该 wall time |
| 测试集 | 全部 run `test_evaluated=false`，未访问 |

本审计只新增文件，未覆盖任何正式报告、CSV、JSON 或 checkpoint。

---

## 5. C 候选 checkpoint 完整性与哈希

| run | seed | best epoch | checkpoint | checkpoint SHA256 | config SHA256 |
|---|---:|---:|---|---|---|
| C_s42 | 42 | 25 | `runs/mcaf_sinkhorn_s42_20261127_205826_formal_C_s42/checkpoints/best.pt` | `3844388e17117f71ccfcf1d81075804ff437de5d09e0d3c279c31975815460f5` | `e4b421676775ca3942ab2cfa0c19fe9c890e12a67396032f171e755924c7fd34` |
| C_s43 | 43 | 24 | `runs/mcaf_sinkhorn_s43_20261127_224558_formal_C_s43/checkpoints/best.pt` | `5571b89e37a3d25cc9a0de9899c9c6b19b592d5fa6e71f2f00decc47aa679014` | `d67bf1f2653b9826f38b62b69c7b5e4a880415435a48528f8382a6be84fb4e0d` |
| C_s44 | 44 | 25 | `runs/mcaf_sinkhorn_s44_20261128_113136_formal_C_s44/checkpoints/best.pt` | `68a7a3113156152565af6976c21a26959a607d3838b9058ad09920584732f0bc` | `11e0b6acf602c988647114333f6c68812bb24b2d92699018fbdd2397fae93194` |

核验：
- 三个 checkpoint 均存在，可 `torch.load`；
- 配置包含 `mode: sinkhorn`、对应 `seed`、`model.type: m0`、`init.mode: none`；
- 每个 run 的 `run_summary.test_evaluated=false` 且 status 中 `test_evaluated=false`；
- 三个 run 目录独立，没有 checkpoint 被后续训练覆盖（正式训练结束后未再训练）；
- 代码哈希：
  - `research/V3_mCAF/models/sinkhorn.py` `d4d2b67a…2ab64f`
  - `research/V3_mCAF/models/mcaf.py` `8a20a1e6…d6791e4`
  - `research/V3_mCAF/scripts/train_v3.py` `c9f2a317…3119248`
  - `research/V3_mCAF/scripts/eval_v3.py` `6c3761c3…0bae173`
- 环境：Python 3.10.20、torch 2.1.1+cu118、torchaudio 2.1.1+cu118、CUDA 11.8；
- 冻结清单：`audit/C_candidate_freeze_manifest.json`（记录路径、SHA256、seed、选择依据、test 状态）。

**注意**：`C_candidate_freeze_manifest.json` 是“候选冻结清单”，不是测试集评估结果；测试仍未运行。

---

## 6. 统计局限

1. **n=3**：seed 层 t 检验自由度 2，检验能力低；置信区间较宽，不能把“不显著”当作“无差异”。
2. **Bootstrap 仅基于 seed42**：区间反映记录层抽样，不含 seed 间变异；seed 层区间才是跨 seed 不确定性的主报告。
3. **McNemar 不是 Macro-F1 检验**：只反映 argmax 正确率；不能替代 F1 的效应量与区间。
4. **多指标**：未做多重比较校正；三组比较下 p 值仅作描述。
5. **A/B/C 输入分布不同**（A 均值约 −23 dB，B/C 约 −15～−16 dB），A vs C 不是纯约束对照。
6. **C−B 不显著**：不能宣称“Sinkhorn 约束提升识别”；只能说“未检测到额外收益”。
7. **B44 主机休眠**：wall time 692 min，指标正常；资源统计需剔除。
8. 仅 BirdCLEF2024、单一 AudioMamba 主干；未做低 SNR、未做测试集。

---

## 7. 是否满足候选模型冻结条件

| 条件 | 状态 |
|---|---|
| 9/9 正式 run 完成，验证指标可复现 | 通过 |
| 预测/标签/五窗口平均一致 | 通过 |
| Bootstrap 输入与区间可复现 | 通过 |
| McNemar 记录一致、语义正确 | 通过 |
| seed 层统计（均值/标准差/配对/CI/p）可复现 | 通过 |
| C 三个 checkpoint 与配置完整、seed 对应 | 通过 |
| 代码/环境可追溯 | 通过 |
| 测试集未使用（`test_evaluated=false`） | 通过 |
| 统计局限已记录 | 通过 |

**结论**：满足“候选冻结”的条件。按预注册规则（3 seeds 验证集 5 窗 Macro-F1 均值最高），候选为 **C**；但必须同时记录：
- C−B 不显著（+0.54 pp，CI [−2.34, 3.42]）；
- B 是更简单的等价候选；
- 不得把“候选 C”写成“Sinkhorn 约束有效”。

**当前停止点**：未运行测试集、未跑低 SNR、未启动 V4。等待人工确认后，才能进行最终冻结与一次正式 test 评估。

---

## 8. 审计附件

- `audit/V3_statistics_recheck.json`：全部复核数值（bootstrap/McNemar/seed/checkpoint）
- `audit/C_candidate_freeze_manifest.json`：C42/C43/C44 冻结清单
- `audit/audit_run.log`：审计运行日志
- 原始正式结果：`formal_main/{V3_formal_main_results.csv,V3_formal_main_stats.json,V3_formal_main_report.md}`
