# reports/ — 专题报告与支撑图表

本目录保存 V5 阶段的**专题报告、预检查记录、20 类噪声实验和支撑图**。它不是结项主证据库，也不替代 `outputs/` 中的正式实验目录。

> 根目录项目说明见 [`../README.md`](../README.md)。
> 结项证据地图见 [`../outputs/README.md`](../outputs/README.md)。

---

## 1. 定位

`reports/` 主要回答“这些实验是怎么做的、发现了什么”，适合：

- 快速了解 V5 阶段的 PI 缓存、M0 训练、20 类噪声实验；
- 查看 20 类实验的 CSV 和混淆矩阵；
- 作为结题报告中“合成噪声”“PI 负结果”的支撑材料。

**不适合**单独回答：

- B42 的正式测试指标（在 `outputs/final_test/fa2_randomcrop/`）；
- V3 mCAF 的正式结论（在 `outputs/V3_mCAF/`）；
- 182 类噪声鲁棒性（没有做）；
- V1.0 系统验收（在 `outputs/final_research/`）。

---

## 2. 文件总览

当前约 **1.4 MB、39 个文件**，包括 10 份 Markdown、5 份 CSV 和 24 张支撑图。

### 2.1 预检查、缓存与训练记录

| 文件 | 内容 | 性质/边界 |
|---|---|---|
| `v5_182class_preflight.md` | V5 182 类正式实验预检查、单步基准 | 只读预检查，未训练、未生成缓存 |
| `v5_182class_pi_cache_preparation.md` | db70 PI 缓存构建准备、300 条 probe | 未构建全量、未启动训练 |
| `v5_182cls_pi_full_build.md` | 182 类全量 db70 PI 缓存构建 | 全量构建 + 强检查；未训练、未测试 |
| `v5_182cls_m0_s42_training.md` | V5 M0 AudioMamba 182 类基线训练 | 单模型训练；未训练 M1/M2、未跑测试 |
| `v5_stage2_resource_inventory.md` | 阶段二资源清点 | 只读检查，未训练/评估 |

这些文件是**过程记录**，不要把其中的“准备/构建/预检查”写成“正式实验完成”。

### 2.2 20 类对照与消融

| 文件 | 内容 | 边界 |
|---|---|---|
| `v5_20cls_compare.csv` | 20 类模型对比汇总 | 20 类子集 |
| `v5_task2_pi_raw16_vs_db70.md` / `.csv` | PI raw16 vs db70 对 M1/M2 的影响 | 20 类、seed42、15 epoch |
| `v5_multiseed_db70_m1_vs_m2.md` / `.csv` | M1 vs M2 三种子验证 | 20 类、seeds 42/43/44 |

关键结论：在 20 类、SpecAugment 公平复评下，M1/M2 **没有稳定超过 M0**；M2-normal 与 shuffle 差异极小。该结论只适用于 20 类子集，不能外推到 182 类。

### 2.3 合成噪声

| 文件 | 内容 | 边界 |
|---|---|---|
| `v5_noise_robustness_synthetic.md` / `.csv` | seed42 合成噪声评估 | 20 类、976 条测试样本 |
| `v5_noise_robustness_multiseed.md` / `.csv` | 3 seeds 合成噪声评估 | 20 类、seeds 42/43/44 |

噪声类型：

- clean；
- 白噪 20 / 10 / 5 / 0 dB；
- 粉红噪 10 dB。

实验对象只有 **M0/M1/M2**，不是 B42，也不是 V3/V4；因此：

> 不能写成“B42 在噪声下鲁棒”“V3/V4 通过噪声实验”“182 类噪声鲁棒性”。

### 2.4 图表

`reports/figures/` 包含：

- `acc_vs_snr.png`：Accuracy 随 SNR 变化；
- `f1_vs_snr.png`：Macro-F1 随 SNR 变化；
- `drop_vs_noise.png`：相对 clean 的下降；
- `confusion_matrices_M0/M1/M2.png`：三种子/多条件总混淆矩阵；
- `cm_M*_clean.png`、`cm_M*_white_*.png`、`cm_M*_pink_10db.png`：逐条件混淆矩阵。

这些图均为 **20 类实验**，不要标注成 182 类。

---

## 3. 推荐阅读顺序

### 只想了解 PI 为什么没有采用

1. `v5_182class_pi_cache_preparation.md`：缓存是否准备好；
2. `v5_182cls_pi_full_build.md`：全量缓存是否成功；
3. `v5_multiseed_db70_m1_vs_m2.md`：三种子 M1/M2 是否超过 M0；
4. `v5_task2_pi_raw16_vs_db70.md`：PI 方案差异；
5. 结论：20 类下无稳定收益，最终未进入 V1.0。

### 只想了解噪声实验

1. `v5_noise_robustness_synthetic.md`：seed42 主结果；
2. `v5_noise_robustness_multiseed.md`：三种子是否稳定；
3. `figures/acc_vs_snr.png`、`figures/f1_vs_snr.png`；
4. 结论：M2 在部分白噪条件略高，但整体差距小，且只有 20 类。

### 要核对某个 CSV 数字

- 先看同名 `.md` 的口径说明；
- 再看 `.csv` 的列名；
- 注意 `seed42` 与 `seeds 42/43/44` 的区别；
- 注意 clean / white / pink 的条件名；
- 不要把 CSV 中的单次结果当成三种子均值。

---

## 4. 与 `outputs/` 的关系

| 内容 | `reports/` | `outputs/` |
|---|---|---|
| 20 类 PI 对照 | **主报告与图** | 原始训练产物在 `outputs/v5_*` |
| 20 类噪声 | **主报告与图** | 推理产物在 `outputs/v5_noise_robustness*` |
| 182 类正式实验 | 只有预检查/缓存/训练记录 | 正式结果在 `outputs/v5_fa2`、`final_test` |
| V3 mCAF | 不涉及 | `outputs/V3_mCAF` |
| V4 DGCR | 不涉及 | `outputs/V4_dynamic_topology` |
| 系统验收 | 不涉及 | `outputs/final_research` |

写结题报告时：

- “20 类噪声/PI 负结果”可引用 `reports/`；
- “B42 正式测试/V3 最终测试/WABAD/系统验收”必须引用 `outputs/`；
- 两者不能混用口径。

---

## 5. 复现入口

相关脚本主要在 `scripts/v5/`：

```bash
# 20 类噪声
python scripts/v5/evaluate_noise_robustness.py
python scripts/v5/evaluate_robustness_multiseed.py

# PI 缓存/诊断
python scripts/v5/build_pi_cache.py
python scripts/v5/run_pi_ablation.py
python scripts/v5/run_pi_probe.py

# M0/M1/M2 训练
python scripts/v5/train_specaugment.py
python scripts/v5/train_specaugment_topo.py
```

具体参数以各报告开头的命令/配置说明为准；不要用默认参数覆盖已有正式产物。

---

## 6. 命名与边界

- `v5_*` 表示 **V5 研究阶段**，不是软件版本 V5；
- `20cls` = 20 类子集；
- `182cls` = 182 类；
- `seed42` 与 `multiseed` 是不同统计口径；
- `preflight` / `cache_preparation` 是准备记录，不是实验结果；
- `synthetic` 是合成噪声，不是野外真实噪声；
- `M0/M1/M2` 是 V5 拓扑对照，不是 B42/V3/V4。

---

## 7. 不要做什么

- 不要把 20 类噪声结果写成 182 类；
- 不要把 M1/M2 的局部波动写成“拓扑有效”；
- 不要把预检查/缓存构建写成“正式实验完成”；
- 不要把 `reports/figures` 的混淆矩阵当成 182 类结果；
- 不要修改 `.md` 中已经写明的 seed、类别数和测试边界；
- 不要把这里的 CSV 与 `outputs/final_test` 的 B42 测试表混在同一张排名表。

---

## 8. 一句话

> `reports/` 是 V5 专题报告的“解释层”：适合看 PI 缓存、20 类噪声和支撑图；正式结论仍以 `outputs/` 中的冻结指标和结题报告 V2.0 为准。
