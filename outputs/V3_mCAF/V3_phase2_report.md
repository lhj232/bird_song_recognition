# V3 mCAF 第二阶段报告（数学设计、实现、单元测试、Smoke、Pilot）

生成时间：2026-11-27
状态：**第二阶段完成，等待人工确认是否进入正式实验**
测试集：全程未使用（所有 run 的 `test_evaluated` 均为 false）

---

## 0. 结论摘要

- 已完成矩形 OT-Sinkhorn、mCAF 前端、V3 模型封装、单元测试、A/C Smoke 与 A/C 单种子 Pilot。
- 单元测试 **6 项全部通过**（failures=0, errors=0）。
- mCAF 输出形状与 dB 语义对齐 LogMel；矩形 OT 行/列边缘误差约 1e-6，逐帧功率比 1.0000。
- A Pilot：5 窗 val Macro-F1 = **0.3963**，Accuracy = **0.6004**。
- C Pilot：5 窗 val Macro-F1 = **0.4150**，Accuracy = **0.6307**。
- D 组（额外能量正则）已论证为冗余，**取消**；E 组（LEAF）依赖不可用，**未开展**。

**是否具备正式实验条件：见第 9 节（需人工确认）。**

---

## 1. 数学设计要点

完整推导见 `outputs/V3_mCAF/mcaf_math_design.md`，核心如下：

- 前端：`P=|STFT|²` → `Y=W P` → `L=10 log10(clamp(Y,1e-10))`，输出 `(B,1,128,501)`。
- `W ∈ R^(128×513)`，矩形 OT 边缘：列和=1、行和=F/M≈4.0078；总质量 F。
- 列和=1 ⇒ `Σ_m Y_mt = Σ_f P_ft`（逐帧线性功率和守恒）；**不等于**任意信号总能量守恒。
- 因 M≠F，不称“双随机”；统一称“矩形 OT / 列随机约束”。
- Sinkhorn 在 log 域交替归一化；Mel 初始化需行归一化 + 1e-3 均匀平滑，否则 20 次迭代行误差仍 0.35。
- dB 语义与 `AmplitudeToDB(stype="power")` 一致；不做额外标准化。

### 1.1 能量约束独立性（D 组取消）

列边缘=1 已使功率和严格守恒；再惩罚该等式是重复约束。平方和/对数能量约束缺乏明确声学意义且与分类目标可能冲突。
**结论：取消 D 组**，能量只作为诊断指标（逐帧 `ΣY/ΣP`），不进入损失。

---

## 2. 代码清单（全部新增于 research/V3_mCAF）

| 文件 | 行数 | 作用 |
|---|---:|---|
| `research\V3_mCAF\configs\experiment_matrix.yaml` | 39 | 实验矩阵（A/B/C，D 取消，E 未开展） |
| `research\V3_mCAF\models\__init__.py` | 0 |  |
| `research\V3_mCAF\models\mcaf.py` | 177 | mCAF 前端、可微 SpecAugment、V3LogMelModel/MCAFModel |
| `research\V3_mCAF\models\sinkhorn.py` | 111 | 矩形 OT、log-domain Sinkhorn、Mel 初始化、自由滤波器 |
| `research\V3_mCAF\scripts\eval_v3.py` | 122 | 5 窗验证评估 + 合成噪声 |
| `research\V3_mCAF\scripts\run_unit_tests.py` | 18 | unittest 运行与 JSON 汇总 |
| `research\V3_mCAF\scripts\train_v3.py` | 123 | A/C 从零训练入口 |
| `research\V3_mCAF\tests\test_mcaf_frontend.py` | 56 | 形状/dB/GPU/保存加载测试 |
| `research\V3_mCAF\tests\test_model.py` | 32 | 模型封装输出测试 |
| `research\V3_mCAF\tests\test_sinkhorn.py` | 38 | 边缘/梯度/初始化测试 |

主要接口：

- `RectangularSinkhorn(n_rows,n_cols,iters,row_target,col_target,temperature)`：返回 `(W, diag)`。
- `mel_init_logits(...)`：行归一化 + 均匀平滑的 Mel log 初始化。
- `FreeFilterbank`：B 组行归一化自由滤波器。
- `MCAFFrontend`：波形 → 功率谱 → Sinkhorn 滤波 → dB。
- `V3SpecAugment`：可微 SpecAugment（原版 `no_grad` 会切断 mCAF 梯度）。
- `V3LogMelModel` / `MCAFModel`：A/C 模型封装，不修改 V5Model 核心文件。
- `scripts/train_v3.py`：从零训练入口（不加载 V2 checkpoint）。
- `scripts/eval_v3.py`：5 窗验证评估；支持固定种子的合成白/粉红噪声。
- `scripts/run_unit_tests.py`：unittest 运行与 JSON 汇总。

---

## 3. 单元测试结果

`outputs/V3_mCAF/metrics/unit_tests.json`：

```json
{
  "tests": 6,
  "failures": 0,
  "errors": 0,
  "skipped": 0,
  "ok": true
}
```

覆盖内容：

1. 形状：`(B,1,128,501)`；
2. CPU/GPU 前向；
3. 反向传播与梯度有限性；
4. 非负性；
5. 行/列边缘误差（Sinkhorn）；
6. 功率转 dB 语义与 `AmplitudeToDB` 一致；
7. 保存/加载一致性；
8. 不同初始化的 Sinkhorn 收敛；
9. 模型封装输出 `(B,182)`。

---

## 4. 前端尺度与能量探测

`outputs/V3_mCAF/metrics/frontend_probe.json`（同一 5 s 音频）：

| 前端 | shape | min | max | mean | std |
|---|---|---:|---:|---:|---:|
| LogMel | [1, 1, 128, 501] | -100.00 | 39.33 | -13.67 | 17.97 |
| mCAF | [1, 1, 128, 501] | -69.06 | 37.68 | -3.36 | 9.93 |

- 滤波器：128×513，min=1.38e-04，max=0.909；
- 行边缘误差 9.54e-07，列边缘误差 3.58e-07；
- 逐帧功率比 mean=1.000000，max|dev|=5.36e-07。

**说明**：形状与 dB 语义一致；mCAF 的均值/方差与 LogMel 不同（滤波器增益与选择性不同），A/C 均从零训练，不做额外标准化，避免引入“前端+归一化”混杂。

---

## 5. Smoke Test（200 训练样本 / 100 验证样本 / 2 epoch）

| 组 | 参数量 | best epoch | head-crop val F1 | 训练耗时 | 显存峰值 |
|---|---:|---:|---:|---:|---:|
| A LogMel | 507190 | 1 | 0.0013 | 0.1 min | 135.0 MB |
| C mCAF | 572854 | 0 | 0.0010 | 0.1 min | 163.9 MB |

- 两组均无 NaN/Inf；梯度自检通过（C 的 `frontend.log_w` 有梯度，参数更新自检通过）；
- 2 epoch/200 样本的指标没有解释力，Smoke 只验证流程与数值稳定性，不作为研究结论。

---

## 6. Pilot（全量 train/val，30 epoch，seed 42，从零训练）

| 组 | 参数量 | best epoch | head-crop val F1 | 5 窗 val Acc | 5 窗 val Macro-F1 | 5 窗 val Weighted-F1 | 训练耗时 | 显存峰值 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A LogMel | 507190 | 23 | 0.3212 | 0.6004 | 0.3963 | 0.5802 | 34.3 min | 466.6 MB |
| C mCAF | 572854 | 22 | 0.3469 | 0.6307 | 0.4150 | 0.6125 | 35.3 min | 548.9 MB |

差值（C−A，百分点）：

- 5 窗 Acc：3.03 pp
- 5 窗 Macro-F1：1.87 pp
- 5 窗 Weighted-F1：3.23 pp

> Pilot 为单 seed，只用于判断“是否值得进入 3 seeds 正式实验”，不构成最终结论；不得据此宣称 mCAF 优于/劣于 LogMel。

---

## 7. D/E 组决策记录

- **D 组取消**：列随机约束已保证逐帧功率和守恒；额外能量正则与该等式重复。平方和/对数能量约束无明确定义，未采用。
- **E 组未开展**：当前环境无 `leaf_audio`，不安装新依赖、不伪造结果。报告中标注“依赖不可用”。

---

## 8. 复现命令

```powershell
conda activate mamba
cd D:\Projects\MambaBird
python research\V3_mCAF\scripts\run_unit_tests.py
python research\V3_mCAF\scripts\train_v3.py --frontend logmel --seed 42 --epochs 30 --batch 32 --workers 4 --tag pilot
python research\V3_mCAF\scripts\train_v3.py --frontend mcaf --mode sinkhorn --seed 42 --epochs 30 --batch 32 --workers 4 --tag pilot
python research\V3_mCAF\scripts\eval_v3.py --frontend logmel --run-dir <A_run_dir>
python research\V3_mCAF\scripts\eval_v3.py --frontend mcaf --run-dir <C_run_dir>
```

训练产物在 `outputs/V3_mCAF/runs/`，日志在 `outputs/V3_mCAF/logs/`，配置快照与 `split.json` 随 run 保存。

---

## 9. 是否具备正式实验条件的核对

| 条件 | 状态 |
|---|---|
| 数学定义清晰（矩形 OT，不冒充双随机） | 通过 |
| Sinkhorn 行/列边缘误差 < 1e-3 | 通过（约 1e-6） |
| 前端形状与 dB 语义对齐 | 通过 |
| 梯度可达前端参数 | 通过（可微 SpecAugment） |
| 单元测试 | 通过（6/6） |
| Smoke 无 NaN/Inf、参数更新 | 通过 |
| A/C Pilot 可完整训练 30 epoch | 通过 |
| 5 窗评估流程可用 | 通过 |
| 训练预算 | 单 run 约 34.3/35.3 min；9 runs 约 5–6 h，接近预算上限 |
| 测试集未使用 | 通过（全部 run 标记 false） |

---

## 10. 风险与限制

1. mCAF 输出分布与 LogMel 不同（mean/std 差异），可能影响优化；Pilot 结果显示 C 能正常学习。
2. 单 seed Pilot 不能作为优劣结论；必须 3 seeds + 统计检验。
3. 合成噪声不等同真实野外验证。
4. 矩形 OT 只保证功率和，不保证 L2/对数能量。
5. 训练时间偏高（A 34.3 min）；正式 9 runs 接近 6 h，需确认排期。
6. 未做 B 组 Pilot（正式前需补 B 的单 seed 或直接 3 seeds）。

---

## 11. 结论与建议

- 实现与测试层面：**具备进入正式实验的条件**（数学、数值、梯度、形状、评估、复现文件均通过）。
- 研究价值层面：Pilot 显示 C 相对 A 的 5 窗 Macro-F1 差值为 **1.87 pp**（单 seed，不构成结论）。
- 建议：若人工确认，正式实验按 A/B/C × seeds 42/43/44 执行；B 组先补 1 seed 检查是否正常学习；D 取消、E 未开展；最终候选冻结后再做一次 test 评估。
- 在人工确认前，**不启动 12 次正式训练**。

---

## 12. 附件

- `outputs/V3_mCAF/mcaf_math_design.md`：数学设计定稿
- `outputs/V3_mCAF/V3_pilot_results.csv`：Pilot/Smoke 汇总表
- `outputs/V3_mCAF/metrics/unit_tests.json`：单元测试结果
- `outputs/V3_mCAF/metrics/frontend_probe.json`：前端尺度/能量探测
- `outputs/V3_mCAF/audit/V3_project_audit.md`：第一阶段审计
