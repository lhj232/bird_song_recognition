# V3 mCAF 复现说明

日期：2026-11-28
性质：记录已有实验事实与复现入口；本文档不执行训练、验证或测试。

---

## 1. 环境

| 项 | 版本/配置 |
|---|---|
| Python | 3.10.20 |
| PyTorch | 2.1.1+cu118 |
| torchaudio | 2.1.1+cu118 |
| CUDA | 11.8 |
| GPU | NVIDIA RTX 4060 Laptop 8 GB |
| 主要库 | numpy、pandas、scikit-learn、scipy、PyYAML |

未升级/重装任何环境依赖；`leaf_audio` 未安装，因此 E 组未开展。

---

## 2. 数据集与固定划分

- 数据：BirdCLEF2024，182 类，24,459 条音频；
- 元数据：`data_raw/birdclef2024/train_metadata.csv`；
- 音频：`data_raw/birdclef2024/train_audio/`；
- 划分：`split_metadata(df, 0.8, 0.1, 0.1, 42)`；
- train 19,567 / val 2,445 / test 2,447；
- 测试集名称哈希 `cbb6e0cdcbe9c43a…`，标签哈希 `0406eddcbff345dc…`；
- train/test、val/test 交集均为 0；
- 类别顺序 182 类，哈希 `4649309f0c01c5e2…`。

注意：test 为项目内部固定划分，不是 BirdCLEF 竞赛隐藏测试集。

---

## 3. LogMel 参考参数（A 组）

`mambabird/frontend/logmel_frontend.py`：

- 采样率 32,000 Hz，时长 5 s（160,000 点）；
- `n_fft=1024`、`win_length=1024`、`hop_length=320`、`center=True`、`pad_mode='reflect'`、Hann 窗；
- `n_mels=128`、`f_min=0`、`f_max=16000`；
- `MelSpectrogram(power=2.0)`；
- `AmplitudeToDB(stype="power", top_db=None)`；
- 输出 `(B,1,128,501)`；dB 最小 −100（amin=1e-10），无 top_db 截断。

mCAF 使用完全相同的 dB 语义：`10log10(clamp(Y,1e-10))`。

---

## 4. mCAF 数学公式

```
P = |STFT(x)|² ∈ R^{B×513×501}
W ∈ R^{128×513},  W >= 0
Y = W P
L = 10 log10(clamp(Y, 1e-10))
输出 = L.unsqueeze(1) ∈ R^{B×1×128×501}
```

矩形 OT 边缘：

```
Σ_m W_{m,f} = 1          （列和）
Σ_f W_{m,f} = 513/128   （行和）
Σ_{m,f} W_{m,f} = 513
```

由列和=1 可得逐帧功率和守恒：

```
Σ_m Y_{m,t} = Σ_f P_{f,t}
```

该式不保证 L2/对数能量守恒。

Sinkhorn（log 域，20 次迭代）：

```
log_u = log_r − logsumexp(log_K + log_v, dim=1)
log_v = log_c − logsumexp(log_K + log_u, dim=0)
W = exp(log_K + log_u + log_v)
```

初始化：Mel 行归一化 + 均匀平滑 1e-3，再取 log；否则 20 次迭代行误差约 0.35。

---

## 5. A/B/C 结构差异

| 组 | 前端 | 可训练参数 | 约束 |
|---|---|---|---|
| A | LogMel（torchaudio MelSpectrogram） | 0（前端） | 固定 Mel |
| B | `FreeFilterbank`：`W=softplus(log_w)` | 65,664 | 非负；无 Sinkhorn |
| C | `MCAFFrontend`：`W=Sinkhorn(log_w)` | 65,664 | 列和=1、行和=F/M |

- B/C 的 `log_w` 初始化使 step 0 的 W 完全相同（inverse-softplus）；
- 三组共享 AudioMamba 主干与 182 类分类头；
- A 总参数 507,190；B/C 572,854。

---

## 6. 训练超参数

| 项 | 值 |
|---|---|
| epochs | 30 |
| batch size | 32 |
| loss | Focal Loss(alpha=0.25, gamma=2.0) |
| optimizer | AdamW(lr=5e-4, weight_decay=1e-4) |
| scheduler | CosineAnnealing，T_max=30 |
| grad clip | 5.0 |
| SpecAugment | 2 个时间掩码（max 20）、2 个频率掩码（max 16），可微版本 |
| 选模 | val HeadCrop Macro-F1(182) 最大 |
| 初始化 | 全部从零；不加载 V2/V5/B42 |
| 数据加载 | 原始音频解码（无 wave cache） |
| workers | 4 |
| 随机种子 | 42、43、44 |

---

## 7. 验证集评估协议

- 每条验证音频取 5 窗：起点 `round(j*(L−N)/4)`，j=0..4；L≤N 时全 0；
- 每窗 softmax，5 窗概率算术平均，argmax；
- 指标：Accuracy、Macro-F1(182)、Weighted-F1；
- 选模与最终报告分离：训练期用 HeadCrop 单窗选 best，最终用 5 窗报告。

---

## 8. 最终测试协议

- 只评估 C42/C43/C44；每个 checkpoint 一次；
- 同一 5 窗位置与概率平均；
- 不重新训练、不选 epoch、不调阈值/参数；
- 测试样本 2,447；
- 结果：C42 42.80%、C43 42.61%、C44 42.62%（Macro-F1），均值 42.68±0.10%。

---

## 9. 重要代码路径

```
research/V3_mCAF/
  models/sinkhorn.py       矩形 Sinkhorn、Mel 初始化、FreeFilterbank
  models/mcaf.py           MCAFFrontend、V3SpecAugment、V3LogMelModel、MCAFModel
  scripts/train_v3.py      A/B/C 训练入口
  scripts/eval_v3.py       5 窗验证评估
  scripts/eval_test_v3.py  一次性测试评估
  scripts/run_formal_main.py  9 次正式训练编排
  scripts/analyze_formal.py   正式统计
  scripts/diagnose_formal.py  滤波器诊断
  scripts/audit_formal_statistics.py  统计复核
  scripts/verify_archive.py   归档完整性核查
  tests/                   8 项单元测试
```

数据/预处理代码：
- `mambabird/data/preprocessing/audio_cleaning.py`
- `mambabird/data/preprocessing/label_parser.py`
- `mambabird/data/datasets/birdclef_dataset.py`
- `mambabird/v5/random_crop.py`

---

## 10. 冻结清单与 SHA256 位置

- 候选清单：`outputs/V3_mCAF/formal_main/audit/C_candidate_freeze_manifest.json`
- 最终冻结：`outputs/V3_mCAF/formal_main/final_freeze/V3_final_freeze_manifest.json`
- 冻结前核对：`outputs/V3_mCAF/formal_main/final_freeze/verification.json`
- 统计复核：`outputs/V3_mCAF/formal_main/audit/V3_statistics_recheck.json`
- 归档核查：`outputs/V3_mCAF/final_archive/integrity_data.json`

冻结清单包含：
- C42/C43/C44 的 checkpoint/config/history/metrics SHA256；
- 模型、数据、评估代码 SHA256；
- Python/PyTorch/torchaudio/CUDA 版本；
- 类别顺序、测试集名称/标签哈希；
- seed、best epoch、选择依据、test_evaluated 状态。

---

## 11. 原始报告位置

| 内容 | 文件 |
|---|---|
| 正式主实验报告 | `outputs/V3_mCAF/formal_main/V3_formal_main_report.md` |
| 正式结果 CSV | `outputs/V3_mCAF/formal_main/V3_formal_main_results.csv` |
| 正式统计 JSON | `outputs/V3_mCAF/formal_main/V3_formal_main_stats.json` |
| 统计审计 | `outputs/V3_mCAF/formal_main/audit/V3_statistics_audit.md` |
| 最终测试报告 | `outputs/V3_mCAF/formal_main/final_test/V3_final_test_report.md` |
| 最终测试结果 | `outputs/V3_mCAF/formal_main/final_test/V3_final_test_results.csv` |
| 最终测试统计 | `outputs/V3_mCAF/formal_main/final_test/V3_final_test_stats.json` |
| 数学设计 | `outputs/V3_mCAF/mcaf_math_design.md` |
| 第二阶段报告 | `outputs/V3_mCAF/V3_phase2_report.md` |
| 正式前审查 | `outputs/V3_mCAF/V3_preformal_audit.md` |
| 归档报告 | `outputs/V3_mCAF/final_archive/V3_mCAF_final_archive_report.md` |
| 项目摘要 | `outputs/V3_mCAF/final_archive/V3_mCAF_project_summary.md` |
| 研究状态 | `outputs/V3_mCAF/final_archive/V3_research_status.md` |

---

## 12. 复现入口（仅记录，不执行）

```bash
# 单元测试
python research/V3_mCAF/scripts/run_unit_tests.py

# 单次训练（示例：C, seed42）
python research/V3_mCAF/scripts/train_v3.py --frontend mcaf --mode sinkhorn \
  --seed 42 --epochs 30 --batch 32 --workers 4 --tag reproduce

# 9 次正式训练编排
python research/V3_mCAF/scripts/run_formal_main.py

# 验证集 5 窗评估
python research/V3_mCAF/scripts/eval_v3.py --frontend mcaf --run-dir <run_dir>

# 最终测试（仅 C，且需另行授权）
python research/V3_mCAF/scripts/eval_test_v3.py --run-dir <C_run_dir> --out-dir <out_dir>
```

复现时必须使用固定划分 seed42；不得用测试集调参或选模。
