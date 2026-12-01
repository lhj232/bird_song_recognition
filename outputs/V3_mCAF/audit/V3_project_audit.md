# V3 mCAF 项目审计报告

生成时间：2026-11-27
审计范围：`D:\Projects\MambaBird` 现有数据、特征前端、模型、训练/验证/测试、配置、指标与产物
审计方式：只读检查（文件枚举、源码阅读、一次前向探测），**未修改任何现有文件**
审计结论：现有工程可复用；mCAF 目前只有空模块与配置占位，需要以独立包实现

---

## 0. 审计方法与边界

- 只读取源码、配置、实验产物与元数据；未写入 `mambabird/`、`scripts/`、`web_app/`、`experiments_v5/`、`outputs/v5_*`、`outputs/v6_*`。
- 未启动训练，未加载/覆盖任何正式权重。
- 环境未升级/降级：Python 3.10.20、torch 2.1.1+cu118、torchaudio 2.1.1+cu118、mamba_ssm 1.1.3、onnxruntime 1.23.2、numpy 1.26.4、scikit-learn 1.7.2。
- GPU：RTX 4060 Laptop 8 GB；CUDA 11.8 可用。
- 磁盘：D: 剩余约 96.5 GB。
- 本报告位于 `outputs/V3_mCAF/audit/`，属于新增目录，不影响已有实验。

---

## 1. 项目结构（与 V3 相关的部分）

顶层目录：

```
configs/            配置（data/frontend/backbone/topology/train/v5/experiments）
data_raw/           BirdCLEF2024 原始数据
data_processed/     预处理产物
mambabird/          核心 Python 包
  frontend/         声学前端（LogMel、registry；mcaf 为空占位）
  backbone/         AudioMamba、ResNet18 等
  data/             数据集、划分、音频预处理、标签映射
  models/           拓扑融合等模型
  trainer/          训练循环、可复现性
  v5/               V5 模型/训练/随机裁剪/SpecAugment/LNRF/部署
  metrics/          分类指标
  topology/         持续同调与 PI（V4 方向）
  compression/      蒸馏/剪枝/量化（空实现）
  deploy/           部署（空实现）
scripts/            训练/评估入口（scripts/v5/*）
experiments_v5/     V5 正式实验（M0/M1/M2、20/182 类、多种子）
outputs/            V5/V6/V7 产物、冻结结果、系统集成
web_app/            FastAPI + Vue 系统
tests/              既有测试
```

与 V3 直接相关的源码：

| 用途 | 文件 |
|---|---|
| 前端抽象基类 | `mambabird/frontend/base_frontend.py` |
| Log-Mel 前端 | `mambabird/frontend/logmel_frontend.py` |
| 前端注册器 | `mambabird/frontend/registry.py` |
| mCAF 占位 | `mambabird/frontend/mcaf/__init__.py`（仅 docstring） |
| mCAF 配置占位 | `configs/frontend/mcaf.yaml` |
| 音频读取/重采样 | `mambabird/data/preprocessing/audio_cleaning.py` |
| 数据集与划分 | `mambabird/data/datasets/birdclef_dataset.py` |
| 标签映射 | `mambabird/data/preprocessing/label_parser.py` |
| V5 模型 | `mambabird/v5/models.py`、`mambabird/backbone/mamba/audio_mamba.py` |
| SpecAugment | `mambabird/v5/specaugment.py` |
| 随机裁剪数据集 | `mambabird/v5/random_crop.py` |
| 训练循环 | `mambabird/v5/trainer.py`、`trainer_auc.py` |
| B42 训练入口 | `scripts/v5/train_fa2_randomcrop.py` |
| A42 训练入口 | `scripts/v5/train_fa2.py` |
| 五窗口评估 | `scripts/v5/run_fa2_eval.py`、`run_multiview_eval.py` |
| 指标 | `mambabird/metrics/classification_metrics.py` |
| 可复现性 | `mambabird/trainer/reproducibility.py` |

---

## 2. 数据与划分

### 2.1 数据规模

- 元数据：`data_raw/birdclef2024/train_metadata.csv`，共 24,459 条音频（表头 + 24,459 行）。
- 类别：182 个 `primary_label`，对应 `train_audio/` 下 182 个类别目录。
- 音频文件：24,459 个，约 7.28 GB。
- 采样率：BirdCLEF2024 训练音频为 32 kHz；代码对非 32 kHz 有重采样兜底路径。

### 2.2 划分方式

- 划分函数：`split_metadata()`（`birdclef_dataset.py:168-191`）。
- 规则：`metadata_df.sample(frac=1, random_state=seed)` 后按 0.8/0.1/0.1 切分。
- **固定种子 42**：训练脚本 `train_fa2_randomcrop.py:209` 调用 `split_metadata(df, 0.8, 0.1, 0.1, 42)`，与实验 seed（42/43/44）无关；即三种子共用同一划分。
- 数量：train 19,567 / val 2,445 / test 2,447（合计 24,459）。
- 训练脚本硬断言：`len(train)==19567 and len(val)==2445`（`train_fa2_randomcrop.py:221`）。
- 划分指纹（B42 seed44 的 `run_summary.json`）：
  - train sha256：`f8b9c3ef6b4cc6271c0092d72a84a3c256f234754adf290abb5727ecc002db6a`
  - val sha256：`f3ab67b710b9fd951f47ab5af44886c49a5fc3bd9a7bbeea22635aaaee3b735e`
  - train/val 交集：0
- 类别在场数：验证集 174 类、测试集 169 类（与既有报告一致，182 类中有部分类别在验证/测试中无样本）。
- **测试集状态**：B42 训练脚本只构建 `te` 但不使用；`run_summary.json` 明确 `not_evaluated_test: true`。V3 必须延续“测试集不参与选择”的纪律。

### 2.3 数据读取与波形缓存

- 训练/验证使用 `RandomCropAudioDataset` / `HeadCropAudioDataset`（`random_crop.py`）：
  - 32 kHz 文件优先 `torchaudio.info` + `torchaudio.load(frame_offset, num_frames)` 直接 seek；
  - 非 32 kHz 走 `load_and_resample()`（`torchaudio.transforms.Resample`）后裁剪；
  - 训练随机起点，验证固定头部；
  - 每个 worker 独立随机源（`base_seed*100003 + worker_id`）。
- 另一条数据管线 `mambabird/v5/data.py` 支持 `wave_cache_dir` 的 int16 memmap；`configs/v5/base_182.yaml` 指向 `outputs/wave_cache_v5_182cls`，但该目录当前不存在；B42 训练使用 `pipeline: raw_decode`，直接解码原始音频。V3 不应依赖不存在的缓存。

---

## 3. 特征提取（重点）

### 3.1 权威实现：LogMelFrontend

文件：`mambabird/frontend/logmel_frontend.py`

实现链：

```
torchaudio.transforms.MelSpectrogram(
    sample_rate=32000, n_fft=1024, win_length=1024, hop_length=320,
    f_min=0, f_max=16000, n_mels=128, power=2.0)
→ AmplitudeToDB(stype="power")
→ unsqueeze(1)
```

关键事实：

| 项 | 实际值 |
|---|---|
| 输入 | `(B, 160000)` 波形（5 s × 32 kHz） |
| STFT | n_fft=1024，win=1024，hop=320，center=True（torchaudio 默认） |
| 频率 bin | 513（0–16 kHz） |
| 输出 | `(B, 1, 128, 501)` |
| 物理量 | 功率谱（power=2），再取 dB |
| 归一化 | **前端不做归一化**；dB 值直接进 `input_proj` |
| dB 范围 | 探测值约 −100 ～ +19.5 dB（min 由 log 下钳位导致） |
| 帧数 | `1 + floor(160000/320) = 501` |

一次只读探测（未改文件）：

```
wave (160000,) → feat (1, 1, 128, 501), float32
min -100.000, max 19.508
```

### 3.2 其他 Log-Mel 实现（不可混用）

1. `web_app/backend/services/audio_service.py` 的 `_logmel()`：22050 Hz / n_fft=2048 / hop=512，**与模型输入不一致**；仅历史展示用。
2. `web_app/backend/services/audio_spectra.py`：按 32 kHz / 1024 / 1024 / 320 / 128 / fmax 16 kHz 复刻模型输入，用于网页频谱显示；与 `LogMelFrontend` 同源，但属于展示层。
3. `mambabird/models/topology_fusion.py`：通过 `build_frontend` 复用 `LogMelFrontend`，不另写一套。
4. 评估脚本（`run_fa2_eval.py` 等）直接调用模型内部前端，不重复实现。

**V3 结论**：mCAF 必须与 `LogMelFrontend` 对齐输出形状 `(B,1,128,T)`，并且只在“模型内部前端”这一层替换；不要改 `audio_service._logmel()` 或网页频谱实现。

### 3.3 SpecAugment

- 实现：`mambabird/v5/specaugment.py`，`time_masks=2, time_width=20, freq_masks=2, freq_width=16, fill=mean`。
- 位置：`SpecAugModel.forward` 在 `self.frontend(waveform)` 之后、主干之前插入；`self.training` 且 `enabled` 时生效，eval 关闭。
- 参数：SpecAugment 无可训练参数，state_dict 键不变。
- 支持模型：M0/M1/M2；B42 使用的 `M0LNRFModel` 继承 `SpecAugModel`，同样在 LNRF 之前做增强。
- **对 V3 的含义**：mCAF 作为前端替换后，SpecAugment 仍作用在 mCAF 输出上；若 mCAF 输出不是 dB 尺度，`fill=mean` 的语义会变化，需要在 V3 中显式决定是否沿用。

---

## 4. 模型与输入格式

### 4.1 AudioMamba

`mambabird/backbone/mamba/audio_mamba.py`：

```
输入 (B, 1, 128, T)
→ permute(0,3,1,2) → view(B, T, 128)
→ Linear(128, d_model=128)
→ 4 × [LayerNorm → Mamba → 残差]
→ final LayerNorm → Dropout(0.1) → mean(dim=1)
→ Linear(128, 182)
```

约束：前端输出必须是 `(B, 1, 128, T)`；`n_mels` 必须为 128，否则 `input_proj` 维度不匹配。

### 4.2 V5Model 前端绑定

`mambabird/v5/models.py:105`：

```python
self.frontend = LogMelFrontend(frontend_config=cfg["frontend"], sample_rate=cfg["data"]["sample_rate"])
```

**前端是硬编码在 `V5Model.__init__` 里的**；`build_frontend`/registry 只被 V4 拓扑融合模型使用。V3 若要接入 mCAF，有两个选择：

- A. 在 `research/V3_mCAF` 内写 `MCAFModel(V5Model)` 子类，`super().__init__` 后替换 `self.frontend`（不改核心）；
- B. 给 V5Model 增加可配置前端（会修改现有文件，风险较高，不推荐）。

推荐 A。

### 4.3 现有模型与参数量

| 模型 | 类 | 前端 | 参数量 |
|---|---|---|---|
| M0 | `SpecAugModel`（model_type=m0） | LogMel | 507,190 |
| A42 | `M0LNRFModel` | LogMel + LNRF | 507,248 |
| B42 | `M0LNRFModel` | LogMel + LNRF | 507,248 |
| Perch-MLP | ONNX + MLP | 原始波形 | 头 883,382 |
| Fusion | A42 + Perch | 两路特征 | 984,872 |

LNRF（`mambabird/v5/freq_nonlinear.py`）是 Log-Mel 之后的 58 参数频率残差分支，不是可学习滤波器前端；V3 不应把它当作 mCAF 的已有实现。

---

## 5. 训练、验证与测试流程

### 5.1 训练入口

`scripts/v5/train_fa2_randomcrop.py`（B42 正式入口）：

1. 读取 `configs/v5/base_182.yaml`，命令行覆盖 seed/epochs/workers/out-root；
2. `split_metadata(..., 42)` 固定划分；
3. 构建 `RandomCropAudioDataset`（训练随机裁剪）与 `HeadCropAudioDataset`（验证固定头部）；
4. `set_seed(seed, deterministic=True)`；构造 A′ 探针模型并保存 RNG 状态，再回到同一起点构造 FA-2，做 CRN 对齐；
5. 从 V2 checkpoint 初始化主干（`load_head=false`，48 个张量）；
6. 固定探针 batch（验证集前 64 条，无增强）+ 梯度探针；
7. `FA2Trainer.fit()`：30 epoch，Focal(0.25,2)、AdamW(5e-4,1e-4)、Cosine T_max=30、bs32、梯度裁剪 5.0；
8. 每个 epoch 在验证集（头部裁剪）计算 loss/acc/macro-F1；按 `f1_macro` 保存 `best.pt`；
9. 训练结束加载 best，写 `run_summary.json`、`history.csv`、`per_class_metrics_best.csv` 等；
10. **不评估测试集**。

### 5.2 验证与测试协议

- 训练期验证：val 集每条取头部 5 秒，单窗口指标。
- 最终评估：`scripts/v5/run_fa2_eval.py` / `run_multiview_eval.py` 对每条音频取 5 个窗口（起点 0/25/50/75/100%），对 5 窗概率取平均后计算指标。
- 指标：Accuracy、Macro-F1(182)、Macro-F1(174)、Weighted-F1、ROC-AUC（174 类）等。
- 测试集：一次性使用；B42 的 `run_summary` 明确 `not_evaluated_test: true`。

### 5.3 资源实测（B42 seed44）

- 参数量 507,248；GPU 峰值显存 610 MB；
- 每 epoch 中位数 31.5 s；30 epoch 训练约 1,006 s（16.8 min）；
- 磁盘权重 `best.pt` 约 6.1 MB。

据此估算：单次 30 epoch 训练约 17 min；5 个实验组 × 3 seeds ≈ 15 次 ≈ 4.3 h（不含评估与低 SNR 推理）。

---

## 6. 配置、随机性与可复现性

- 基础配置：`configs/v5/base_182.yaml`（数据、前端、主干、模型、训练）。
- B42 实际配置快照：`outputs/v6_fa2_randomcrop/runs/*/config_snapshot.yaml`，含 `specaugment.enabled=true`。
- 随机性：
  - `set_seed(seed, deterministic=True)`（`mambabird/trainer/reproducibility.py`）；
  - DataLoader 训练 generator 固定 seed；
  - 随机裁剪每个 worker 独立 RNG（`base_seed*100003 + worker_id`）；
  - 训练脚本保存 `rng_state.json` 与 `git_commit.txt`。
- 记录：`config_snapshot.yaml`、`history.csv`、`run_summary.json`、`per_class_metrics_best.csv`、`val_scores_best.npz`、`checkpoints/best.pt`、`last.pt`。
- 已知元数据不一致：B42 `run_summary.json` 顶层 `train_crop: "head"`，但 `split.train_crop: "random"` 且实际使用 `RandomCropAudioDataset`。V3 不应复制该字段错误，应以实际数据集类为准。

---

## 7. 指标与结果保存

- 指标实现：`mambabird/metrics/classification_metrics.py`（sklearn accuracy / f1 macro）。
- 训练循环内部还计算 macro-F1(174)、weighted-F1、ROC-AUC 等（`v5/trainer.py`）。
- 结果保存：实验目录（`experiments_v5/` 或 `outputs/v6_fa2_randomcrop/runs/`）下按 run 隔离；不覆盖历史。
- V3 应沿用“每 run 独立目录 + config 快照 + history + best/last + summary”的结构，统一放到 `outputs/V3_mCAF/`。

---

## 8. 现有权重与实验（可参考，不可改）

- M0：`experiments_v5/v5_182cls_m0_s42_20261122_123302/checkpoints/best.pt`（V2 初始化，LogMel）。
- A42：`outputs/v5_fa2/runs/V5_FA2_LNRF_seed42_m0lnrf_s42_20261123_163105/checkpoints/best.pt`。
- B42：`outputs/v6_fa2_randomcrop/runs/V5_FA2_RANDCROP_m0lnrf_s4{2,3,4}_*/checkpoints/best.pt`。
- Perch/Fusion：`outputs/v6_perch_fusion/`。
- 冻结清单：`outputs/final_research/model_checkpoint_manifest.csv`、`SHA256SUMS.txt`。

**注意**：这些模型均以 V2 LogMel checkpoint 初始化主干，V3 若改变前端，直接复用该初始化会造成输入分布不匹配；V3 的主对照应从零训练（见第 11 节）。

---

## 9. 兼容性与风险清单

| # | 问题 | 影响 | 处理建议 |
|---|---|---|---|
| R1 | `mambabird/frontend/mcaf/__init__.py` 只有 docstring | mCAF 未实现 | 在 `research/V3_mCAF` 独立实现，不改该占位文件 |
| R2 | `configs/frontend/mcaf.yaml` 只有参数 | 不能直接训练 | 作为参考，V3 用自己的 configs 并校验参数 |
| R3 | registry 中 mCAF 被注释 | 无法通过 `build_frontend` 构建 | V3 本地构建，或仅在研究包内注册 |
| R4 | V5Model 硬编码 LogMelFrontend | 不能通过配置切换前端 | 用 `MCAFModel(V5Model)` 子类替换 `self.frontend` |
| R5 | 矩形矩阵 M×F（128×513） | 不能直接称“双随机” | 采用矩形最优传输：行边缘 F/M、列边缘 1；见第 10 节 |
| R6 | 前端输出 dB 无归一化 | mCAF 输出尺度若不同，`input_proj` 初始化/学习率需重新匹配 | 从零训练；对 mCAF 输出做固定 log 压缩并记录统计 |
| R7 | 无 pytest | 测试无法用 pytest | 用 `unittest`（标准库）或脚本断言，输出 JSON/Markdown |
| R8 | LEAF 未安装（`leaf_audio=False`） | 无法做 E 组 | 不伪造；E 组标记“未开展（依赖不可用）”，或用明确标注的替代前端 |
| R9 | 波形缓存目录不存在 | 不能依赖缓存 | 使用 `raw_decode`（与 B42 一致） |
| R10 | 训练脚本硬断言 19567/2445 | 小样本 smoke 直接跑会失败 | V3 写独立入口，不复制断言；subset 用独立配置 |
| R11 | 多套 Log-Mel（网站 22050） | 误用会导致特征不一致 | V3 只使用 `LogMelFrontend` |
| R12 | `run_summary.train_crop` 字段不一致 | 元数据误读 | V3 以数据集类为准并在 summary 中写清 |
| R13 | 8 GB 显存 | 大 batch/长序列可能 OOM | 沿用 bs32；mCAF 只增加少量显存；smoke 先测峰值 |
| R14 | 测试集一次性 | 反复评估会污染结论 | V3 开发只用 val；test 只在最终冻结后评估一次 |

---

## 10. mCAF 数学设计建议（审计阶段结论，待实现验证）

### 10.1 为什么矩形矩阵不能叫双随机

双随机矩阵要求方阵且行和=列和=1。mCAF 的滤波器矩阵 `W ∈ R^{M×F}`（M=128，F=513）不是方阵，不能同时满足行和=1、列和=1。

推荐采用**矩形最优传输（entropic OT）**：

- 行边缘：`r_i = F/M`（每个滤波器的总权重相同）；
- 列边缘：`c_j = 1`（每个频率 bin 的功率被完整分配到各滤波器）；
- 总质量一致：`Σ_i r_i = F = Σ_j c_j`。

这组边缘下，`Y = W P` 满足：

```
Σ_m Y_mt = Σ_f P_ft · (Σ_m W_mf) = Σ_f P_ft
```

即**功率谱总和逐帧守恒**（在线性功率域）。这是可验证的“能量约束”，但只保证一阶功率和，不保证平方和/欧氏范数守恒；不能写成“任意信号总能量严格不变”。

### 10.2 Sinkhorn 实现

- 参数化：`logits ∈ R^{M×F}`，`K = exp(logits)`（或 softplus），在 log 域做 Sinkhorn：
  - `log_K = logits`
  - 交替更新 `log_u = log_r - logsumexp(log_K + log_v, dim=1)`
  - `log_v = log_c - logsumexp(log_K + log_u, dim=0)`
  - `W = exp(log_K + log_u + log_v)`
- 迭代 20 次（可配置）；记录行/列边缘最大绝对误差与收敛曲线。
- 初始化：用 Mel 滤波器组（128×513）作为 `K` 的初值（非负），再投影到目标边缘；这样起点接近 LogMel，便于对照。
- 数值：log 域避免下溢；输出 `W` 非负；检查 NaN/Inf。

### 10.3 模块接口

```
波形 (B,160000)
→ STFT 功率谱 P (B,513,501)（torchaudio，power=2）
→ mCAF: Y = W P (B,128,501)
→ log 压缩 L = log(Y + eps)（或 10log10）
→ (B,1,128,501)
```

- M=128 与 AudioMamba 兼容；T=501。
- 训练期可缓存 STFT？不建议：前端需端到端可微；STFT 计算量小。
- Sinkhorn 每步重算（65k 元素，20 次迭代，开销可忽略）；eval 可缓存 `W`。

### 10.4 能量约束

- 首选：列边缘=1（结构约束，天然守恒）；损失中加 `L_energy = mean_t((Σ_m Y_mt - Σ_f P_ft)/(Σ_f P_ft+eps))²` 作为数值监控/正则，预期接近 0。
- 备选：对 `log` 后的特征做逐帧能量归一化，但这会改变任务难度，需单列为消融。
- 不建议把“双随机”当作能量守恒的证明；报告中只写“列随机（column-stochastic）保证线性功率和守恒”。

### 10.5 与 LEAF 的差异

- LEAF：Gabor 初始化 + 可学习卷积 + PCEN + 低通；前端参数与后端联合训练。
- mCAF（本设计）：Mel 初始化 + 非负滤波器矩阵 + 矩形 OT 边缘约束 + 可选能量正则；不引入 PCEN。
- 两者都是可学习前端，但约束方式与归一化不同；比较时需说明。

### 10.6 与现有流程的兼容

- 输出 `(B,1,128,501)`，可直接替换 `self.frontend`。
- 由于 LogMel 为 dB、mCAF 为 log-power，数值尺度不同；从零训练时由 `input_proj` 自行适配。
- SpecAugment 作用在 mCAF 输出上；`fill=mean` 对 log-power 仍可用，但需在报告中说明。
- 评估协议不变（5 窗平均、macro-F1、Accuracy）。

---

## 11. 推荐的 V3 最小改动方案

### 11.1 目录（仅新增）

```
research/V3_mCAF/
  README.md
  configs/            # base/ablation/snr
  models/mcaf.py      # MCAFFrontend、MCAFModel(V5Model)
  models/sinkhorn.py  # log-domain 矩形 OT
  models/energy.py
  tests/              # unittest
  scripts/            # train/eval/smoke/low-snr
outputs/V3_mCAF/
  audit/ logs/ figures/ checkpoints/ metrics/
```

### 11.2 需要“新建”而不是“修改”的部分

- `MCAFFrontend(BaseFrontend)`：波形 → STFT → 矩形 OT 滤波 → log。
- `MCAFModel(V5Model)`：继承 V5Model，替换 `self.frontend`；不修改 `mambabird/v5/models.py`。
- V3 训练入口：复制 B42 入口的训练循环思路，但**从零训练**、不加载 V2 checkpoint、不做 CRN 对齐（因为没有 A′ 初始化差异）；保留相同优化器/损失/epoch/增强。
- V3 评估：复用 5 窗协议与指标函数，不修改 `run_fa2_eval.py`。
- 不改 `model_config.py`、不改 Web 系统、不改 V5/V6/V7 产物。

### 11.3 公平性设计（关键）

现有 M0/A42/B42 均由 V2 LogMel checkpoint 初始化；mCAF 输入分布不同，不能复用该初始化。V3 主实验建议：

- A：LogMel（从零训练，同架构同超参）
- B：可学习滤波器（无 Sinkhorn，非负 + 行归一化）
- C：可学习滤波器 + 矩形 OT 约束（列边缘=1，行边缘=F/M）
- D：C + 能量正则
- E：LEAF（依赖不可用，标注未开展）

所有组均从零训练 30 epoch、同优化器/调度/增强/划分；报告时说明“与现有 B42 不可直接比较（初始化不同）”，B42 仅作参考。

### 11.4 数据与低 SNR

- 只用 train/val；test 冻结。
- 低 SNR：从 val 原始波形生成固定噪声（white/pink），SNR 20/10/5/0 dB，固定 seed 与每文件偏移，保存 `noise_manifest.csv`；所有组共享同一噪声文件。
- 评估：5 窗平均后按 SNR 分别报告 Accuracy/Macro-F1，不合并成单一均值。
- 合成噪声实验不得写成真实野外验证。

### 11.5 统计与判定

- 3 seeds（42/43/44）；报告均值±标准差、百分点差、配对 bootstrap 95% CI。
- 判定：C/D 相对 A 在多个 seed 与低 SNR 下稳定正向才进入“值得继续”；否则保留负结果。
- 不以测试集调参；不以单一 seed 下结论。

### 11.6 资源与节奏

- 单 run ~17 min；A/B/C/D × 3 seeds = 12 runs ≈ 3.5–4 h；加低 SNR 推理与评估，约 5–6 h。
- 顺序：单元测试 → smoke（200 样本、2 epoch）→ 1 seed pilot（A/C）→ 正式 3 seeds。
- 若 pilot 中 C 明显不学习或 NaN，先修实现，不扩大实验。

---

## 12. 待人工确认的问题

1. **初始化策略**：V3 主实验是否接受“从零训练”的 A 基线（与现有 B42 的 V2 初始化不同）？若不接受，需要另设“V2 初始化敏感性”实验，但仍不能把 mCAF 直接套 V2 权重。
2. **E 组（LEAF）**：当前环境无 `leaf_audio`，是否允许跳过并在报告中注明“依赖不可用”？不建议为它改动环境。
3. **测试集**：是否同意 V3 开发期完全不碰 test，只在最终冻结后评估一次？
4. **低 SNR 噪声**：是否允许只用合成白/粉红噪声（无真实野外噪声数据）？报告中会明确标注。
5. **计算窗口**：正式实验约 5–6 h，是否一次性排期？

---

## 13. 审计结论

- 现有工程具备完整的 182 类数据、固定划分、LogMel 前端、AudioMamba 训练/评估、五窗口协议与实验记录，可作为 V3 的基础。
- **mCAF 目前没有实现**：`mcaf/__init__.py` 为空，registry 注释，`mcaf.yaml` 仅参数；不能把现有 LNRF 当作 mCAF。
- 矩形滤波器矩阵不能用方阵双随机定义；推荐“列边缘=1、行边缘=F/M”的矩形 OT 约束，并在报告中严格区分“功率和守恒”与“总能量守恒”。
- V3 应完全新增 `research/V3_mCAF` 与 `outputs/V3_mCAF`，通过 `MCAFModel(V5Model)` 子类替换前端，不改核心文件、不改现有实验、不碰测试集。
- 下一步：实现 Sinkhorn/矩形 OT 与 mCAF 模块 → 单元测试（形状、非负、边缘误差、能量、梯度、CPU/GPU、保存加载）→ smoke → pilot → 正式多种子实验。

---

## 附：审计证据（文件与行号）

| 证据 | 位置 |
|---|---|
| LogMel 实现 | `mambabird/frontend/logmel_frontend.py:32-57` |
| V5Model 前端硬编码 | `mambabird/v5/models.py:105` |
| AudioMamba 输入格式 | `mambabird/backbone/mamba/audio_mamba.py:59-71` |
| SpecAugment 位置 | `mambabird/v5/specaugment.py:125-136` |
| 随机裁剪数据集 | `mambabird/v5/random_crop.py:77-112` |
| 固定划分 seed=42 | `scripts/v5/train_fa2_randomcrop.py:209` |
| 划分断言 19567/2445 | `scripts/v5/train_fa2_randomcrop.py:221` |
| 测试集未评估 | `scripts/v5/train_fa2_randomcrop.py:319` |
| 训练超参 | `outputs/v6_fa2_randomcrop/runs/*/config_snapshot.yaml:80-103` |
| 训练成本 | `outputs/v6_fa2_randomcrop/runs/*/run_summary.json` |
| mCAF 占位 | `mambabird/frontend/mcaf/__init__.py` |
| 前端注册表 | `mambabird/frontend/registry.py:16-20` |
| 指标实现 | `mambabird/metrics/classification_metrics.py:16-38` |

---

**审计声明**：本阶段未修改任何现有项目文件；仅新增 `outputs/V3_mCAF/audit/V3_project_audit.md`。后续实现阶段将严格限制在 `research/V3_mCAF/` 与 `outputs/V3_mCAF/`。
