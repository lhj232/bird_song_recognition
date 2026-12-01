# V5 FA-2 / LNRF 冻结与系统接入报告

生成时间：2026-11-23 ｜ 性质：**冻结 + 兼容性检查 + 接入准备**（未训练任何模型）

---

## 0. 结论摘要

| 项 | 状态 |
|---|---|
| FA-2 研究版本冻结 | ✅ 已归档 38 个文件到 `outputs/v5_fa2/final_archive/`，逐文件 SHA256 校验，0 失败 |
| checkpoint 完整性 | ✅ 三种子均严格加载（57 键；LNRF 5 参数 + μ/σ 2 buffer），恢复后 state_dict **逐位一致** |
| 推理兼容性（10 项） | ✅ 9 项通过；**CPU 推理不可用**（`mamba_ssm` 的 CUDA-only 限制，A′ 与 FA-2 表现完全相同 → 非 FA-2 引入） |
| 五窗口评估可复现 | ✅ 三种子的头部窗口概率与五窗口平均均可**逐元素/精确**复现存档结果 |
| 系统接入 | ✅ 已按"仅追加"方式接入，`model_service.py` 逆向还原哈希与修改前**完全一致**（证明只加了一个 elif） |
| 部署候选 | **推荐三 seed 概率集成**（五窗口 F1 0.4456 / AUC 0.9675）；单模型兜底选 **seed42**（中位数，避免在验证集上挑最大值） |

---

## 1. 三种子实验结果（五窗口概率平均）

| Seed | A′ F1(182) | FA-2 F1(182) | ΔF1 | ΔF1 95% CI | FA-2 AUC | ΔAUC | FA-2 Acc |
|---|---:|---:|---:|---|---:|---:|---:|
| 42 | 0.3907 | 0.4105 | +1.98 pp | (+0.36, +3.77) | 0.9584 | +0.68 pp | 0.6434 |
| 43 | 0.3925 | 0.3998 | +0.73 pp | (−1.15, +2.70) | 0.9617 | +0.79 pp | 0.6450 |
| 44 | 0.3951 | 0.4314 | +3.63 pp | (+1.84, +5.27) | 0.9635 | +0.77 pp | 0.6450 |
| **汇总** | 0.3928 ± 0.0022 | 0.4139 ± 0.0161 | **+2.11 ± 1.45** | — | 0.9612 ± 0.0026 | **+0.75 ± 0.06** | 0.6445 |

**头部单窗口**（仅开头 5 秒）：ΔF1 = +1.56 / +1.55 / +1.96 pp（三种子均正，且幅度稳定）。
**逐窗口**：3 seed × 5 位置 = **15/15 为正**。
**新发现的部署候选**：三 seed 概率集成（五窗口 + 三模型平均）= Acc **0.6720**、F1(182) **0.4456**、AUC **0.9675** → 比最好的单模型（seed44 的 0.4314）再 **+1.42 pp F1**。

---

## 2. 统计局限性（必须与任何结论同读）

1. **Macro-F1：三种子平均 +2.11 pp，但跨种子配对 t 检验 p = 0.128（n=3，t 区间 −1.50 ~ +5.73 pp）**。方向一致（3/3）但幅度不稳定，**不能宣称统计显著**。
2. **Macro-AUC：+0.75 pp，配对 t p = 0.0023**，但 **n=3**，且三种子的验证集是同一份 2,445 条录音 → 该 p 值只反映"三个模型在同一验证集上的差异高度一致"，**不等于对总体的推断**。
3. **单种子 bootstrap 区间 ≠ 跨种子波动**：前者（±1~2 pp）回答"这份验证集上差值有多稳"，后者（std 1.45 pp）回答"换种子结论是否成立"。两者不可混用、不可相互替代。
4. **不能声称跨录音者泛化**：测试集（2,447 条）**至今未使用**，所有指标均为验证集（参与过 checkpoint 选择）。
5. **不能声称谐波/带边检测机制已被证明**：LNRF 有效只说明"局部频率非线性有用"这一相关性证据；核权重视觉化、分物种/分频带因果分析均未做。
6. **集成指标（0.4456）是在同一验证集上得到的**，与三种子选模共享该集合，因此**偏乐观**；真实部署表现需独立数据验证。

---

## 3. 模型结构说明

```
waveform (B, 160000)  @32 kHz, 5 s
  → LogMel (B, 1, 128, 501)          n_mels=128, n_fft=1024, hop=320, win=1024, fmin=0, fmax=16000
  → SpecAugment（仅训练；eval 自动关闭）
  → FA-1/LNRF 分支（本次新增的唯一结构）：
        z  = (X − μ) / σ                       μ=−23.422598, σ=20.915640（训练集统计，persistent buffer）
        U  = GELU( Conv2d(1→8, k=(5,1), pad=(2,0), replicate)(z) )
        R  = Conv2d(8→1, k=(1,1))(U)           ← 零初始化
        X' = X + β·R                           β 可学习标量（init 1.0）
  → permute → flatten(128) → input_proj Linear(128→128)   ← 原 M0，未改
  → 4 × [LayerNorm → Mamba(d_state=16, d_conv=4, expand=2) → +residual]
  → final_norm → dropout(0.1) → mean(dim=1) → classifier_head Linear(128→182)
```

- 参数量：**507,248**（M0 507,190 + LNRF 58；其中局部卷积 40+8、塌缩卷积 8+1、β 1，μ/σ 为 buffer 不计参数）
- 训练成本：31.9 s/epoch（A′ 28.0，+14%）；训练显存峰值 610 MB
- 推理成本：**0.42–0.47 ms / 5 秒片段**（bs=32，单卡），推理显存峰值 **356 MB**

---

## 4. checkpoint 完整性

| Seed | 路径 | best epoch | SHA256 | 键数 |
|---|---|---:|---|---:|
| 42 | `runs/V5_FA2_LNRF_seed42_m0lnrf_s42_20261123_163105/checkpoints/best.pt` | 26 | `aabcbd0bde930e6654d5af0972220e0bfbbfb936977b3d6234e470389638b9ee` | 57 |
| 43 | `runs/seed43/checkpoints/best.pt` | 18 | `d1db79dfbe9a5c7e5b5ea884aac44fc17c177fa412ee042da6b79ea7e50c69bb` | 57 |
| 44 | `runs/seed44/checkpoints/best.pt` | 20 | `0da03813e0609bcee177cbc1c9fb5d756a7c98b2ea64f5576bf3d0449dc79397` | 57 |

校验结果：
- `lnrf.mu` / `lnrf.sig` **在 checkpoint 中**（`persistent=True`），三种子数值均为 −23.422598 / 20.915640；
- 三种子 `load_state_dict(strict=True)` 全部成功，**无缺失键、无多余键**；
- 加载后 `state_dict` 与 checkpoint **逐位相同**（max\|Δ\| = 0.0e+00）；
- 参数量 507,248 一致。

---

## 5. 推理兼容性（10 项逐条）

| # | 检查项 | 结果 |
|---|---|---|
| 1 | μ/σ 是否经 persistent buffer 保存 | ✅ 在 checkpoint 中，加载后可恢复 |
| 2 | checkpoint 能否完整恢复 LNRF | ✅ 严格加载，逐位一致 |
| 3 | 推理模式是否关闭 SpecAugment | ✅ eval 两次前向逐位相同；train 模式仍可复现（增强路径正常） |
| 4 | LogMel 参数是否与训练一致 | ✅ n_mels=128, n_fft=1024, hop=320, fmin=0, fmax=16000, sr=32000；输出 (4,1,128,501) |
| 5 | 固定头部 5s 推理是否与训练评估一致 | ✅ 抽样 32 条重算，与存档 `probs_FA2[0]` **max\|Δ\|=0.00e+00**（三种子均通过） |
| 6 | 五窗口概率平均是否正确 | ✅ 用存档概率重算 F1/AUC 与 `metrics.json` **完全一致**（1e-9 内） |
| 7 | 输出是否为 182 类 | ✅ (B, 182)，float32 |
| 8 | CPU / CUDA 推理 | ⚠️ **CUDA 正常；CPU 不可用**（见下） |
| 9 | FP32 推理 | ✅ dtype=float32，结果有限 |
| 10 | 不修改 V1–V4 加载逻辑 | ✅ 哈希未变，三个 builder 均可导入并编译通过 |

### 关于 CPU 推理（重要，必须记录）

```
A′  CPU: RuntimeError: Expected x.is_cuda() to be true ...（causal_conv1d_cuda）
FA-2 CPU: 完全相同的错误
```

**这是 `mamba_ssm 1.1.3` 的既有约束**：`causal_conv1d_fwd` / `selective_scan` 是 CUDA 实现，没有 CPU 回退。A′（纯 M0）与 FA-2 行为**完全一致**，所以 **不是 FA-2 引入的问题**，也不是本轮改动引入的。

**部署要求**：推理主机必须可用 CUDA。现有 `model_config.DEVICE = "auto"` 在有 GPU 时会选 cuda（正确）；若在无 GPU 机器上启动，**V2/V4/FA-2 都会失败**（V1 ResNet 不受影响）。若未来需要纯 CPU 部署，需要为 Mamba 提供 PyTorch 回退实现（不在本轮范围）。

---

## 6. 系统接入方案

### 6.1 现有系统结构（勘察结果）

- `web_app/model_config.py`：模型注册表 `MODELS`（`name → {checkpoint, experiment_yaml, metadata_csv, build, extra}`），`build` 决定构建方式，当前有 `bird_sound_classifier`(V1) / `legacy_audiomamba`(V2) / `topology_fusion`(V4)。
- `web_app/backend/services/model_service.py`：`SingleModel._do_load()` 按 `build` 分派构建，随后走**公共加载路径**（`torch.load` → `load_state_dict` → `.to(device)` → `.eval()` → 输出维度校验）；`predict()` 做 5 s 窗 / 2.5 s 步长滑窗 + **概率平均**，返回 `{model, display_name, top5, windows, num_windows, is_long_audio}`。

### 6.2 接入设计（三处，全部"只追加"）

| # | 文件 | 改动 | 说明 |
|---|---|---|---|
| 1 | `mambabird/v5/deploy.py`（**新增**） | 部署适配层：`FA2_INFERENCE_SPEC`、`build_fa2_model()`、`load_fa2_checkpoint()`（含 μ/σ 校验）、`predict_probs()`、`make_windows()`、`predict_audio()` | 不触碰任何既有模型类 |
| 2 | `web_app/model_config.py`（**追加**） | 新增 3 个条目 `fa2_seed42/43/44`，`build: "v5_fa2"`，`extra` 记录 seed 与裁剪策略 | 未改动既有 4 个条目、未改 `DEFAULT_MODEL`、未改滑窗参数 |
| 3 | `web_app/backend/services/model_service.py`（**追加**） | `_do_load()` 分派链中新增一个 `elif build_kind == "v5_fa2"`（5 行，构造模型后交给**既有公共加载路径**） | 未改动既有分支、未改 `predict()` 与聚合逻辑 |

### 6.3 严格性验证（关键证据）

把新增的 elif 块从 `model_service.py` **字节层移除**后重新计算 SHA256：

```
还原后 = 428e37382426ae56637bf5350f3d88f6b514a82194c1cdd21784f194ddeab35b
修改前 = 428e37382426ae56637bf5350f3d88f6b514a82194c1cdd21784f194ddeab35b   ✅ 完全一致
```

→ 证明该文件**只被追加了一个分支**，其余字节零改动。
`model_config.py` 同理：移除新增块后为 **84 行（与原始行数一致）**，四个既有条目与 `DEFAULT_MODEL` 均在。

> 注：两个文件原本为纯 CRLF（407 / 117 处），编辑后仍为纯 CRLF，未引入混合换行。

### 6.4 冒烟测试（通过真实服务层代码路径）

```python
from backend.services.model_service import SingleModel
sm = SingleModel("fa2_seed42", MODELS["fa2_seed42"])
sm.load()      # -> True | device = cuda | num_classes = 182
sm.predict(audio_path)
```

实际输出：
```
load -> True | device = cuda | num_classes = 182 | ckpt = best.pt
predict keys: ['display_name', 'is_long_audio', 'model', 'num_windows', 'top5', 'windows']
model: fa2_seed42 | num_windows: 10 | is_long: True
top1: {'label': 'asbfly', 'confidence': 0.6156633496284485}
单窗 top1 与聚合 top1 是否一致: True
```
→ 返回格式与原接口**完全一致**，`top5` 为 softmax 概率（和为 0.8358，属前 5 类之和）。

### 6.5 部署选型（不因 seed44 最高而直接选它）

| 候选 | 五窗口 F1 | 五窗口 AUC | Acc | 推理成本 | 说明 |
|---|---:|---:|---:|---|---|
| FA-2 seed42 单模 | 0.4105 | 0.9584 | 0.6434 | 0.47 ms/clip | **F1 中位数**，无"挑最大"偏差 |
| FA-2 seed43 单模 | 0.3998 | 0.9617 | 0.6450 | 0.42 ms/clip | F1 最低（仍为正向） |
| FA-2 seed44 单模 | 0.4314 | 0.9635 | 0.6450 | 0.43 ms/clip | F1 最高，但**存在选择偏差** |
| **三 seed 集成** | **0.4456** | **0.9675** | **0.6720** | ~1.32 ms/clip | 三种子概率平均；**推荐** |
| A′（M0 基线，保留） | 0.3928 | — | 0.6241 | ~0.4 ms/clip | 原始基线，不删除 |

**依据**：
1. 三种子 F1 差异（0.3998~0.4314）落在**跨种子波动 1.6 pp 之内**，直接取最大值属于在验证集上做选择（winner's curse），预期偏高约 0.5–1 pp；
2. 集成在**同一验证集**上把 F1 从 0.4314 提到 0.4456、AUC 提到 0.9675，且**降低方差**（不依赖单个种子的运气）；
3. 集成推理成本 1.32 ms/5 s 片段，对离线识别与在线单文件识别都可忽略；
4. 若必须单模型（显存/延迟极紧），选 **seed42**（F1 中位数 0.4105），而不是 seed44。

**行动建议**：`DEFAULT_MODEL` 仍保持 `v1_resnet18`（不擅自改线上默认），但把 `fa2_ensemble` 作为推荐项暴露；由于集成需要加载 3 个 checkpoint，本轮**未**在 `model_service` 中实现集成分支（避免改动面扩大），仅在 `deploy.py` 提供 `predict_probs` 可组合，见 §8。

---

## 7. 修改文件清单

| 文件 | 类型 | 改动前 SHA256 | 改动后 SHA256 |
|---|---|---|---|
| `mambabird/v5/deploy.py` | **新增** | — | `c2cfcd5900c59c1d…` |
| `web_app/model_config.py` | 追加 | （未记录，还原后 84 行一致） | `3acd6900baf1352d067c3f2da0bc473b49562d8ad2f77d6c7e3ae491262c057c` |
| `web_app/backend/services/model_service.py` | 追加 | `428e37382426ae56637bf5350f3d88f6b514a82194c1cdd21784f194ddeab35b` | `25a3c35e157b8acb409a1107dbe9d1c2881186b403e7b7f52633699ca01d7405` |

**未改动**（哈希与接入前一致）：`legacy_audiomamba.py`（`140fc60e…`）、`topology_fusion.py`（`ef8b7ba3…`）、`backbone/registry.py`（`0133b941…`）、`frontend/registry.py`（`ad5c13b9…`）、`mambabird/v5/models.py`、`specaugment.py`、`audio_mamba.py`、`trainer_auc.py`、所有 V1–V4 checkpoint 与报告。

修改后文件已备份：`outputs/v5_fa2/final_archive/integration/{deploy.py, model_config.py.after_fa2, model_service.py.after_fa2}`。

---

## 8. 尚未完成的工作

| # | 事项 | 说明 | 阻塞级别 |
|---|---|---|---|
| 1 | **三 seed 集成的服务端实现** | 需在 `model_service` 增加"多 checkpoint 聚合"能力（或新增 `EnsembleModel` 类）。本轮刻意未做以免扩大改动面；`deploy.py` 已提供 `predict_probs` 可复用 | 中（若要上线集成） |
| 2 | **`fa2_ensemble` 注册项** | 需等 #1 完成后再加 | 中 |
| 3 | **前端展示项** | 前端下拉/说明文案未加 FA-2 条目（后端已可通过 `?model=fa2_seed42` 使用） | 低 |
| 4 | **独立数据验证** | 集成的 0.4456 / 单模的 0.4105 都来自同一验证集（参与选模）；上线前应用**未参与训练与选模的数据**复核 | 高（评估可信度） |
| 5 | **测试集评估** | 2,447 条测试集至今未使用；按项目纪律需你明确授权后才可评估 | 高（结论强度） |
| 6 | **CPU 部署支持** | 需为 mamba_ssm 提供 PyTorch 回退；不影响当前 CUDA 环境 | 低 |
| 7 | **消融（channels/kernel/norm）** | 预注册规则禁止本轮网格搜索；如要做需另开预注册 | 低 |
| 8 | **机制验证** | 核权重视觉化、分频段/分物种分析（当前只有相关性证据） | 中（科学解释） |
| 9 | **更多种子** | 若要把 F1 的 t 区间从 ±3.6 pp 收窄，需再 2 个种子（预期仍难达显著） | 低 |

---

## 9. 归档清单（`outputs/v5_fa2/final_archive/`）

```
seed42/{best.pt, last.pt, config_snapshot.yaml, train_log.csv, metrics.json, branch_diagnostics.csv}
seed43/{...同上...}
seed44/{...同上...}
seed42_aprime/{best.pt, config_snapshot.yaml}     ← 配对基线
seed43_aprime/{...}
seed44_aprime/{...}
code/{freq_nonlinear.py, train_fa2.py, run_fa2_eval.py, run_fa2_eval_seed.py, finalize_fa2_seed.py}
reports/{FA2_multiseed_summary.md, V5_FA2_LNRF_seed42_实验报告.md, seed43_report.md, seed44_report.md}
data/{multiseed_metrics.csv, multiseed_diagnostics.csv, multiseed_summary.json,
      inference_check.json, train_logmel_stats_sample6k.json}
integration/{deploy.py, model_config.py.after_fa2, model_service.py.after_fa2}
MANIFEST.json      （38 条记录：源路径、归档路径、字节数、SHA256、复制校验结果）
SHA256SUMS.txt     （全部归档文件的校验清单）
```

**归档策略**：只复制、不移动、不删除原文件；每个文件复制后立即比对源/目标 SHA256，**失败数 = 0**。

---

## 10. 合规声明

- 未训练任何模型（本轮无 `fit()` 调用，无新 checkpoint 产生）；
- 未覆盖 A′/B/FA-2 seed42/43/44 的任何 checkpoint 或历史报告；
- 未修改 M0 主干、`models.py`、`specaugment.py`、`audio_mamba.py`、`trainer_auc.py`；
- 未使用测试集；未重新生成数据划分；未修改类别映射；
- 未删除任何历史拓扑/MS/旧模型产物；
- 系统代码改动**仅 3 处且全部为追加**，`model_service.py` 已用逆向哈希证明"只加了一个 elif"。
