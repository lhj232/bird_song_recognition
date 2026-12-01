# 随机裁剪消融 — 实验前检查报告（preflight）

生成时间：2026-11-24 21:0x ｜ 项目：`D:\Projects\MambaBird` ｜ 本阶段未修改任何既有代码/权重/数据

## 1. 结论

| 检查项 | 结果 |
|---|---|
| A/B 初始参数是否一致 | ✅ **一致**：同一初始化 checkpoint（`experiments/v2_fixed_input_proj_20261121_152229/checkpoints/best.pt`，SHA256 `346c2133661d8f17…`）、同一构造代码、同一 `set_seed(42, deterministic=True)`；两次独立构造的 state_dict 哈希均为 `c2848c3a6a0103733390a03ab4051b3a` |
| 随机裁剪是否真正生效 | ✅ **生效**：同一文件连续两次取样，头部裁剪 20/20 完全相同，随机裁剪 **19/20 不同**（1 条为时长 ≤5 s 的录音，按补齐策略无起点可选） |
| 训练/验证是否使用同一原始解码 | ✅ 是：两者都用 `torchaudio.load` 直接读 OGG；训练随机起点、验证固定头部（与 A 组验证口径一致） |
| 是否使用旧头部缓存 | ❌ 未使用（`RandomCropAudioDataset` 明确不读 wave cache；旧缓存已在上一阶段清理，本次为纯在线解码） |
| 超参数是否与 A 组一致 | ✅ 逐项一致（见 `config_comparison.csv`） |
| 代码差异 | 仅 **6 行**（EXP_NAME / out-root / import / 训练集数据集构造 / 两处日志文本），见下 |

## 2. A/B 唯一变量

```
A 组：tr_ds = HeadCropAudioDataset(...)                     # 起点恒为 0
B 组：tr_ds = RandomCropAudioDataset(..., crop_mode="random") # 起点 ∈ [0, L-n]
```

其余（模型结构、LNRF 配置、LogMel 前端、SpecAugment、Focal(0.25,2)、AdamW(5e-4,1e-4)、
Cosine T_max=30、bs=32、30 epoch、按 val Macro-F1(182) 选模、CRN 对齐、初始化 checkpoint）**完全相同**。

## 3. 初始化一致性的验证方法（不是"看着 seed 一样"）

1. A/B 两个脚本都在 `set_seed(seed, deterministic=True)` 之后构造 `M0LNRFModel`；
2. 两者都调用 `load_audio_backbone(model, <同一 checkpoint>, load_head=False)`；
3. FA2 的 LNRF 采用 `beta_init=1.0` + `out` 层零初始化 → 初始时 LNRF 为恒等映射；
4. **实测**：用同一 seed 独立构造两次模型，`state_dict` 全量 SHA256 一致（`c2848c3a…`）；
5. 因此 A/B 的初始参数**逐张量相同**（差异只出现在数据顺序带来的梯度上）。

> 限制：A 组没有保存 epoch-0 快照，所以"初始参数一致"是通过**同一构造代码 + 确定性种子 + 哈希复现**证明的，
> 而不是通过比对 A 组的历史初始权重文件。

## 4. 裁剪随机性的证据

| 检查 | 方法 | 结果 |
|---|---|---|
| 随机裁剪生效 | 同一索引连续调用两次 `__getitem__` | 19/20 波形不同 |
| 头部裁剪作为对照 | 同上 | 20/20 相同 |
| 每 epoch 起点变化 | 按 `RandomCropAudioDataset` 的 worker 随机源（`seed*100003+worker_id`）回放 30 个 epoch | 起点在不同 epoch 间变化（见 `training_crop_statistics.csv`） |

> 注：`training_crop_statistics.csv` 是对数据集 RNG 调度的**回放统计**（固定子集、按 worker 种子重放），
> 不是训练时每个 batch 的精确起点记录——训练在多个 worker 进程中完成，逐样本起点无法无侵入地导出。

## 5. 训练执行

| Seed | 运行目录 | best epoch | best val F1(182) | 训练时长 |
|---|---|---|---|---|
| 42 | `runs/V5_FA2_RANDCROP_m0lnrf_s42_20261124_204936` | 28 | 0.3751 | 16.7 min |
| 43 | `runs/V5_FA2_RANDCROP_m0lnrf_s43_20261124_210631` | 29 | 0.3671 | 18.2 min |
| 44 | `runs/V5_FA2_RANDCROP_m0lnrf_s44_20261124_212456` | （训练中） | — | — |

- 显存峰值 610 MB（与 A 组相同量级），无 OOM、无 NaN、无跳过；
- 未使用测试集，未按测试集选模。

## 6. 与 A 组的差异清单（代码级）

| 行 | A 组 | B 组 |
|---|---|---|
| EXP_NAME | `V5_FA2_LNRF_seed42` | `V5_FA2_RANDCROP` |
| --out-root 默认 | `outputs/v5_fa2/runs` | `outputs/v6_fa2_randomcrop/runs` |
| import | 仅 `HeadCropAudioDataset` | 增加 `RandomCropAudioDataset` |
| 训练集构造 | `HeadCropAudioDataset(...)` | `RandomCropAudioDataset(..., crop_mode="random")` |
| 划分记录 / 日志文本 | `train_crop: head` | `train_crop: random` |

原始 `scripts/v5/train_fa2.py` **未被修改**（B 组为新增文件）。
