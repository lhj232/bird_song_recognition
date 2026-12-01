# V4 DGCR 复现说明

日期：2026-11-28
状态：STOPPED_AND_ARCHIVED；本文只记录事实与复现入口，不执行训练。

---

## 1. 环境

| 项 | 值 |
|---|---|
| Python | 3.10.20 |
| PyTorch | 2.1.1+cu118 |
| torchaudio | 2.1.1+cu118 |
| CUDA | 11.8 |
| mamba_ssm | 1.1.3 |
| GPU | NVIDIA RTX 4060 Laptop 8 GB |

未升级/重装依赖。

---

## 2. 数据与划分

- BirdCLEF2024，182 类；
- 元数据：`data_raw/birdclef2024/train_metadata.csv`；
- 音频：`data_raw/birdclef2024/train_audio/`；
- 固定划分：`split_metadata(df, 0.8, 0.1, 0.1, 42)`；
- train 19,567 / val 2,445 / test 2,447；
- 训练：`RandomCropAudioDataset`（random crop，seed42）；
- 验证：`HeadCropAudioDataset`（固定前 5 s）；
- 测试集：V4 全程未访问。

---

## 3. 模型

```
LogMel (B,1,128,501)
→ AudioMamba (d_model=128, n_layers=4, d_state=16, d_conv=4, expand=2)
→ H (B,501,128)
→ stride=4 → H' (B,126,128)
→ FrameGraphBuilder: dynamic kNN, k=8, τ=1, γ=0.5
→ LaplacianContraction: H_out'=(1−η)H'+ηPH'
→ residual: H + Interpolate(H_out'−H', 501)
→ mean → classifier_head → (B,182)
```

A 基线：无图/收缩。C/D1/D3：图 + 收缩，η 分别 0.1/0.05/0.2。

参数量均为 507,190；图/收缩 0 参数。

---

## 4. 配置

`research/V4_dynamic_topology/configs/base_182.yaml` 关键项：

```yaml
v4:
  stride: 4
  k: 8
  tau: 1.0
  gamma: 0.5
  eta: 0.1
  lambda_dir: 0.0
  mu_edge: 0.0
  graph_mode: dynamic
train:
  epochs: 30
  optimizer: AdamW(lr=5e-4, wd=1e-4)
  loss: Focal(0.25, 2.0)
  scheduler: cosine_annealing
  gradient_clip_norm: 5.0
data:
  dataloader: batch_size=32, num_workers=4
```

`train_v4.py` 的 `--eta` 仅用于诊断覆盖 `v4.eta`；其余配置不变。

---

## 5. 运行入口

```bash
# A 基线（历史 D0，不重跑）
python research/V4_dynamic_topology/scripts/train_v4.py --arm A --seed 42 --epochs 30 \
  --batch 32 --workers 4 --tag pilot --out-root outputs/V4_dynamic_topology/pilot/runs
python research/V4_dynamic_topology/scripts/eval_v4.py --arm A --run-dir <A_run>

# C η=0.10（历史 D2，不重跑）
python research/V4_dynamic_topology/scripts/train_v4.py --arm C --seed 42 --epochs 30 \
  --batch 32 --workers 4 --tag pilot --out-root outputs/V4_dynamic_topology/pilot/runs
python research/V4_dynamic_topology/scripts/eval_v4.py --arm C --run-dir <C_run>

# D1 η=0.05（本次新训）
python research/V4_dynamic_topology/scripts/train_v4.py --arm C --seed 42 --epochs 30 \
  --batch 32 --workers 4 --eta 0.05 --tag eta005 \
  --out-root outputs/V4_dynamic_topology/diagnostics_eta/runs
python research/V4_dynamic_topology/scripts/eval_v4.py --arm C --run-dir <D1_run>

# D3 η=0.20（本次新训）
python research/V4_dynamic_topology/scripts/train_v4.py --arm C --seed 42 --epochs 30 \
  --batch 32 --workers 4 --eta 0.20 --tag eta020 \
  --out-root outputs/V4_dynamic_topology/diagnostics_eta/runs
python research/V4_dynamic_topology/scripts/eval_v4.py --arm C --run-dir <D3_run>
```

批量入口：

```bash
python research/V4_dynamic_topology/scripts/run_pilot.py
python research/V4_dynamic_topology/scripts/run_eta_diagnostic.py
```

---

## 6. 结果位置

| 内容 | 路径 |
|---|---|
| A42/C42 Pilot | `outputs/V4_dynamic_topology/pilot/runs/` |
| D1/D3 | `outputs/V4_dynamic_topology/diagnostics_eta/runs/` |
| η 汇总 | `diagnostics_eta/V4_eta_diagnostic_metrics.json` |
| 逐类 | `diagnostics_eta/V4_eta_per_class_f1.csv` |
| 图诊断 | 各 C 组 run 的 `graph_diag.json` |
| 历史 D0/D2 复用记录 | `diagnostics_eta/historical_reuse.json` |
| 完整性 | `final_archive/integrity_data.json` |
| 哈希清单 | `final_archive/V4_DGCR_archive_manifest.json` |

每个 run 包含：

- `config_snapshot.yaml`
- `split.json`
- `train.log`
- `history.csv`
- `checkpoints/best.pt`、`last.pt`
- `run_summary.json`
- `metrics_val.json`
- `per_class_f1.csv`
- `val_probs_mean.npy`、`val_labels.npy`
- `graph_diag.json`（C 组）

---

## 7. 评估协议

- 验证集每条音频 5 窗：起点 `round(j*(L−N)/4)`，j=0..4；
- 5 窗 softmax 概率平均；
- argmax 计算 Accuracy / Macro-F1(182) / Weighted-F1；
- 训练选模：HeadCrop val Macro-F1；
- 未做测试集评估；
- 未做低 SNR。

---

## 8. 关键事实

- η=0 时 C 与 A 逐元素相等（max diff 0.0）；
- 残差从 126 帧插值回 501 帧，不是 501 帧原生图收缩；
- 图诊断 32 条验证样本；
- `degree_mean` 是边权和，不是二值邻居数；
- D0/D2 为历史复用，D1/D3 为本次新训；
- 结果：D0 38.34%，D1 37.33%，D2 37.10%，D3 37.29%；
- 当前状态：STOPPED_AND_ARCHIVED。

---

## 9. 复现边界

- 必须使用相同数据划分 seed42 和相同环境；
- 不得用测试集调参或选模型；
- 不得通过改 η/seed/窗口挑选正向结果；
- 本路线已停止，复现仅用于审计，不应用于继续扩展。
