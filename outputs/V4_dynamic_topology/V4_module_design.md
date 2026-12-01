# V4 模块设计

日期：2026-11-28
状态：已实现（Phase 1–2）；未训练正式实验

---

## 1. 目录

```
research/V4_dynamic_topology/
  configs/base_182.yaml
  models/graph.py
  models/contraction.py
  models/diagnostics.py
  models/v4_model.py
  scripts/train_v4.py
  scripts/eval_v4.py
  scripts/run_unit_tests.py
  scripts/run_pilot.py
  tests/test_graph.py
  tests/test_contraction.py
  tests/test_model.py
```

---

## 2. 数据流

```
waveform (B,160000)
→ LogMelFrontend → (B,1,128,501)
→ AudioMamba → H (B,501,128)
→ H[:, ::4, :] → H' (B,126,128)
→ FrameGraphBuilder → A_s (B,126,126)
→ LaplacianContraction → H_out' (B,126,128)
→ residual lift → H_full (B,501,128)
→ mean → (B,128)
→ classifier_head → (B,182)
```

A 基线：`waveform → LogMel → AudioMamba → mean → head`。

C 与 A 参数量完全相同（507,190），图/收缩无可训练参数；唯一差异是动态图 + 收缩。

---

## 3. FrameGraphBuilder

```python
FrameGraphBuilder(stride=4, k=8, tau=1.0, gamma=0.5, mode="dynamic")
forward(h) -> (hd, a_s, diag)
```

- dynamic：
  - `Z=F.normalize(hd)`
  - `S=Z Z^T/τ − γ|i−j|/T'`
  - 对角线置 −1e9，TopK k=8（排除自身）
  - `A_raw=scatter(softmax(S_topk))`
  - `A_s=(A_raw+A_raw^T)/2`
- static：固定带状图（±1..±4），行归一化后对称化；
- 零度：P 行置零；不产生 NaN；
- 返回诊断：mode/stride/k/T/degree。

**注意**：`degree_mean` 是边权和（A_s 行和），不是二值邻居数；二值邻居数由 `last_raw` 行非零数验证为 8。

---

## 4. LaplacianContraction

```python
LaplacianContraction(eta=0.1)
forward(h, a_s) -> (h_out, diag)
```

```
P = D^{-1/2} A_s D^{-1/2}
E_before = E(h)
h_out = (1−η)h + η P h
E_after = E(h_out)
```

- η 固定 0.1，不是可训练参数；
- η=0 时 `h_out == h`（单元测试 `torch.equal`）；
- 返回 `E_before/E_after/E_drop/E_drop_frac/E_decreased_frac`。

DirichletEnergy 用恒等式避免 `(B,T,T,D)` 张量。

---

## 5. 全时间残差提升

降采样图上的收缩输出只有 T'=126 帧；直接 `mean` 会改变基线（501 帧均值 vs 126 帧均值）。为保证 η=0 严格基线等价：

```
res = h_out_ds − hd
res_full = LinearInterpolate(res, size=501)
h_full = h + res_full
pooled = mean(h_full)
```

- η=0：res=0，h_full=h，logits 与 A 逐元素一致；
- η>0：局部收缩残差被插值回全部时间帧；
- 该实现已在 `test_eta_zero_matches_baseline` 中验证。

---

## 6. V4 模型

```python
V4BaselineModel(cfg, 182)   # A
V4DGCRModel(cfg, 182)       # C
```

- 只读导入 `LogMelFrontend`、`AudioMamba`、`audiomamba_hidden`、`SpecAugment`；
- `model_type="m0"` 仅用于复用 V5Trainer 的 2 元组数据路径；
- 记录 `v4_arm`；
- `forward(wave, topo=None, return_diag=False)`；
- `return_diag=True` 时才计算昂贵的图统计（训练默认不计算）；
- `regularization()` 接口保留，但 Pilot `lambda_dir=0, mu_edge=0`，不混入未验证正则。

---

## 7. 参数量与复杂度

| 项 | A | C |
|---|---:|---:|
| 前端 | 0 | 0 |
| AudioMamba | 507,190 | 507,190 |
| 图/收缩 | 0 | 0 |
| 总计 | 507,190 | 507,190 |

计算（B=32, T'=126, D=128, k=8）：

- 相似度 `B·T'^2·D` ≈ 65M MAC；
- TopK；
- 消息 `B·T'·k·D` ≈ 4M；
- 邻接存储 `B·T'^2·4` ≈ 2 MB；
- 插值回 501 维：`B·T·D` ≈ 2M；
- 相比 Mamba 主干开销较小，但仍需实测延迟/显存。

---

## 8. 配置

`configs/base_182.yaml`（复制自 V5，不修改原文件）：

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
```

`lambda_dir=0, mu_edge=0`：首轮只验证图 + 收缩，不把未验证正则混入。

---

## 9. 与 V5 的隔离

- 不修改 `mambabird/v5/models.py`、`specaugment.py`、`trainer.py`；
- 不注册到 `web_app/model_config.py`；
- 不加载 V5 checkpoint；
- 不写 V3/V5/V6/V7 目录；
- 训练/验证入口不读取 test split。

---

## 10. 已知实现偏差

| 项 | 说明 |
|---|---|
| 全时间残差提升 | 不是字面 `Mean(H_out')`，而是把收缩残差插值回 501 帧，保证 η=0 基线等价 |
| static 图诊断 | `last_static` 为 (1,T,T)，诊断时 expand 到 batch |
| 图模块 0 参数 | 有意设计，避免容量混淆；不是“学习型图网络” |
| 边熵 | 仅诊断，μ=0，不声称其优化有效 |
