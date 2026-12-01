# V4 动态拓扑收缩：现有模型架构审计

日期：2026-11-28
性质：只读代码审计；未训练、未改模型、未访问测试集
审计对象：`D:\Projects\MambaBird` 当前 Mamba 主干、前端、SpecAugment、V3/V5 接口

---

## 1. 审计结论摘要

1. AudioMamba 在池化前提供 **`(B, T, 128)` 的逐帧特征**（T=501），是构建“帧级局部邻接图”的唯一合适接口；池化后的 `(B,128)` 只有一条样本级向量，不适合做局部拓扑。
2. 最小侵入的插入点是 **最后一个 Mamba block 之后、`mean(dim=1)` 之前**；不改变前端、分类头、数据管线和 V5 注册表。
3. 现有 V5 的 M1/M2 使用 **Persistence Image（全局持续同调）拓扑分支**，与本方案“动态帧级邻接图”不是同一类方法；历史 `experiments/v4_topology_fusion_*` 也是 PI 融合，不能把其结论当作本 V4 的依据。
4. 现有 `SpecAugment` 使用 `@torch.no_grad()` 且 `detach()` 输入；若 V4 只做 LogMel + AudioMamba（前端无参数），这不影响主干梯度；但若未来接 mCAF，必须换成 V3 的可微版本。
5. 计算上，T=501 的全图是 O(T²)（约 25 万条边/样本），直接做 dense 图会明显增加显存与延迟；建议时间降采样到 T'≈126（stride 4）后建 kNN 图，复杂度可降到可接受范围。

---

## 2. 当前特征流（按实际代码）

### 2.1 LogMel 前端

`mambabird/frontend/logmel_frontend.py`：

- `MelSpectrogram(power=2.0, n_fft=1024, win_length=1024, hop_length=320, n_mels=128, f_min=0, f_max=16000)`；
- `AmplitudeToDB(stype="power")`（top_db 默认 None）；
- 输出 `(B, 1, 128, 501)`，单位 dB，未做标准化。

### 2.2 AudioMamba 主干

`mambabird/backbone/mamba/audio_mamba.py`：

```
features (B,1,128,T)
→ permute/view (B,T,1*128)
→ input_proj: Linear(128,128)
→ 4 × [LayerNorm(128) → Mamba(d_model=128,d_state=16,d_conv=4,expand=2) → 残差]
→ final_norm(128) → dropout(0.1)
→ H = (B,T,128)
→ mean(dim=1) → (B,128)
→ classifier_head: Linear(128,182)
```

关键维度：

| 位置 | 形状 | 说明 |
|---|---|---|
| 前端输出 | (B,1,128,501) | 128 Mel 频带 × 501 帧 |
| input_proj 输出 | (B,501,128) | 每帧 128 维 |
| 每个 Mamba block 输出 | (B,501,128) | 残差后 |
| final_norm/dropout 后 | (B,501,128) | **可复用中间特征** |
| 池化后 | (B,128) | 分类头输入 |
| logits | (B,182) | 分类输出 |

`mambabird/v5/models.py::audiomamba_hidden()` 精确复刻了池化前的计算，并支持 `block_out_hook`，返回 `(B,T,128)`；这是 V4 应复用的只读接口。

### 2.3 训练/推理特征流

- 训练：`waveform → frontend → SpecAugment（仅训练）→ backbone → logits → FocalLoss`；
- 验证：`model.eval()` 关闭 SpecAugment，同样走 frontend/backbone；
- 分类头在池化后的 `(B,128)` 上；
- 当前 `V5Trainer._unpack` 支持 `(wave,label)` 或 `(wave,label,topo)`；V4 若只用波形，无需 topo 三元组。

---

## 3. 可复用中间特征与接口

| 特征 | 形状 | 是否适合建图 | 说明 |
|---|---|---|---|
| LogMel | (B,1,128,501) | 可，但维度高、未上下文化 | 需先降维/池化 |
| input_proj 输出 | (B,501,128) | 可 | 尚未经过 Mamba 时序建模 |
| 每个 Mamba block 输出 | (B,501,128) | 可 | 可做逐层图，但开销大 |
| final_norm/dropout 后 H | (B,501,128) | **推荐** | 已含时序上下文，维度适中 |
| mean pooled | (B,128) | 不适合 | 只有样本级向量 |

**推荐接口**：

```
H = audiomamba_hidden(backbone, feats)      # (B,T,128)
H_topo = TopologyModule(H)                  # (B,T,128)
pooled = H_topo.mean(dim=1)                 # (B,128)
logits = classifier_head(pooled)            # (B,182)
```

- 不需要全局池化后再建图；
- 不需要额外投影层即可建图（128 维余弦相似度足够）；若需要降维，可加 128→64 投影，但会增加参数与需对齐的消融；
- 分类头保持原样，拓扑模块零初始化/残差可保证初始等价于基线。

---

## 4. SpecAugment 审计

`mambabird/v5/specaugment.py`：

- `forward` 带 `@torch.no_grad()`，内部 `out = x.detach().clone()`；
- 对无参数 LogMel 前端，切断梯度不影响 backbone，因为 backbone 输入被 detach 后仍可训练 backbone 参数；
- 但若 V4 未来接 mCAF 等可学习前端，梯度会在增强处被切断（V3 已因此实现 `V3SpecAugment`）。

**V4 建议**：
- 本阶段只做 LogMel + AudioMamba，可复用原 SpecAugment；
- 为保持与 V3 的可比性，建议 V4 独立实现可微 SpecAugment（或只读导入 V3 版本），避免未来接 mCAF 时重复踩坑；
- 若拓扑模块依赖增强后的 H，增强不应把 H 完全 detach；具体实现需在独立 V4 模型内解决，不能修改 V5。

---

## 5. 现有拓扑分支与历史 V4 的边界

### 5.1 V5 M1/M2（Persistence Image）

`mambabird/v5/models.py`：

- M1：`pooled (B,128)` 与 `topo_proj(z)` 拼接 → Fusion MLP；
- M2：`TopologyEncoder` 将 `(B,n_dims,32,32)` 的 Persistence Image 编码为 `z`，用 FiLM 调制 `H` 或池化特征；
- 拓扑特征是**离线持续同调图像**，全局、与样本一一对应；
- 有 shuffle/zero 对照（`topo_control`）。

这不是“动态邻接图”，也不建模帧间局部关系。

### 5.2 历史 V4

`experiments/v4_topology_fusion_*` 是早期的 PI + Mamba 融合实验，已有冻结结果；它与本次“V4 动态拓扑收缩”不是同一路线。

**结论**：新 V4 必须使用独立目录 `research/V4_dynamic_topology/` 与 `outputs/V4_dynamic_topology/`，不得复用历史 V4 名称、checkpoint 或结论；历史 V4 只能作为“已有 PI 拓扑分支”的背景说明。

---

## 6. 现有特征是否适合构建局部邻接图

### 6.1 适合之处

- H 是逐帧 128 维、T=501，天然构成一个“时间帧点云”；
- Mamba 已提供时序上下文，帧特征不是原始频谱，语义更稳定；
- 128 维余弦距离计算便宜；
- 可在 `mean` 前插入残差模块，不改变分类头形状。

### 6.2 风险与限制

1. **帧间高度相关**：5 s/10 ms hop，相邻帧几乎相同；若直接全图 kNN，边会集中在相邻帧，退化为时间平滑。
2. **全图 O(T²)**：501² ≈ 251k 边/样本，batch 32 的 dense 邻接约 32 MB（float32），计算约 1G MAC，需降采样。
3. **Mamba 因果性**：H 已含因果时序；在图上的非因果平滑会改变时序结构，必须用残差和小步长。
4. **池化本身已经是均值**：图平滑与 mean pooling 有功能重叠；若拓扑模块只做平滑，可能学不到额外信息。
5. **SpecAugment 掩蔽**：掩蔽帧可能产生假邻居；需在增强后建图，或对掩蔽位置降权。
6. **类别边界**：无监督图平滑可能把不同类别帧拉近；需要边界保持项或仅在小邻域内收缩。

---

## 7. 计算与显存初步估算

以 B=32、T=501、D=128 计：

| 方案 | 相似度计算 | 邻接存储 | 图消息 | 备注 |
|---|---:|---:|---:|---|
| 全图 dense | 32×501²×128 ≈ 1.0G MAC | 32×501²×4 ≈ 32 MB | 32×501²×128 ≈ 1.0G | 偏重 |
| stride=4, T'=126 | 32×126²×128 ≈ 65M | 32×126²×4 ≈ 2 MB | 65M | 推荐 |
| kNN k=8, T'=126 | 仅 top-k 消息 | 稀疏索引 | 32×126×8×128 ≈ 4M | 更省 |

结论：**建议 T'=126（stride 4）或 T'=167（stride 3），k=8–16**；避免 501×501 dense 图。

---

## 8. 审计结论

- 可复用接口清晰：`audiomamba_hidden` + `mean` + `classifier_head`；
- 推荐在 final block 后插入残差图模块；
- 不需要改 V5Model、registry、API、前端；
- 需要独立实现 V4 模型、图构建、训练入口；
- 现有 V5 PI 拓扑与历史 V4 不能作为动态图方案的性能证据；
- 计算上必须降采样，否则 O(T²) 图会带来不必要的显存/延迟。

进入 V4 方案设计前，本审计不修改任何文件；上述结论仅基于当前代码路径。
