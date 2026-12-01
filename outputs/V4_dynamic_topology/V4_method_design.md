# V4 动态拓扑收缩：方法设计

日期：2026-11-28
阶段：理论方案设计（未实现、未训练）
目标：在不修改 V5/V6/V7 的前提下，设计可验证的“帧级动态邻接图 + 局部流形收缩”方案

---

## 0. 设计原则

1. **拓扑必须是真的邻接结构**：不是把普通聚类、GCN 或对比学习换个名字。
2. **收缩必须有明确数学量**：用图 Laplacian 的 Dirichlet 能量度量局部变化，收缩操作是该能量的下降方向。
3. **不声称持续同调**：本方案不使用 Persistence Image/持续同调；这里的“拓扑”指帧特征流形的局部邻接与连通结构。
4. **最小侵入**：只读导入 `AudioMamba` / `LogMelFrontend` / `audiomamba_hidden`，在独立 V4 模型内插入模块。
5. **可证伪**：每个设计都对应可测的消融与失败判据。

---

## 1. 符号

- 波形 `x`，5 s、32 kHz；
- LogMel `X ∈ R^{B×1×128×T}`，T=501；
- Mamba 池化前特征 `H ∈ R^{B×T×D}`，D=128；
- 时间降采样 stride `s`，得到 `T' = ceil(T/s)`，默认 s=4 → T'=126；
- 每帧特征 `h_i ∈ R^D`，i=1..T'；
- 局部图 `G=(V,E,A)`，`A∈R^{T'×T'}` 为边权；
- 分类头 `g: R^D→R^182`。

---

## 2. 候选方案 A：动态邻接图（Dynamic Adjacency Graph）

### 2.1 数学定义

对每个样本的帧特征 `H`：

```
Z_i = h_i / (||h_i||_2 + ε)
S_ij = (Z_i · Z_j) / τ + b_ij
b_ij = -γ · |i-j| / T'
N_k(i) = TopK_j S_ij,  |N_k(i)|=k
A_ij = exp(S_ij) / Σ_{j'∈N_k(i)} exp(S_ij')   if j∈N_k(i), else 0
A ← (A + A^T)/2
```

- `τ`：温度（可学习或固定）；
- `b_ij`：时间局部性偏置，避免全图任意连接；
- `k`：邻居数，默认 8；
- 对称化后得到无向图。

图消息：

```
H' = H + β · (P H - H),  P = D^{-1/2} A D^{-1/2},  D_ii = Σ_j A_ij
```

`β` 可学习（sigmoid 约束到 [0,1)）。

### 2.2 输入/输出

- 输入 `(B,T',D)`；
- 输出 `(B,T',D)`；
- 图 `A` 仅用于前向/正则，不写入 checkpoint 之外的持久状态。

### 2.3 接口

```python
H = audiomamba_hidden(backbone, feats)       # (B,501,128)
H = temporal_downsample(H, stride=4)         # (B,126,128)
H, graph_diag = dynamic_graph_message(H)     # (B,126,128)
pooled = H.mean(dim=1)                       # (B,128)
logits = backbone.classifier_head(pooled)
```

### 2.4 复杂度

- 相似度：`B·T'^2·D`；T'=126、B=32、D=128 → 约 65M MAC；
- top-k：`B·T'^2 log k`，很小；
- 消息：`B·T'·k·D` ≈ 4M；
- 参数量：τ/β 约 2 个标量；若加 128→64 投影，约 8.3k；
- 显存：邻接 `B·T'^2` float32 ≈ 2 MB（B=32）；
- 对比全 T=501：约 1G MAC、32 MB，明显更重。

### 2.5 可能的收益

- 相似帧之间传递信息，抑制帧级噪声；
- 比 mean pooling 保留局部结构；
- 动态边可适配不同鸟声的时频模式。

### 2.6 风险

- 可能退化为时间平滑；
- 图噪声/不连续；
- 与 mean pooling 功能重叠；
- 只做消息传递而不施加收缩，未必改变全局几何。

---

## 3. 候选方案 B：局部流形收缩（Local Manifold Contraction）

### 3.1 数学定义

在方案 A 的图 `A` 上，定义归一化图 Laplacian：

```
L = I - D^{-1/2} A D^{-1/2}
```

Dirichlet 能量（局部变化量）：

```
E(H) = (1/T') · Tr(H^T L H)
     = (1/T') Σ_{i,j} A_ij ||h_i - h_j||² / Σ_i D_ii
```

收缩算子（一步）：

```
H' = H - α L H = (1-α) H + α P H,   α ∈ (0,1)
```

- α 越大，局部邻域被压得越紧；
- `H'` 是 `E` 的显式下降方向（`E(H') ≤ E(H)`，对 α∈[0,1]）；
- 残差形式保证 α=0 时严格等于基线。

训练时加：

```
L_total = L_focal + λ_c · E(H')
```

`λ_c` 控制收缩强度。

### 3.2 几何解释

- `E(H)` 度量帧特征在局部邻域内的“拉伸”；
- 最小化 `E` 使相似帧更紧凑，即局部流形收缩；
- 只沿图的边收缩，不把全图所有点拉向同一中心，因此不会直接抹掉类别边界；
- 分类损失仍在池化特征上，负责保持判别性。

### 3.3 与“普通图卷积/聚类/对比学习”的区别

| 方法 | 本方案的区别 |
|---|---|
| GCN | 无预定义邻接、无拉普拉斯收缩项；本方案显式定义 A 与 E |
| 聚类 | 聚类是离散分配；本方案是连续特征收缩，不产生簇标签 |
| 对比学习 | 不使用正负样本对；本方案用局部图的 Dirichlet 能量 |
| 持续同调 | 不计算 persistence；本方案是图 Laplacian 几何 |

### 3.4 参数量/复杂度

- 图构建同 A；
- 额外参数：α（1 个标量）、λ_c（1 个标量）；
- 前向多一次矩阵乘；无额外大矩阵参数；
- 显存与 A 同量级。

### 3.5 风险

- 过度收缩导致过平滑，Macro-F1 下降；
- α 过大时不同类别帧被拉近；
- 图本身错误时，收缩会放大错误；
- 只有正则、不改推理时，收益可能有限。

---

## 4. 候选方案 C：拓扑正则化（Topology Regularization）

### 4.1 数学定义

不改变推理结构，只在训练损失中加入图结构惩罚：

```
L_total = L_focal + λ_t · E(H) + λ_e · R_edge(A)
```

其中：

```
E(H) = (1/T') Tr(H^T L H)                       # 局部收缩
R_edge(A) = - (1/T'^2) Σ_ij A_ij log(A_ij + ε)  # 边权熵（避免退化为硬 one-hot）
```

可选：`R_deg = Var_i(D_ii)`，防止少数帧成为超级枢纽；但该项会强行均匀度，需消融后再定，默认不加。

### 4.2 输入/输出

- 输入 `H`（池化前）；
- 输出仍为 `logits = g(mean(H))`，**推理结构与基线完全一致**；
- 图只用于训练损失，不进入推理图。

### 4.3 参数量/复杂度

- 无新增推理参数；
- 训练时多一次图构建与能量计算；
- 推理零额外开销（若图只在训练用）。

### 4.4 可能的收益

- 不改变部署结构，风险最低；
- 可在不改分类头的情况下改善特征几何；
- 与 A/B 可正交组合。

### 4.5 风险

- 只正则、不改前向，可能被分类损失“抵消”；
- 图在训练早期不稳定，λ_t 需 warmup；
- 边熵项可能鼓励均匀边权，反而削弱选择性；
- 难以单独证明“拓扑”贡献。

---

## 5. 三方案比较

| 维度 | A 动态邻接图 | B 局部流形收缩 | C 拓扑正则化 |
|---|---|---|---|
| 是否改推理 | 是 | 是 | 否 |
| 核心数学量 | 相似度图 A | Laplacian + Dirichlet E | E + 边熵 |
| 新增参数 | 2 标量（+可选投影 8.3k） | 3 标量 | 0 |
| 前向开销 | 中 | 中 | 低 |
| 显存 | ~2 MB（T'=126） | ~2 MB | ~2 MB（仅训练） |
| 过平滑风险 | 中 | 高 | 中 |
| 可解释性 | 中 | 高（能量可测） | 中 |
| 实现难度 | 中 | 中 | 低 |
| 主要假设 | 图消息有用 | 局部收缩改善几何 | 正则可塑形 |
| 单独验证价值 | 中 | 高 | 中 |

---

## 6. 推荐主方案：DGCR（Dynamic Graph Contraction with Regularization）

### 6.1 定义

主方案 = 动态图 A + 一步收缩 B + 能量正则 C：

```
H = Mamba_final(x)                    # (B,501,128)
H_ds = downsample(H, s=4)             # (B,126,128)
A = DynamicKNN(H_ds, k=8, τ, γ)        # 动态邻接
P = D^{-1/2} A D^{-1/2}
H_c = (1-α) H_ds + α P H_ds           # 收缩
H_out = H_ds + β (H_c - H_ds)         # 残差；α=0 时 H_c=H_ds，严格等价
pooled = mean(H_out)
logits = classifier_head(pooled)
L = Focal(logits, y) + λ E(H_c) + μ R_edge(A)
```

- α 初始 0.1（sigmoid 参数化）；
- λ 初始 0.01，warmup 5 epoch；
- k=8，τ 初始 1.0，γ 初始 0.5；
- 可选 128→64 投影仅用于相似度，不改变主特征维度；
- 时间 stride=4，避免 501² 全图。

### 6.2 为什么推荐

1. **直接对应“局部拓扑 + 收缩”**：A 定义邻接，B 定义收缩，C 约束收缩强度；
2. **可拆解**：A/B/C 分别可消融，能回答“图本身有没有用”“收缩有没有用”“正则有没有用”；
3. **参数少**：默认不到 10 个标量（加投影约 8.3k），不会用容量优势掩盖效果；
4. **推理开销可控**：T'=126、k=8，显存约 2 MB；
5. **失败可诊断**：记录图度、边熵、Dirichlet 能量、alpha/lambda，能判断是否过平滑。

### 6.3 不推荐作为主方案的部分

- 不做 501×501 全图；
- 不做多层图卷积（会与 Mamba 时序建模重复，且开销大）；
- 不用可学习边 MLP 作为默认（增加参数，需额外参数匹配对照）；
- 不把持续同调/Persistence Image 混入本方案（历史 V4/V5 已有，避免重复）。

---

## 7. 研究假设（可证伪）

| 编号 | 假设 | 验证方式 | 失败判据 |
|---|---|---|---|
| H1 | DGCR 在验证集 Macro-F1 上优于 M0 基线 | V4-C vs V4-A，3 seeds | 配对 CI 跨 0 且效应 <1 pp |
| H2 | 动态图优于静态图 | V4-C vs V4-B | 动态不优于静态 |
| H3 | 收缩/正则有独立贡献 | V4-C vs V4-D（无正则） | 无显著差异 |
| H4 | 收益不是参数量造成 | 与参数匹配的 MLP 对照 | 对照同样提升 |
| H5 | 图边与类别/时间结构相关 | 边统计、类间边比例 | 边与随机图无差异 |
| H6 | 不损害高支持类 | 逐类 F1 对比 | 多个高支持类显著下降 |

---

## 8. 与 Mamba 主干的接口（不改 V5）

```python
# research/V4_dynamic_topology/models/v4_model.py（规划）
from mambabird.backbone.mamba.audio_mamba import AudioMamba
from mambabird.frontend.logmel_frontend import LogMelFrontend
from mambabird.v5.models import audiomamba_hidden

class V4DGCRModel(nn.Module):
    def __init__(self, cfg, num_classes):
        self.frontend = LogMelFrontend(cfg["frontend"], cfg["data"]["sample_rate"])
        self.backbone = AudioMamba(...)
        self.topo = DynamicGraphContraction(...)

    def forward(self, waveform):
        feats = self.frontend(waveform)          # (B,1,128,501)
        H = audiomamba_hidden(self.backbone, feats)  # (B,501,128)
        H, diag = self.topo(H)
        pooled = H.mean(dim=1)
        return self.backbone.classifier_head(pooled), diag
```

- 只读导入，不修改 `mambabird/v5/models.py`；
- 不注册到 Web registry；
- 不覆盖任何 V3/V5/V6/V7 文件。

---

## 9. 结论

- 三个方向中，**DGCR（动态图 + 局部收缩 + 能量正则）**最适合作为 V4 主方案；
- 静态图、无正则、随机图分别作为必要对照；
- 所有“拓扑”表述限定为图邻接/局部几何，不冒充持续同调；
- 在未做实验前，不预设 DGCR 一定优于基线；H1–H6 均为待验证假设。
