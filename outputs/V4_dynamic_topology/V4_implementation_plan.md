# V4 动态拓扑收缩：实现计划

日期：2026-11-28
阶段：预研方案（本阶段不写训练代码、不训练）
目标：在完全独立的目录内实现可消融的 DGCR 原型，不触碰 V5/V6/V7

---

## 1. 目录与边界

```
research/V4_dynamic_topology/
  README.md
  configs/
    base_182.yaml              # 复制自 configs/v5/base_182.yaml，仅加 v4 段
  models/
    __init__.py
    graph.py                  # 帧降采样、动态/静态/随机图
    contraction.py            # Laplacian 收缩、Dirichlet 能量、边熵
    v4_model.py               # V4DGCRModel / V4BaselineModel
  scripts/
    train_v4.py
    eval_v4.py
    diagnose_graph.py
    run_unit_tests.py
  tests/
    test_graph.py
    test_contraction.py
    test_model.py

outputs/V4_dynamic_topology/
  runs/
  logs/
  metrics/
  reports/
```

**不修改**：
- `mambabird/v5/models.py`、`mambabird/v5/specaugment.py`、`mambabird/v5/trainer.py`；
- V5 registry、FastAPI、Vue、默认推理模型；
- V3/V5/V6/V7 的任何结果、checkpoint、配置、报告；
- 数据集、划分、类别映射、预处理配置。

---

## 2. 模块接口

### 2.1 `models/graph.py`

```python
class FrameGraphBuilder(nn.Module):
    def __init__(self, stride=4, k=8, tau=1.0, gamma=0.5, mode="dynamic"):
        """
        mode: dynamic | static | random
        """
    def forward(self, h):  # h: (B,T,D) -> (B,T',D), (B,T',T'), diag: dict
        ...
```

- 降采样：`h[:, ::stride, :]`（可改为平均池化，需在消融中固定一种）；
- dynamic：余弦相似度 + top-k + 时间偏置；
- static：固定带状邻接（|i-j|≤k/2），与 dynamic 同稀疏度；
- random：与 dynamic 同度分布的随机图（固定 seed 以便复现）；
- 返回 `A`、`H_ds`、诊断（平均度、边熵、构图耗时）。

### 2.2 `models/contraction.py`

```python
class LaplacianContraction(nn.Module):
    def __init__(self, alpha_init=0.1):
        self.alpha_logit = nn.Parameter(...)
    def forward(self, h, A):  # (B,T,D), (B,T,T) -> h_c, E, diag
        ...
```

- `P = D^{-1/2} A D^{-1/2}`；
- `H_c = (1-α)H + α P H`；
- `E = mean(||H_i - H_j||² weighted)`；
- 数值稳定：`D` 加 eps；A 行和为零时跳过并报错。

### 2.3 `models/v4_model.py`

```python
class V4DGCRModel(nn.Module):
    model_type = "v4_dgcr"
    def __init__(self, cfg, num_classes=182):
        self.frontend = LogMelFrontend(...)
        self.backbone = AudioMamba(...)
        self.graph = FrameGraphBuilder(...)
        self.contract = LaplacianContraction(...)
        self.lambda_dir = ...
        self.mu_edge = ...
    def forward(self, waveform, return_diag=False):
        feats = self.frontend(waveform)
        H = audiomamba_hidden(self.backbone, feats)
        H, A, gdiag = self.graph(H)
        Hc, E, cdiag = self.contract(H, A)
        Hout = H + beta * (Hc - H)       # 残差；α=0 时 Hc=H，严格等价
        pooled = Hout.mean(1)
        logits = self.backbone.classifier_head(pooled)
        return logits, diag
```

**残差定义必须固定**：建议 `Hout = (1-β)H + β Hc` 或 `Hout = H + β(Hc-H)`，β 初始 0.0/0.1；不能简单 `H+Hc` 导致初始幅度翻倍。实现时用 `Hout = H + β*(Hc-H)`，β 可学习；α=0 时 Hc=H，Hout=H，严格恒等。

### 2.4 训练入口

`scripts/train_v4.py`：

- 参数：`--arm A|B|C|D|E|F`、`--seed 42/43/44`、`--epochs 30`、`--batch 32`、`--workers 4`、`--tag pilot|formal`；
- 加载 `research/V4_dynamic_topology/configs/base_182.yaml`（复制，不引用 V5 注册表）；
- 构建 `V4DGCRModel` 或基线；
- 复用 `mambabird.v5.trainer.V5Trainer`（只读导入）以保证训练口径一致；
- 拓扑诊断通过 `forward` 返回或 hook 记录；
- 保存 config_snapshot、split.json、run_summary.json、history.csv、checkpoints；
- 不使用测试集。

### 2.5 评估入口

`scripts/eval_v4.py`：

- 5 窗验证评估；
- 支持 `--arm`/`--run-dir`；
- 保存 metrics_val.json、per_class.csv、confusion_matrix；
- 不评估测试集（测试入口另行授权）。

---

## 3. 实现阶段

### Phase 0：只读准备（0.5 天）

- 复制 `base_182.yaml` 到 V4 configs，增加 `v4:` 段；
- 固定 A/B/C/D/E/F 的结构参数；
- 写单元测试骨架；
- 不改任何 V5 文件。

### Phase 1：图与收缩模块（1 天）

- `FrameGraphBuilder`：dynamic/static/random；
- `LaplacianContraction`：P、E、α；
- 单元测试：
  - 形状 `(B,T',D)`；
  - A 对称、非负、行和=1；
  - α=0 时 Hc=H（数值恒等）；
  - 梯度非零；
  - 无 NaN/Inf；
  - 静态/随机图同稀疏度；
  - 全零输入的安全处理。

### Phase 2：V4 模型封装（0.5 天）

- `V4DGCRModel` 只读导入 AudioMamba/LogMel/audiomamba_hidden；
- 与 M0 基线逐参数对比：除图模块外 state_dict 键一致；
- 检查参数量、输入尺寸、输出 `(B,182)`；
- 检查 `alpha=0` 时与 M0 输出逐元素一致（eval、无 dropout）。

### Phase 3：训练/评估入口（0.5 天）

- 复用 V5Trainer；
- 保存配置、split、日志、checkpoint；
- 200 样本/2 epoch Smoke；
- 检查无梯度参数、loss 下降、显存/耗时；
- 不加测试集逻辑。

### Phase 4：Pilot（0.5 天）

- A/C 各 seed42，全量 30 epoch；
- 记录验证 F1、延迟、显存、图诊断；
- 判断是否值得进入正式消融；
- 失败即停止，不调参掩盖。

### Phase 5：正式消融（另授权）

- A/B/C/D × 3 seeds（必要时 E/F）；
- 统计、报告、冻结、测试另行授权。

---

## 4. 验收门槛（进入正式训练前）

| 门槛 | 要求 |
|---|---|
| 单元测试 | 全部通过（图、收缩、模型、梯度、保存加载） |
| 基线等价 | α=0 时 V4 与 M0 eval 输出逐元素一致（容差 1e-6） |
| 梯度 | 图模块与主干均有非零梯度，无 None |
| 数值 | 无 NaN/Inf；A 行和=1；D 加 eps 后稳定 |
| 形状 | 输入 `(B,160000)` → 输出 `(B,182)` |
| 显存 | batch 32 < 2 GB（目标 <1 GB） |
| 延迟 | 图模块 <20% 额外推理耗时（batch 32） |
| 隔离 | 不修改 V5/V6/V7；不注册到 Web；不读测试集 |

任一不满足：先修实现，不进入正式训练。

---

## 5. 代码质量要求

- 所有新代码在 `research/V4_dynamic_topology/`；
- 不复制 V5 模型代码后改原文件；只读导入；
- 配置快照必须记录：
  - stride/k/tau/gamma/alpha/lambda/mu；
  - 图模式（dynamic/static/random）；
  - 插入位置；
  - seed；
- 图诊断写入 `graph_diag.json`（每 epoch 聚合，不保存完整 A）；
- 运行日志记录参数量、FLOPs、显存、延迟；
- 任何异常（NaN、图退化、OOM）直接报错并停止，不静默跳过。

---

## 6. 复现与命名

- run 目录：`outputs/V4_dynamic_topology/runs/{arm}_s{seed}_{timestamp}_{tag}/`；
- 配置：`config_snapshot.yaml`；
- 划分：`split.json`（固定 seed42）；
- 结果：`metrics_val.json`、`per_class.csv`、`confusion_matrix.csv`；
- 汇总：`outputs/V4_dynamic_topology/reports/`；
- 不覆盖 V3/V5/V6/V7 目录。

---

## 7. 风险控制（实现层）

| 风险 | 控制 |
|---|---|
| 图 O(T²) 过重 | stride=4，k=8；先 benchmark |
| 过平滑 | α≤0.2，残差，warmup，监控 E 与 F1 |
| 图退化 | 记录边熵/度；全零/常数图报错 |
| 参数量混淆 | F 组参数匹配 MLP |
| 随机图不可复现 | 固定 seed，记录图统计 |
| 梯度断链 | 不用 no_grad SpecAugment；检查 alpha 梯度 |
| 污染测试集 | 训练/验证入口不导入测试 split |

---

## 8. 本阶段不执行

- 不写训练脚本的可运行实现（仅规划）；
- 不创建 checkpoint；
- 不跑 Smoke/Pilot；
- 不访问测试集；
- 不修改任何现有模型/配置/注册表。

等待人工批准后，按 Phase 0–3 实现，再决定是否进入 Pilot。
