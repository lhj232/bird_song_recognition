# V5 182 类正式实验预检查报告

生成时间：2026-11-22 ｜ 性质：**只读预检查 + 单步基准**（未训练、未生成任何缓存、未修改代码/配置）

实测环境：Windows 10 / Python 3.10.20 / PyTorch 2.1.1+cu118 / mamba_ssm 1.1.3 / RTX 4060 Laptop 8 GB / conda `mamba`

---

## 0. 结论速览

| 问题 | 结论 |
|---|---|
| 代码是否支持 182 类 | ✅ 支持。M0/M1/M2 三个模型都能构建出 182 维输出，参数量 507k / 903k / 872k |
| 数据是否完整 | ✅ 24459 行、182 类、0 重复、0 缺失音频、全部 32 kHz 单声道 `.ogg` |
| 划分是否可复现 | ✅ 固定 seed=42、三集合互不相交、测试集指纹 `114920dda38591eb` |
| 划分是否独立（无泄漏） | ⚠️ **不独立**：按行随机划分，测试集 87.6% 的录音者也在训练集中 |
| 182 类缓存是否存在 | ❌ **不存在**（wave 与 PI 都还没有），必须先构建 |
| 是否有脚本能只建 db70 单方案 PI | ❌ **没有**。`build_pi_cache.py` 不支持 truncate；`run_pi_ablation.py` 固定建 4 个方案 |
| 显存是否够 | ✅ bs=32 峰值 488 MB，余量很大 |
| **能否立即启动 182 类训练** | **不能直接启动**：需先完成 §7 的 3 项准备工作（建两个缓存、定 PI 脚本、定宏观指标口径） |

---

## 1. 数据集检查

| 项目 | 实测值 |
|---|---|
| 元数据行数 | **24,459** |
| 唯一 filename | 24,459（**重复 0**） |
| 主标签类别数 | **182**（空标签 0） |
| 缺失音频文件 | **0**（24,459 个路径全部存在） |
| 格式 | 全部 `.ogg`（24,459） |
| 采样率（抽 400 条 header 检测） | 400/400 为 **32,000 Hz** |
| 声道数 | 400/400 为 **单声道** |
| 时长（同上 400 条） | 均值 44.6 s、中位 22.8 s、最短 1.4 s、最长 1381.9 s；**<5 s 占 2.25%** |

结论：与 `configs/v5/base_182.yaml` 完全一致（`sample_rate: 32000`、`clip_duration: 5.0`、`class_subset_file: null`、`crop: head`）。
<5 s 的 2.25% 样本会被补零到 5 s，与 20 类实验处理方式相同。

---

## 2. 类别数量与样本分布

| 统计量 | 值 |
|---|---|
| 类别数 | **182** |
| 每类样本数 min / p25 / median / p75 / max | **5 / 25 / 60 / 166 / 500** |
| 样本 <10 的类别数 | **12** |
| 样本 <30 的类别数 | **52** |

极端不均衡：最大的类 500 条，最小的类只有 5 条（差 100 倍）。这正是必须用 Macro-F1 而不是只看 Accuracy 的原因，也意味着 182 类的 Macro-F1 会被小类主导。

---

## 3. 划分合理性

### 3.1 规则（实测自 `mambabird/data/datasets/birdclef_dataset.py::split_metadata`）

```
对整张 CSV 做 df.sample(frac=1, random_state=42)
→ 顺序切片 0.8 / 0.1 / 0.1（int(n*0.8) 等）
```

实测结果：**train 19567 / val 2445 / test 2447**，与 V2 历史运行一致。

| 检查 | 结果 |
|---|---|
| 三集合是否有交集 | 0 / 0 / 0 ✅（切片互不重叠） |
| 每类是否都在训练集 | ✅ 182/182（最小类仅 2 条） |
| 每类是否都在验证集 | ❌ **只有 174/182**（8 个类无验证样本） |
| 每类是否都在测试集 | ❌ **只有 169/182**（13 个类无测试样本） |
| val 中样本 <3 的类 | 35 个 |
| test 中样本 <3 的类 | 42 个 |
| 测试集顺序指纹 | `114920dda38591eb4a2b5192a461430b28b596fb` |
| 与 20 类测试集关系 | 20 类指纹是 `9747c3b497c6208c`，**不同**（182 测试集是 2447 条的父集，20 类是其子集） |

### 3.2 泄漏问题（重要，但不阻塞）

- 划分是**按行（=按录音文件）随机**的，**没有按录音者/地点/日期分组**。
- 实测：测试集 687 位录音者中有 **602 位（87.6%）** 也出现在训练集；训练集共 1779 位录音者。
- 单条录音不会跨集合（filename 唯一），所以不存在"同一段音频泄漏"；
  但同一录音者/同一地点/同一次录制会话的**近重复片段**会跨集合，测试分数会偏乐观。
- 这是 **V1–V2–V4 一直沿用的划分方式**，因此与历史结果可比；若改成按 author 分组划分，需要重跑全部基线（不属本次范围）。
- **建议**：论文中必须写明"随机行划分 + 87.6% 测试录音者出现在训练集"这一局限；若审稿要求严格，再另做一组 author-disjoint 划分的对照实验。

### 3.3 与 20 类实验的关系

182 类划分是**独立重建**的（同一 `split_metadata(seed=42)` 直接作用于全量 CSV），**没有**复用 20 类的划分或结果；`base_182.yaml` 的 `class_subset_file: null` 保证不会误用 `classes_20.json`。20 类的测试结果不会被带进来。

---

## 4. M0 / M1 / M2 兼容性（实测构建，非推断）

| 模型 | 总参数 | 分类头 | 主干参数 | 拓扑参数 | 其他 | 182 类可用 |
|---|---|---|---|---|---|---|
| **M0** AudioMamba | 507,190 | `backbone.classifier_head (182,128)` | 507,190 | — | — | ✅ |
| **M1** TopoConcat | 903,126 | `fusion.3 (182,256)` | 483,712 | topo_encoder 314,848 + topo_proj 8,384 | fusion 96,182 | ✅ |
| **M2** TG-AudioMamba | 871,575 | `backbone.classifier_head (182,128)` | 507,190 | topo_encoder 314,848 | film 49,537 | ✅ |

（20 类时分别为 486,292 / 861,492 / 850,677；差额全部来自分类头 20→182。）

逐项核对：

| 检查项 | 结果 |
|---|---|
| 分类头输出维度 | 三个模型都随 `num_classes` 注入为 182（`train_v5.py` 用 `len(label_names)`）✅ |
| 主干初始化 | 均从 `experiments/v2_fixed_input_proj_20261121_152229/checkpoints/best.pt` 加载；`loading.py` 实测 48 个张量逐键核对 ✅ |
| `strict` 加载逻辑 | `loading.py` 不用 `strict=False` 蒙过：逐键比对 + 加载后 `torch.equal` 复核；缺键/多键/形状不符直接抛错 ✅ |
| 拓扑输入维度 | PI `(2,32,32)` → `TopologyEncoder(embed_dim=128)`，与 20 类完全相同 ✅ |
| 优化器覆盖 | `V5Trainer._build_optimizer` 会断言"全部可训练参数都在优化器内"，缺失即报错 ✅ |
| 训练/验证/保存 | `fit()` → `train_one_epoch` + `evaluate` + `save_checkpoint(best/last)`；`best.pt` 按验证集 macro-F1 选择 ✅ |
| 182 类混淆矩阵 | `ClassificationEvaluator(num_classes=182)` → 182×182，能跑 ✅ |

### 4.1 一个必须保持的选择：`load_head: false`

V2 checkpoint 的 `classifier_head` **本身就是 182 维**（当年就是 182 类任务），所以技术上可以加载。
但 `load_head: true` 会造成**三臂不公平**：
- M0、M2 使用 `backbone.classifier_head` → 会加载到这份已训练的头；
- M1 的分类头是 `fusion.3`（`backbone.classifier_head` 被替换成 `Identity`）→ **永远拿不到**。
因此 182 类实验必须保持 `load_head: false`，让三个模型的分类头都从零训练。

---

## 5. PI 缓存方案

### 5.1 兼容性

| 问题 | 结论 |
|---|---|
| 182 类能否用同一套 PI 提取流程 | ✅ 能。`pi_extract.pi_from_waveform` 与类别数无关，只依赖 LogMel(128×501) 与拓扑配置 |
| db70 能否直接用于 182 类 | ✅ 能。`truncate_db=70.0` 是逐样本相对最大值截断，与类别数无关（仅检查兼容性，不主张它在 182 类上最优） |
| PI 与音频是否一一对应 | ✅ 设计上以 `filename` 为键、`index.json` 记录 filename→行号，缺失即报错（禁止按行号或补零） |
| 是否有映射/指纹/完整性检查 | ✅ `meta.json` 记录 n_ok/n_failed/crop/采样率/PI 参数/截断参数/样本顺序 sha1；`TopologyStore` 要求 `DONE` + `meta.complete=True` + 行号必须是 0..N-1 一一映射 |
| M0 是否需要 PI | ❌ 不需要（`needs_topo = model_type != "m0"`） |
| M1/M2 能否共享同一套 PI | ✅ 能，二者读同一个 `TopologyStore` |

### 5.2 磁盘与时间

| 项 | 估算（24459 条） |
|---|---|
| 波形缓存 `wave.npy`（int16，5 s@32 kHz） | **7.29 GB** |
| PI 缓存（fp16，2×32×32，单方案 db70） | **95.5 MB** |
| 若用 4 方案消融脚本一次建 4 份 | 382.2 MB |
| D: 剩余空间 | 82.1 GB（充足） |
| 建 wave 缓存耗时（实测 133 条/秒） | ≈ **3 分钟** |
| 建 PI（实测 31.8 条/秒 × 4 方案） | ≈ **13 分钟** |

### 5.3 ⚠️ 脚本缺口（本次不修改，仅报告）

`configs/v5/base_182.yaml` 指向 `outputs/topology_pi_v5_182cls`，但**没有任何现有脚本会往这个路径写 db70**：

- `scripts/v5/build_pi_cache.py`：**不支持 `truncate_db`**（内部调用 `pi_from_waveform` 未传该参数 → 等价 raw，不是 db70）。
- `scripts/v5/run_pi_ablation.py`：能建 db70，但 `VARIANTS` 硬编码为 raw/db60/db70/db80 四份，输出到 `<out_root>/db70`。

因此启动前必须二选一：
- **方案 A（不改脚本，只改配置）**：用 `run_pi_ablation.py` 建到 `outputs/topology_pi_v5_abl_182/`，再把 `base_182.yaml` 的 `topology.cache_dir` 改成 `outputs/topology_pi_v5_abl_182/db70`。代价：多花 3 倍时间、多占 287 MB。
- **方案 B（新增单方案脚本，约 40 行）**：只建 db70 到 `outputs/topology_pi_v5_182cls`，配置无需改动，时间/空间最省。

两者都必须**先建波形缓存**，PI 才能与模型读到的音频严格同源（20 类实验即如此）。

---

## 6. 训练时间与显存估算（实测基准 + 推算）

### 6.1 实测基准（M2，bs=32，3 步，合成数据，非训练）

| 项 | 实测 |
|---|---|
| 单步耗时（LogMel 前向 + 反向 + AdamW） | **47.2 ms** |
| 每 epoch 步数（19567 // 32） | **611** |
| 纯 GPU 计算 | **28.9 s/epoch** |
| 显存峰值 | **488 MB** |

### 6.2 推算（含数据加载）

20 类实测：251 步/epoch 时 17–22 s，即约 68–88 ms/步（其中 GPU 40 ms、数据 ~28–48 ms）。
按同比例推算 182 类（每步读 32×160000 float32 = 20 MB，`num_workers=0`，波形 memmap）：

| 模型 | 单步（估） | 每 epoch（611 步 + 2445 条验证） | **30 epoch 单次训练** |
|---|---|---|---|
| M0 | ~45 ms | ~30 s + 4 s | **≈ 17–21 分钟** |
| M1 | ~48 ms | ~32 s + 4 s | **≈ 18–22 分钟** |
| M2 | ~47 ms（实测基准） | ~31 s + 4 s | **≈ 18–22 分钟** |

三个模型单种子合计 **≈ 55–65 分钟**（不含建缓存约 16 分钟）。

### 6.3 配置建议

| 项 | 建议 | 理由 |
|---|---|---|
| `batch_size` | **32（保持）** | 显存仅 488 MB，无需降；与 20 类实验一致才可比 |
| `mixed_precision` | **false（保持）** | 项目历史记录 AMP 出现 NaN；且开启后与 20 类实验不一致 |
| `num_workers` | **0（保持）** | 实测多进程反而慢（每批 20 MB 走 Windows 管道） |
| 数据加载瓶颈 | 存在但不严重 | 数据约占 1/3 步时；首 epoch 需从磁盘读 7.29 GB，可能略慢 |
| 是否需要调 lr | 保持 5e-4 | 与 20 类协议一致；要改就三臂一起改 |

---

## 7. 当前存在的问题

| # | 问题 | 严重度 | 影响 | 处理建议 |
|---|---|---|---|---|
| 1 | **182 类 wave / PI 缓存均不存在** | 🔴 阻塞 | 无法启动训练 | 先建（约 16 分钟，8 GB 磁盘） |
| 2 | **没有只建 db70 单方案的脚本** | 🔴 阻塞（需决策） | 要么多花 3 倍时间并改配置，要么新增 40 行脚本 | 建议方案 B（新增脚本），配置零改动 |
| 3 | 验证集缺 8 个类、测试集缺 13 个类 | 🟡 影响指标解释 | 182 类 macro-F1 会把这些类记 0，绝对偏低；与历史 V2 口径一致 | 报告里同时给"全部 182 类"和"仅出现类"两套 macro-F1 |
| 4 | 测试集 87.6% 录音者也出现在训练集 | 🟡 影响结论强度 | 测试分数偏乐观，不能声称"跨录音者泛化" | 论文写明局限；如需严格结论另做 author-disjoint 对照 |
| 5 | 52 个类训练样本 <30，最小类仅 5 条 | 🟡 影响稳定性 | 小类 F1 方差大，macro-F1 波动大 | 多随机种子（≥3）再下结论 |
| 6 | `outputs/topology_pi_v5_probe`、`topology_pi_v5_abl_probe` 两个 300 样本试跑缓存残留 | 🟢 整洁性 | `meta.complete=False`，训练会拒绝使用，无实质风险 | 之后可清理（本次不删） |
| 7 | 20 类的 PI 缓存目录名与 182 类不同（`topology_pi_v5_abl/db70` vs `topology_pi_v5_182cls`） | 🟢 提示 | 若误配会读到 10000 条缓存 → 立刻因 `index.json` 找不到 filename 而报错 | 无需处理（有 fail-fast 保护） |

---

## 8. 推荐正式训练配置

`configs/v5/base_182.yaml` **当前内容已可直接使用**（无需修改），关键字段：

```yaml
data:
  class_subset_file: null          # 182 类，不筛
  crop: "head"                     # 与 PI 缓存同片段
  wave_cache_dir: "outputs/wave_cache_v5_182cls"
  dataloader: {batch_size: 32, num_workers: 0, shuffle_train: true, pin_memory: true}
  split: {train_ratio: 0.8, val_ratio: 0.1, test_ratio: 0.1, random_seed: 42}
backbone: {type: audiomamba, d_model: 128, n_layers: 4, d_state: 16, d_conv: 4, expand_factor: 2}
model:
  init: {mode: v2, checkpoint: experiments/v2_fixed_input_proj_20261121_152229/checkpoints/best.pt, load_head: false}
  topology_branch: {n_dims: 2, resolution: 32, embed_dim: 128, hidden_channels: [32,64], dropout: 0.1}
  m2: {film_stage: final, film_hidden: 128, alpha_init: 0.5, bound: tanh, init_last_std: 0.0}
topology: {cache_dir: outputs/topology_pi_v5_182cls, on_missing: exclude}
train:
  epochs: 30, optimizer: {adamw, lr: 5.0e-4, weight_decay: 1.0e-4}
  scheduler: cosine_annealing, loss: {focal, alpha: 0.25, gamma: 2.0}
  mixed_precision: false, gradient_clip_norm: 5.0, selection_metric: f1_macro
```

唯一需要确认的是 `topology.cache_dir` 与最终建缓存的路径一致（见 §5.3 方案 A/B）。

---

## 9. 正式训练执行顺序

```bat
conda activate mamba
cd /d D:\Projects\MambaBird
set PYTHONIOENCODING=utf-8

:: ① 建 182 类波形缓存（约 3 分钟，7.29 GB）
python scripts\v5\build_wave_cache.py --config configs\v5\base_182.yaml --out outputs\wave_cache_v5_182cls --workers 12

:: ② 建 db70 PI 缓存（方案 A：约 13 分钟 / 382 MB；或方案 B：新增单方案脚本，约 4 分钟 / 96 MB）
python scripts\v5\run_pi_ablation.py --config configs\v5\base_182.yaml --workers 6 --probe_n 0 --out_root outputs\topology_pi_v5_abl_182

:: ③ 先只跑 M0，验证端到端（约 17–21 分钟）
python scripts\v5\train_v5.py --config configs\v5\base_182.yaml --model m0

:: ④ 核对 M0 的 run_summary / 日志无误后，再跑 M1、M2（各约 18–22 分钟）
python scripts\v5\train_v5.py --config configs\v5\base_182.yaml --model m1
python scripts\v5\train_v5.py --config configs\v5\base_182.yaml --model m2

:: ⑤ 汇总（会同时列出 20 类与 182 类，注意不要混表）
python scripts\v5\summarize_runs.py --root experiments_v5 --min_epochs 10
```

**注意**：步骤 ③ 的成功判据是日志中出现
`[优化器自检] ... 缺失 0`、`[参数更新自检] ... 未变化的可训练参数: 无`、`训练完成：best epoch=...`，
且 `run_summary.json` 里 `n_train=19567`、`n_val=2445`、`n_test=2447`、`n_classes=182`。

---

## 10. 最终回答

### 1) 当前是否具备启动 182 类实验的条件？

**代码、数据、模型三者都已具备**（182 维输出、参数量、strict 加载、优化器自检、182×182 混淆矩阵全部实测通过），
但**还不能直接敲训练命令**——缺 182 类的两个缓存（wave 7.29 GB + PI 95.5 MB），且需要先决定 PI 缓存的构建路径。

### 2) 必须先解决的问题

1. **建 182 类波形缓存**（必须，训练依赖）。
2. **建 182 类 db70 PI 缓存**，并在两方案中选一：
   - A：用 4 方案消融脚本 → 需把 `topology.cache_dir` 指到 `.../abl_182/db70`（要改配置）；
   - B：新增约 40 行的单方案脚本 → 配置零改动（**推荐**）。
3. **确定宏观指标口径**：是否同时报告"182 类 macro-F1"（与 V2 可比）和"仅测试集中出现的 169 类 macro-F1"。
4. **接受并写明两个数据局限**：验证/测试各缺 8/13 个类；测试集 87.6% 录音者出现在训练集。
   （这两项**不要**在此时修改划分——会破坏与历史基线的可比性。）

### 3) 如果具备，具体训练配置

- 三个模型统一：`base_182.yaml` 原样 + `batch_size=32`、`num_workers=0`、`epochs=30`、`lr=5e-4`、
  `weight_decay=1e-4`、FocalLoss(0.25, 2.0)、cosine、`mixed_precision=false`、`grad_clip=5.0`、
  `crop=head`、`load_head=false`、`on_missing=exclude`、`seed=42`。
- 顺序：**先 M0**（公平基线 + 端到端验证）→ M1 → M2；每个模型 18–22 分钟，三者合计约 1 小时。
- 选择指标：验证集 macro-F1；测试集**只在最终候选模型上跑一次**（`--eval_test`）。
- 之后再做 ≥3 个随机种子的复核，才允许对 M1/M2 的差异下结论。

---

## 11. 合规声明

- 未启动任何训练；未生成任何 182 类缓存；未修改任何代码/配置/权重。
- 未删除或覆盖任何文件（本报告为新建，路径此前不存在）。
- 未重新划分数据集；未下载任何文件；未扫描整个 D 盘。
- 唯一的"计算"是 3 步合成数据前向+反向基准（不计入任何实验产物）。
