# Task 2：PI 方案（raw16 vs db70）对 M1 / M2 的影响

生成时间：2026-11-22 ｜ 数据：20 类（train 8057 / val 967 / test 976）｜ seed=42 ｜ 15 epoch ｜ 验证集 macro-F1 选模 ｜ 测试集未使用

## 1. 四组实验状态

全部成功。四组均：`[优化器自检] 缺失 0`、`未变化的可训练参数: 无`、无 NaN/Inf、`checkpoints/best.pt` 正常保存、各自独立 `run_summary.json` / `train.log`。

## 2. 指标对照表

| 模型 | PI方案 | Best Epoch | Val Accuracy | Macro Precision | Macro Recall | Macro-F1 | 参数量 | 训练耗时 |
|---|---|---|---|---|---|---|---|---|
| M1 | raw16 | 8 | 74.25% | 74.05% | 73.82% | 73.71% | 861,492 | 208.1 s |
| M1 | db70 | 8 | 73.53% | 73.48% | 73.33% | 73.00% | 861,492 | 204.5 s |
| M2 | raw16 | 8 | 72.70% | 72.63% | 72.03% | 72.01% | 850,677 | 203.5 s |
| M2 | db70 | 8 | 73.63% | 73.46% | 73.03% | 72.98% | 850,677 | 202.2 s |

### 2.1 缓存自证（防止两组实际加载同一份缓存）

| 实验 | 实际加载目录 | meta.truncate_db | 前 500 行 PI 均值 |
|---|---|---|---|
| M1-raw16 | `D:\Projects\MambaBird\outputs\topology_pi_v5_abl\raw` | None | 0.016459 |
| M1-db70 | `D:\Projects\MambaBird\outputs\topology_pi_v5_abl\db70` | 70.0 | 0.016125 |
| M2-raw16 | `D:\Projects\MambaBird\outputs\topology_pi_v5_abl\raw` | None | 0.016459 |
| M2-db70 | `D:\Projects\MambaBird\outputs\topology_pi_v5_abl\db70` | 70.0 | 0.016125 |

两份缓存的 filename→行号 映射完全相同（10000 条，0..9999 一一对应），但内容不同（前 500 行最大差 1.0000），确认截断变量被真正切换。

## 3. db70 相对 raw16 的变化

| 模型 | ΔAccuracy | ΔMacro-P | ΔMacro-R | ΔMacro-F1 |
|---|---|---|---|---|
| M1 | -0.72 pp | -0.57 pp | -0.49 pp | -0.71 pp |
| M2 | +0.93 pp | +0.83 pp | +1.01 pp | +0.97 pp |

参考：967 个验证样本、准确率约 0.74 时，二项标准误约 **1.41 pp**。上表所有变化都小于 1 个标准误。

## 4. 逐条回答

### Q1. M1 中 db70 相对 raw16 的变化
Accuracy -0.72 pp，Macro-F1 -0.71 pp；Precision -0.57 pp，Recall -0.49 pp。**四项全部下降**。

### Q2. M2 中 db70 相对 raw16 的变化
Accuracy +0.93 pp，Macro-F1 +0.97 pp；Precision +0.83 pp，Recall +1.01 pp。**四项全部上升**。

### Q3. db70 是同时改善两个模型，还是只对某一个有效
都不是。**方向相反**：对 M2 有帮助（+0.93 pp Acc），对 M1 有害（−0.72 pp Acc）。因此不能声称 db70 带来普遍收益；在两个模型上取平均后约为 +0.11 pp，等于零。

### Q4. 是否存在 Accuracy 上升但 Macro-F1 下降
不存在。四组里 Acc 与 Macro-F1 同向变化（M1 两者都降、M2 两者都升），差值的符号与量级一致（0.7–1.0 pp）。

### Q5. 异常现象或配置不一致
没有配置不一致。检查结果：两份缓存 `complete=True`、filename 集合与行号映射完全相同、20 类 10000 条全部在缓存中、四组仅 `model.type` 与 `topology.cache_dir` 不同、epochs/lr/bs/seed/裁剪/初始化权重完全一致、`load_head=false` 使 20 类分类头同样从头训练。

有一个**必须记录的观察**（不是错误）：四组 best epoch 都落在第 8 轮，训练 3 轮后 train_loss 就降到 0.05 以下，而 val_loss 从第 4–5 轮起持续上升——20 类任务在 15 epoch 内已进入明显过拟合区，模型选择主要依赖验证集早期轮次，这会让单次运行的方差偏大。

### Q6. 后续正式实验应该用 raw 还是 db70
**建议把 db70 固定为拓扑分支的标准描述子**，理由与边界如下（详见第 6 节）。

## 5. 与上一轮（float32 PI 缓存）的对照：一个更大的效应

上一轮 20 类的 M1/M2 用的是 `outputs/topology_pi_v5_20cls`（PI 由 **float32 解码**生成）；本轮 raw16 用的是 ablation 的 `raw`（由 **int16 波形缓存**生成）。两者波形只差 ~3e-5（-90 dB），但 PI 会明显变化。

| 模型 | float32 PI（上一轮） | int16 raw（本轮） | 变化 |
|---|---|---|---|
| M1 | 73.42% / F1 72.92% | 74.25% / F1 73.71% | +0.83 pp |
| M2 | 74.25% / F1 73.61% | 72.70% / F1 72.01% | -1.55 pp |

**仅更换 PI 生成口径（分类器、数据、超参全不变）就让 M1 升 0.83 pp、M2 降 1.55 pp。**这个“口径效应”比 db70 的效应更大，而且方向也相反。

模型排名因此不稳定：

| PI 方案 | M1 Acc | M2 Acc | 谁更好 |
|---|---|---|---|
| float32 raw | 73.42% | 74.25% | M2 高 0.83 pp |
| int16 raw | 74.25% | 72.70% | M1 高 1.55 pp |
| int16 db70 | 73.53% | 73.63% | M2 高 0.10 pp |

三种口径下排名翻转两次，所有差距都在 1.6 pp 以内（≈1.1 个标准误）。**结论：在 20 类、单种子条件下，M1 与 M2 之间没有可复现的优劣，任何“M2 更好”的说法都不成立。**

## 6. 建议（明确区分证据强度）

**观测事实**
1. db70 对 M2 有 +0.93 pp、对 M1 有 −0.72 pp 的变化，方向相反，且都小于 1 个标准误。
2. db70 与 raw 的参数量、训练耗时完全相同（202–208 s）。
3. Task 1 已确定：db70 的 rel_L2 稳定性为 0.0220，raw 为 0.2160（好 ~10 倍），kNN 同类率持平（7.16% vs 7.14%）。

**建议：把 db70 固定为 182 类 M1/M2 的标准 PI 方案。**
依据：(a) 分类性能上的差异在噪声内，不构成反对理由；(b) 描述子可复现性明显更好（对解码精度/管线变化不敏感），这才是论文可复现的关键；(c) M0 不使用拓扑，因此换 PI 方案不影响 M0 与 M1/M2 的可比性；(d) 只维护一种 PI 定义，减少变量。

**必须同时接受的代价与限制**
1. 不能声称 db70 提升精度。它只是在精度不变的前提下更稳定。
2. 20 类的 raw16 结果与 182 类若用 db70，属于不同 PI 口径，跨规模比较本来就禁止，但要写清楚。
3. **在 182 类正式开跑之前，建议先用 3 个种子确认 db70 没有系统性损害**（每种子约 3.5 分钟，共约 10 分钟/模型）。

**未验证的推测（不得当作结论）**
1. 「M1 降、M2 升」可能来自两种融合方式对输入分布变化的敏感度不同：M1 是拼接+MLP，输入维度里 64 维被拓扑占据；M2 是用拓扑生成 γ/β 再逐通道调制。截断改变了拓扑编码器输入的空间结构，对两条路径的影响未必同向。此解释未做任何针对性实验验证。
2. 20 类任务已过拟合（train_loss→0.001，val_loss 持续上升），小数据集上的差异更容易被初始化噪声主导——这可能才是排名翻转的真实原因。
3. 若把训练轮数压到 6–8 轮或加正则，db70 的方向性差异可能消失；未验证。

## 7. 复现命令

```bat
conda activate mamba
cd /d D:\Projects\MambaBird
set PYTHONIOENCODING=utf-8
python scripts\v5\train_v5.py --config configs\v5\base_20.yaml --model m1 --tag raw16 --set topology.cache_dir=outputs/topology_pi_v5_abl/raw
python scripts\v5\train_v5.py --config configs\v5\base_20.yaml --model m1 --tag db70  --set topology.cache_dir=outputs/topology_pi_v5_abl/db70
python scripts\v5\train_v5.py --config configs\v5\base_20.yaml --model m2 --tag raw16 --set topology.cache_dir=outputs/topology_pi_v5_abl/raw
python scripts\v5\train_v5.py --config configs\v5\base_20.yaml --model m2 --tag db70  --set topology.cache_dir=outputs/topology_pi_v5_abl/db70
```
