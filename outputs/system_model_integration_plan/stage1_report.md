# 阶段1 执行报告（model_config.py 五路线注册）

执行时间：2026-11-25 ｜ **只改 1 个文件**：`web_app/model_config.py`

## 1. 修改概况

| 项 | 值 |
|---|---|
| 修改文件 | `web_app/model_config.py` |
| 备份 | `web_app/model_config.py.bak_stage1_20261125`（132 行，sha256 `a1f2290ab2d9ccf6…`） |
| 新文件 | 253 行，sha256 `ad4f40d60aacbd6d…` |
| 差异 | +122 / -1 行（见 `stage1_model_config.diff`） |
| 其它文件 | **未改动**（web_app 下无其他文件在本次被写入） |

## 2. 五路线注册（与冻结清单核对）

| ID | 路线 | family | 权重 | SHA256（前 16） | 参数 | 大小 | 测试成绩 |
|---|---|---|---|---|---:|---:|---|
| `v5_m0_specaug` | M0-SpecAug | mamba | `outputs/v5_raw_pipeline_ab/runs/v5_182cls_m0-specaug-headraw_s42_20261123_135156/checkpoints/best.pt` | `5f2cb4ac8c67c406` | 507,190 | 6.11 MB | 无（未参加正式测试） |
| `v5_fa2_lnrf` | FA2-HeadCrop **A42** | mamba | `outputs/v5_fa2/runs/V5_FA2_LNRF_seed42_m0lnrf_s42_20261123_163105/checkpoints/best.pt` | `aabcbd0bde930e66` | 507,248 | 6.12 MB | 测试 F1(182) 43.43% |
| `v6_fa2_randomcrop` | FA2-RandomCrop **B42**（默认） | mamba | `outputs/v6_fa2_randomcrop/runs/V5_FA2_RANDCROP_m0lnrf_s42_20261124_204936/checkpoints/best.pt` | `171038164da3b21e` | 507,248 | 6.12 MB | 测试 F1(182) 43.81% |
| `perch_mlp_s42` | Perch-MLP seed42 | perch | `outputs/v6_perch_fusion/replication/perch_mlp_seed42.pt` + ONNX | `7b3ebf600d89c71c`（头）/ `26ec3494adc6aa69`（ONNX） | 883,382（头） | 3.37 MB（+ONNX 43.03 MB） | 无独立测试 |
| `perch_fusion_s42` | Fusion seed42 | fusion | `outputs/v6_perch_fusion/replication/perch_fusion_seed42.pt` + ONNX + **A42** | `651f415796d759f2`（头） | 984,872（477,624 头 + 507,248 冻结） | 1.83 MB | 无独立测试 |

## 3. 兼容性

| 项 | 结果 |
|---|---|
| 旧 ID `v5_fa2_lnrf` | **保留**，仍指向 A42（路径未变、语义未变） |
| 旧 ID `v5_m0_specaug` | **保留**，路径未变 |
| `DEFAULT_MODEL` | `v5_fa2_lnrf` → **`v6_fa2_randomcrop`** |
| 历史记录 | 未触碰数据库；旧记录的 `model_name` 仍可解析 |
| 数据库 | 未清空、未重建 |

## 4. 推理协议

- `WINDOW_SECONDS=5.0`、`HOP_SECONDS=2.5`、`DEVICE=auto` **未改**；
- 新增条目均带 `eval_protocol="research_5window_even"` 与 `system_protocol="sliding_5s_hop2.5"`，
  便于前端区分“研究口径”与“系统口径”，**禁止把测试集 Macro-F1 当系统准确率**。

## 5. 测试记录

| 测试 | 命令 | 结果 |
|---|---|---|
| 语法 | `python -c "import ast; ast.parse(...)"` | OK |
| 注册表 | `05_stage1_check.py` | 5 个 ID；默认 B42；5/5 SHA 匹配；5/5 文件存在 |
| 兼容性 | 同上 | `v5_fa2_lnrf`→A42、`v5_m0_specaug`→M0 路径未变 |
| Fusion 分支 | 同上 | `mamba_checkpoint_sha256 == A42 sha` → True |
| 服务加载 | `06_stage1_service.py`（`load_all()`） | 3 个 Mamba 全部 `loaded=True, device=cuda`；Perch/Fusion 安全失败 `未知 build 类型`，服务不崩溃 |
| 端到端冒烟 | `07_smoke.py`（POZO 一条 60 s 音频，23 窗） | B42：890 ms（首调用含预热），top1 `blakit1` 0.166；A42：67 ms，top1 `gargan` 0.113 |

## 6. 未解决 / 待阶段3-4 处理

| 项 | 说明 |
|---|---|
| `perch_mlp` / `perch_fusion` 的 build 分支 | 尚未实现，当前加载失败（预期）；阶段 3/4 补齐后即可用 |
| ONNX Session 管理 | 阶段 3 引入单例缓存 |
| `/api/system/models` 字段扩展 | 阶段 6 实现（当前使用旧字段，不影响运行） |
| 前端分组下拉 | 阶段 7 实现 |

## 7. 回滚

```powershell
Copy-Item web_app\model_config.py.bak_stage1_20261125 web_app\model_config.py -Force
```
