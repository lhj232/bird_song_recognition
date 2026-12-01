# 变更文件清单（本次任务）

生成时间：2026-11-24 19:17

## 新增（全部位于 `outputs/v6_perch_fusion/`）

| 路径 | 说明 |
|---|---|
| `env/` | 独立 venv（仅新增 onnxruntime） |
| `third_party/perch_v2_embedding_only.onnx` | Perch 2.0 嵌入模型（43 MB） |
| `third_party/perch_v2.py`、`perch_v2_models.json` 等 | 备选实现与元数据（未用于主流程） |
| `features/*.npz` | Perch / Mamba 特征缓存与元数据 |
| `checkpoints/*.pt` | Perch-MLP 与 PerchFusion 最佳权重 |
| `scripts/01..05*.py` | 冒烟测试、特征提取、训练、对比脚本 |
| `code/fusion_model.py` | 融合模型定义 |
| `reports/*` | 训练、环境、对比、清理清单等 |

## 修改

**无**。本次未修改任何既有模型代码、训练配置、数据库或前端代码。

> 若后续执行 P6 系统接入，将新增 `web_app/model_config.py` 的模型注册项与
> `model_service.py` 的构建分支，并新增独立推理封装；届时另行记录。
