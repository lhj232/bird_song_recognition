# 模型接入矩阵

生成时间：2026-11-25 ｜ 判断依据均为实际文件与代码

| 模型 | 权重存在 | 推理代码存在 | 前处理明确 | 能否接入 | 依赖 |
|---|---|---|---|---|---|
| **M0-SpecAug（A′）** | ✅ 6.11 MB | ✅ `v5_m0` 分支 | ✅ LogMel 128/1024/320/1024 | **已接入**（当前 `v5_m0_specaug`） | torch + mamba_ssm，GPU |
| **FA2-HeadCrop A42** | ✅ 6.12 MB | ✅ `v5_fa2` 分支 | ✅ 同上 | **已接入**（当前 `v5_fa2_lnrf`，**但显示名未区分 A42**） | 同上 |
| **FA2-RandomCrop B42** | ✅ 6.12 MB，SHA `171038164da3…` | ✅ 复用 `v5_fa2` 分支 | ✅ 同上（训练裁剪不同，推理相同） | **可直接接入**（仅改配置） | 同上 |
| FA2-RandomCrop B43/B44 | ✅ 6.12 MB | ✅ 同上 | ✅ 同上 | 可接入（**同架构种子，不应作为独立架构展示**） | 同上 |
| **Perch-MLP** | ✅ 3.37 MB + ONNX 43.03 MB | ⚠️ 仅离线脚本（`v6_perch_fusion/code/fusion_model.py` + `scripts/02_extract_features.py`），**服务层无分支** | ✅ 原始 32 kHz / 160,000 采样 → ONNX → 1536 维 → MLP | **需新增 `perch_mlp` 分支** | onnxruntime（CPU）+ torch |
| **Fusion** | ✅ 1.83 MB（头）+ ONNX + 冻结 Mamba | ⚠️ 同上 | ✅ Perch 1536 维 + Mamba 128 维双分支 | **需新增 `perch_fusion` 分支** | onnxruntime + torch + FA2 权重 |
| 拓扑 M1/M2 | ✅ 存在（V4/V5 实验） | ✅ `topology_fusion` 分支（V4） | ⚠️ 依赖 topology cache | **实验性，不注册** | PD/PI 计算 + cache |
| mCAF | ❌ 无实现 | ❌ 未注册（registry 注释） | — | **不接入** | — |

## Perch 编码器细节（实测，来自 `perch_smoke_test.json`）

| 项 | 值 |
|---|---|
| 路径 | `outputs/v6_perch_fusion/third_party/perch_v2_embedding_only.onnx` |
| 大小 / SHA256 | 43.03 MB / `26ec3494adc6aa69…` |
| 运行后端 | onnxruntime 1.23.2，**CPUExecutionProvider** |
| 输入 | `[batch, 160000]`（32 kHz × 5 s，float32） |
| 输出 | `[batch, 1536]` |
| 单窗耗时 | 37.8 ms（CPU，不含解码） |
| 许可/来源 | **Google Perch 2.0，第三方预训练模型，非本项目原创** |

## 逐模型代码依据

| 模型 | 构建类 | 文件:行 |
|---|---|---|
| M0 / A42 / B42 | `SpecAugModel` / `M0LNRFModel` | `mambabird/v5/specaugment.py`、`mambabird/v5/freq_nonlinear.py` |
| Perch-MLP | `PerchMLP`（LN→Linear(1536,512)→GELU→Dropout→Linear(512,182)） | `outputs/v6_perch_fusion/code/fusion_model.py:10` |
| Fusion | `PerchFusionHead`（双投影 d=256 + Softmax 门控 + Linear(256,182)） | 同上 `:28` |
| Perch 编码器 | `onnxruntime.InferenceSession(..., providers=["CPUExecutionProvider"])` | `outputs/v6_perch_fusion/scripts/02_extract_features.py:67` |
