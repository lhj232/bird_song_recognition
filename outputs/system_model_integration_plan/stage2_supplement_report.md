# 阶段2 补充报告：ONNX Runtime 环境核查与补充推理证据

生成时间：2026-11-25 ｜ **只读核查 + 独立样例推理；未安装/升级/卸载任何包，未改环境或源码**

样本音频：`data_raw/birdclef2024/unlabeled_soundscapes/1000308629.ogg`（**无标注声景，非 BirdCLEF 正式测试集、非 WABAD**），截取 20 s，7 窗。

---

## 一、环境核查（只读）

### 1.1 两环境版本对照

| 组件 | `mamba`（正式 Web 后端计划环境） | `outputs/v6_perch_fusion/env` | 说明 |
|---|---|---|---|
| Python | **3.10.20** | **3.10.20** | 完全一致 |
| **onnxruntime** | **缺失** | **1.23.2** | 唯一关键差异（另有 2 个纯 Python 依赖） |
| numpy | 1.26.4 | 1.26.4（**共享 mamba 的包**） | 同一份安装 |
| protobuf | 7.35.1 | 7.35.1（**共享 mamba 的包**） | 同一份安装 |
| torch | 2.1.1+cu118 | 2.1.1+cu118（共享） | 未改 |
| torchaudio | 2.1.1+cu118 | 2.1.1+cu118（共享） | 未改 |
| mamba_ssm | 1.1.3 | 1.1.3（共享） | 未改 |
| CUDA | 11.8（可用） | 11.8（可用） | 未改 |
| fastapi | 0.111.0 | 0.111.0（共享） | — |
| uvicorn | 0.30.1 | 0.30.1（共享） | — |
| sqlalchemy / pydantic | 2.0.51 / 2.7.4 | 同（共享） | — |
| soundfile / librosa / scipy | 0.12.1 / 0.10.2.post1 / 1.15.3 | 同（共享） | — |
| pip | 26.1.1 | 23.0.1 | 仅 venv 自身 pip |

> **关键事实**：perch env 是 `python -m venv --system-site-packages` 创建的，numpy/protobuf/packaging/sympy 等**实际就来自 mamba 的 site-packages**（路径已核实）。
> 因此两环境的科学计算栈**是同一套**，perch env 相对 mamba 只多装了 3 个包。

### 1.2 onnxruntime 的依赖情况

`onnxruntime-1.23.2.dist-info/METADATA` 声明依赖：

| 依赖 | 要求 | mamba 现状 | 结论 |
|---|---|---|---|
| numpy | >=1.21.6 | 1.26.4 | ✅ 满足 |
| packaging | any | 26.0 | ✅ 满足 |
| protobuf | any | 7.35.1 | ✅ 满足（perch env 用同一版本已稳定运行） |
| sympy | any | 1.14.0 | ✅ 满足 |
| coloredlogs | — | **缺失** | ❌ 需装（纯 Python，很小） |
| flatbuffers | — | **缺失** | ❌ 需装（纯 Python，很小） |

### 1.3 两个环境的实际推理差异（补充证据）

**A. `mamba` 环境**（`load_all` 3.64 s）：

| 模型 | 结果 | Top-1 | 置信度 | 类别数 | NaN/Inf | 概率和 | 窗口 | 耗时 |
|---|---|---|---:|---:|---|---:|---:|---:|
| `v5_m0_specaug` | ✅ | eurcoo | 0.2721 | 182 | 无 | 0.99999 | 7 | 255.2 ms |
| `v5_fa2_lnrf` | ✅ | grnwar1 | 0.2516 | 182 | 无 | 1.00005 | 7 | 90.4 ms |
| `v6_fa2_randomcrop` | ✅ | labcro1 | 0.2376 | 182 | 无 | 0.99998 | 7 | 19.5 ms |
| `perch_mlp_s42` | ❌ | — | — | — | — | — | — | `ModuleNotFoundError: No module named 'onnxruntime'` |
| `perch_fusion_s42` | ❌ | — | — | — | — | — | — | 同上 |

**B. perch env**（`load_all` 3.53 s）：

| 模型 | 结果 | Top-1 | 置信度 | 类别数 | NaN/Inf | 概率和 | 窗口 | 耗时 |
|---|---|---|---:|---:|---|---:|---:|---:|
| `v5_m0_specaug` | ✅ | eurcoo | 0.2721 | 182 | 无 | 0.99999 | 7 | 257.5 ms |
| `v5_fa2_lnrf` | ✅ | grnwar1 | 0.2516 | 182 | 无 | 1.00005 | 7 | 94.3 ms |
| `v6_fa2_randomcrop` | ✅ | labcro1 | 0.2376 | 182 | 无 | 0.99998 | 7 | 17.4 ms |
| `perch_mlp_s42` | ✅ | crseag1 | 0.0808 | 182 | 无 | 1.00002 | 7 | 294.6 ms |
| `perch_fusion_s42` | ✅ | crseag1 | 0.1399 | 182 | 无 | 0.99995 | 7 | 295.8 ms |

**结论**：
1. 三条 Mamba 路线在**两个环境结果完全一致**（Top-1、置信度、概率和一致），说明适配器未改变计算逻辑；
2. Perch/Fusion 在 mamba 环境**仅因缺 onnxruntime 失败**，其余依赖均满足；
3. 五路线在 perch env 全部正常，182 维输出、无 NaN/Inf、概率和 ≈1。

> 证据文件：`stage2_supplement_inference_mamba.json`、`stage2_supplement_inference_perch.json`、`env_audit.json`、`env_deps.json`。

---

## 二、推荐方案（待批准，尚未执行）

### 方案 A（推荐）：向 mamba 环境补装 3 个包，不触碰任何现有版本

```powershell
# 1) onnxruntime 本体（与已验证版本完全一致），--no-deps 避免 pip 动 numpy/protobuf
D:\python_soft\miniconda\envs\mamba\python.exe -m pip install --no-deps onnxruntime==1.23.2

# 2) 两个缺失的纯 Python 依赖（固定版本，与 perch env 一致）
D:\python_soft\miniconda\envs\mamba\python.exe -m pip install coloredlogs==15.0.1 flatbuffers==25.12.19

# 3) 验证
D:\python_soft\miniconda\envs\mamba\python.exe -c "import onnxruntime as o; print(o.__version__, o.get_available_providers())"
```

| 项 | 影响 |
|---|---|
| 下载量 | 约 15–20 MB（onnxruntime CPU 轮子 + 2 个小包） |
| 磁盘 | 约 +50 MB（安装后） |
| 对 torch / CUDA / mamba_ssm / numpy / protobuf | **无任何改动**（`--no-deps` 保证） |
| 对后端 | 启动后 Perch/Fusion 可直接用 `mamba` 环境运行，无需切换解释器 |
| 风险 | 低。onnxruntime 与 protobuf 7.35.1 的兼容性已在 perch env 中**实测通过**（同一份 protobuf） |
| 回滚 | `pip uninstall -y onnxruntime coloredlogs flatbuffers` |

### 方案 B（零安装，立即可用）：用 perch env 启动后端

```powershell
D:\Projects\MambaBird\outputs\v6_perch_fusion\env\Scripts\python.exe -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

| 优点 | 缺点 |
|---|---|
| 现在就能跑通五路线（已实测 5/5） | 解释器位于 `outputs/` 下，属于实验产物目录，不适合作为正式部署入口 |
| 不需要任何安装 | 若清理 `outputs/` 会连带失效 |

### 方案 C（不推荐）：用 PYTHONPATH 把 perch env 的 site-packages 注入 mamba

会引入重复的 `onnxruntime` 与潜在的 DLL/ABI 混淆，排障成本高，不建议。

**建议顺序**：先用 **B** 完成阶段 3 的 API/前端联调（零风险），待你批准后执行 **A** 作为正式部署环境；两者可并存，不冲突。

---

## 三、阶段2 推理证据完整性核对

对照 `stage2_test_results.json`：

| 路线 | 阶段2 证据 | 本次补充 | 结论 |
|---|---|---|---|
| M0-SpecAug | ✅ 有（95 窗，240 s） | ✅ 有（7 窗，20 s） | 完整 |
| A42 | ✅ 有 | ✅ 有 | 完整 |
| B42 | ✅ 有 | ✅ 有 | 完整 |
| Perch-MLP | ✅ 有（但仅在 perch env 跑过） | ✅ mamba 失败原因 + perch 成功 | 完整（含环境依赖证据） |
| Fusion | ✅ 有（同上） | ✅ 同上 | 完整 |

> 阶段2 原测试**没有缺失**；本次补充的是「mamba 环境下的失败模式」与「更短样本的一致性」两类证据。

---

## 四、待批准事项

| # | 事项 | 建议 |
|---|---|---|
| 1 | 是否执行**方案 A**（向 mamba 安装 onnxruntime 1.23.2 + 2 个依赖） | 建议批准；不触碰 torch/CUDA/numpy/protobuf |
| 2 | 阶段3 联调期是否改用**方案 B**（perch env 启动） | 建议是（零安装、五路线全通） |
| 3 | `probs`（182 维）是否随识别结果入库 | 建议 API 返回但**入库时裁剪**为 top20 + top5，控制 DB 体积 |
| 4 | 是否允许在阶段3 修改 `recognition.py`（仅新增响应字段/比较参数） | 需批准，否则前端无法展示 family/参数 |

---

## 五、本轮未做的事

- 未安装/升级/卸载任何包；
- 未修改 Conda 环境、源码、权重、前端、数据库；
- 未使用 BirdCLEF 正式测试集或 WABAD 数据做本次补充推理。
