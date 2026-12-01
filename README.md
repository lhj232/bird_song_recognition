# MambaBird

**基于 AudioMamba 的鸟声识别研究与大创 V1.0 系统**

MambaBird 是国家级大学生创新创业训练计划项目《基于流形约束和拓扑收缩的复杂环境下多模态鸟声识别方法研究》的代码、实验与系统实现仓库。

项目最终以**软件著作权结项**为主线：交付一个可运行的 182 类鸟声识别系统 V1.0，同时保留 FA2/LNRF、mCAF、拓扑融合、DGCR、Perch 迁移与融合等研究分支的正式实验记录。

> 当前 README 对应 **MambaBird V1.0 / 结题报告 V2.0 / 用户手册 V4**。
> 系统默认模型为 **FA2-B42**；V3 mCAF、V4 DGCR 是研究分支，**不在 V1.0 模型注册表中**。

---

## 目录

- [1. 项目概览](#1-项目概览)
- [2. 当前状态与成果边界](#2-当前状态与成果边界)
- [3. 系统功能](#3-系统功能)
- [4. 模型与技术路线](#4-模型与技术路线)
- [5. 代表性实验结果](#5-代表性实验结果)
- [6. 仓库结构](#6-仓库结构)
- [7. 快速开始](#7-快速开始)
- [8. 数据准备](#8-数据准备)
- [9. 训练与评估](#9-训练与评估)
- [10. 文档与证据索引](#10-文档与证据索引)
- [11. 限制与未完成项](#11-限制与未完成项)
- [12. 第三方组件与许可](#12-第三方组件与许可)
- [13. 项目信息](#13-项目信息)

---

## 1. 项目概览

鸟声识别在生态监测、生物多样性调查和保护区管理中具有实际需求。野外被动声学监测（PAM）通常只有单麦克风，面临背景噪声、长尾类别、近缘物种混淆和录音质量差异等问题。

本项目完成了三件事：

1. **可运行的软件系统**：MambaBird V1.0，支持 182 类鸟声识别、五个模型、单模型/多模型比较、连续窗口、历史记录、人工复核、鸟类科普和权限管理。
2. **可复现的 Mamba 基线**：AudioMamba + LogMel，配合 LNRF 局部非线性频率残差和随机时间裁剪，形成 A42/B42 对照；B42 为系统默认模型。
3. **有边界的算法研究**：
   - V3 mCAF：矩形最优传输约束的可学习前端，完成 A/B/C 三组消融、三种子验证和 C 的最终测试；
   - V5 PI：持续同调拓扑特征融合，未获稳定收益；
   - V4 DGCR：动态图 + Laplacian 收缩，分类未改善，已停止归档；
   - V6 Perch：第三方 Perch 2.0 迁移与 Fusion 对照，扩展了模型比较范围，但没有独立测试，也没有稳定融合增益。

### 研究范围说明

原申请书中的“多模态”指图像、视频、声音等异构传感器融合。实际 PAM 现场通常只有单麦克风，项目周期与算力也不足以完成异构传感器采集、标定和融合，因此项目将“多模态”调整为**单一音频上的多表征研究**：

- 时频域：Log-Mel、可学习滤波器组（mCAF）；
- 拓扑几何域：持续同调 Persistence Image；
- 预训练波形语义域：Perch 2.0 嵌入。

这**不是**“完成了异构传感器多模态融合”，报告中也不这样表述。

---

## 2. 当前状态与成果边界

| 项目 | 状态 |
|---|---|
| 软件系统 | V1.0 已完成，五模型、182 类、前后端、数据库、权限、科普、验收 |
| 默认模型 | FA2-B42（seed42，预注册代表） |
| 自研基线 | M0 / A42 / B42；LNRF 仅 58 参数 |
| V3 mCAF | 完成矩形 OT 前端、A/B/C 三组、3 seeds、C 最终测试；未进入 V1.0 |
| V4 DGCR | 完成实现与 η 诊断；分类未改善；停止归档 |
| V5 PI | 完成 M0/M1/M2 对照；未获稳定收益；未采用 |
| Perch/Fusion | 完成验证集对照与 WABAD 外部验证；无 BirdCLEF 独立测试 |
| 压缩/边缘 | 未开展（蒸馏、剪枝、量化、ONNX/TensorRT/TFLite、树莓派/Jetson 均未完成） |
| 事件检测 | V7 研究完成；未接入 V1.0 |
| 浏览器验收 | Chrome/Edge 人工全流程实测与截图完成；自动化 DOM/交互脚本未单独执行 |
| 软件著作权 | 申请材料已整理；证书编号/登记日期以实际受理结果为准 |

### 一句话定位

> **核心工程成果**是 MambaBird V1.0 + FA2-B42；**核心自主研究成果**是 V3 mCAF；Perch/Fusion 是扩展对照；PI/DGCR 是探索性/负结果。报告不把 V3-C 写成系统主模型，也不把 Fusion 写成已证明有效的融合创新。

---

## 3. 系统功能

### 3.1 用户功能

- 注册 / 登录；普通用户与管理员角色；
- 上传 WAV / MP3 / FLAC / OGG（后端实际支持格式以启动日志为准）；
- 单模型识别；多模型比较（2–5 个）；
- 182 类 Top-5 输出；
- 5 s 窗 / 2.5 s 步长滑窗；连续长音频分段；
- 识别历史、详情、复核状态、删除；
- 音频分析：波形、STFT、Log-Mel、声学指标；
- 鸟类科普、物种详情；
- 管理员：用户管理、设备管理、全部记录复核。

### 3.2 技术架构

```text
Vue 3 + Element Plus
        │  HTTP / JSON
        ▼
FastAPI（鉴权、路由、业务）
        │
        ├── Model Service（5 模型 registry）
        │     ├── M0 / A42 / B42（CUDA）
        │     ├── Perch-MLP（CPU ONNX 编码器 + GPU 头）
        │     └── Fusion（A42 GPU + Perch ONNX CPU）
        │
        └── PostgreSQL（用户、记录、复核、设备）
```

### 3.3 界面布局

声音识别页采用两栏布局：

- 左栏：音频文件 + 识别设置 + 开始识别；
- 右栏：`识别结果` / `音频分析` 切换。

实际截图见用户手册第 6 章。

---

## 4. 模型与技术路线

### 4.1 V1.0 注册的五个模型

| 模型 ID | 展示名 | 结构 | 参数量 | 设备 | 角色 |
|---|---|---|---:|---|---|
| `v5_m0_specaug` | V5-M0-SpecAug | AudioMamba + SpecAug | 507,190 | CUDA | 基础对照 |
| `v5_fa2_lnrf` | V5-FA2-LNRF（A42） | M0 + LNRF，固定头部裁剪 | 507,248 | CUDA | HeadCrop 对照 |
| `v6_fa2_randomcrop` | FA2-RandomCrop B42 | M0 + LNRF，随机时间裁剪 | 507,248 | CUDA | **系统默认** |
| `perch_mlp_s42` | Perch-MLP seed42 | Perch 2.0 冻结编码器 + MLP 头 | 883,382（头） | ONNX CPU + head CUDA | 迁移学习对照 |
| `perch_fusion_s42` | Mamba+Perch Fusion | A42 特征 + Perch 嵌入融合 | 984,872 | 混合 | 融合对照 |

模型注册表在 `web_app/model_config.py`，其中包含 checkpoint 路径、SHA256、参数量、角色和测试指标。B42 的权重约 **6.12 MB**。

### 4.2 主线演进

```text
V1 ResNet18
  → V2 AudioMamba
  → V5 M0
  → A42（+LNRF，固定头部裁剪）
  → B42（+LNRF，随机时间裁剪）
  → MambaBird V1.0
```

研究分支：

```text
V3 mCAF：矩形 OT 可学习前端（C-A 验证 +3.86 pp，Sinkhorn 独立收益未证实）
V5 PI：Persistence Image 融合（未获稳定收益）
V4 DGCR：动态图 + Laplacian 收缩（分类未改善，停止）
V6 Perch/Fusion：预训练迁移与异构融合（扩展对照，无独立测试）
```

### 4.3 关键模块

- **LNRF**：`mambabird/v5/freq_nonlinear.py`
  - 频率轴 `(5,1)` 卷积 + 零初始化输出卷积；
  - 训练起点为恒等映射，仅 58 个新增参数；
  - 目的：补足 AudioMamba 对相邻 Mel 频带局部谐波结构不敏感的问题。
- **随机裁剪**：`mambabird/v5/random_crop.py`
  - B42 训练时随机截取 5 s；验证/测试固定头部 5 s + 五窗口平均。
- **V5 训练入口**：`scripts/v5/train_fa2_randomcrop.py`
- **V3 mCAF**：`research/V3_mCAF/`
  - `models/sinkhorn.py`：矩形 OT 的 log-domain Sinkhorn；
  - `models/mcaf.py`：可学习滤波器前端；
  - `scripts/run_formal_main.py`：A/B/C × 3 seeds 正式实验。
- **V4 DGCR**：`research/V4_dynamic_topology/`
  - `models/graph.py`、`contraction.py`、`v4_model.py`；
  - `scripts/run_eta_diagnostic.py`。
- **PI 拓扑**：`mambabird/v5/`、`scripts/v5/build_pi_cache.py`。

---

## 5. 代表性实验结果

### 5.1 BirdCLEF2024 清洁测试

测试集为项目内部划分：V5 主线 2,444 条 / 169 类（解码校验剔除 3 条损坏文件）；V3 最终测试 2,447 条。指标为 5 窗口平均。

| 模型 | 测试 Accuracy | 测试 Macro-F1(182) | 说明 |
|---|---:|---:|---|
| A42 | 64.77% | 43.43% | HeadCrop 对照 |
| **B42** | **65.92%** | **43.81%** | **系统默认** |
| B43 | 65.75% | 43.87% | seed43 |
| B44 | 67.02% | 44.84% | seed44；测试后观察，不据此改选 |
| B 三模型集成 | 67.64% | 45.38% | 非默认；延迟约 ×3 |
| V3-C（mCAF） | 65.50% | 42.68% | 仅 C 测试；A/B 未测试 |

> B42 与 A42 的测试 Macro-F1 差为 **+0.38 pp**，95% CI [-1.32, 2.92]；Accuracy 差为 **+1.15 pp**。不要写成“准确率只提升 0.38 pp”。

### 5.2 WABAD 外部验证

- 129 条 60 s 录音，30 个交集物种；
- 1,548 个无重叠 5 s 窗，2,967 个滑动评测窗；
- 录音级 Bootstrap，5,000 次，BH 校正。

| 模型 | DONG cmAP | PITI cmAP | POZO cmAP |
|---|---:|---:|---:|
| B42 | 0.159 | 0.328 | 0.130 |
| Perch-MLP | 0.275 | 0.402 | 0.119 |
| Fusion | 0.285 | 0.401 | 0.098 |

Perch 在 DONG/PITI 领先；POZO 上 B42 略高，但置信区间跨 0，**不能写成“反超”或“稳健胜出”**。cmAP/AUROC 不可与 BirdCLEF Macro-F1 直接比较。

### 5.3 其他结果

- **V3 mCAF**：C-A 验证 Macro-F1 +3.86 pp（95% CI [2.64, 5.08]，p=0.00535）；C-B +0.54 pp（95% CI [-2.34, 3.42]，p=0.5052）。
- **V4 DGCR**：η=0.05/0.10/0.20 均未超过 D0；能量下降但分类 F1 未上升；单 seed。
- **20 类合成噪声**：仅 M0/M1/M2，不能外推到 182 类，也不能写成 B42/V3/V4 的噪声鲁棒性。
- **V7 事件**：B42 短事件召回 0.0157，仍是瓶颈；事件检测未接入系统。

完整结果、统计区间和限制见：

- `outputs/final_project_report_20261128/MambaBird_结题报告_V2.0.pdf`
- `outputs/final_research/final_experiment_report.md`
- `outputs/final_research/final_external_validation.md`
- `outputs/V3_mCAF/formal_main/final_test/V3_final_test_report.md`

---

## 6. 仓库结构

```text
MambaBird/
├── mambabird/                 # 核心 Python 包：数据、前端、骨干、V5、拓扑、训练器、评估
├── web_app/                   # V1.0 系统：FastAPI 后端 + Vue 前端 + 模型注册
│   ├── backend/               # 鉴权、识别、历史、复核、设备、物种、统计路由
│   ├── frontend/              # Vue 3 + Element Plus
│   ├── model_config.py        # 五模型 registry（路径、SHA、角色、测试指标）
│   └── data/                  # 鸟名、分类、科普、设备等静态数据
├── research/
│   ├── V3_mCAF/               # 矩形 OT 前端、Sinkhorn、正式实验与测试脚本
│   └── V4_dynamic_topology/   # 动态图、Laplacian 收缩、η 诊断
├── scripts/
│   └── v5/                    # V5 训练、FA2/LNRF、随机裁剪、PI、噪声评估
├── configs/
│   └── v5/                    # V5 主配置（base_182/base_20）
├── outputs/                   # 冻结实验、模型、指标、报告、截图（体量大）
│   ├── V3_mCAF/               # V3 正式实验/最终测试/冻结清单
│   ├── V4_dynamic_topology/   # V4 最终归档
│   ├── v5_fa2/                # V5 FA2 实验
│   ├── v6_perch_fusion/       # Perch/Fusion 权重与结果
│   ├── external_validation/   # WABAD
│   ├── final_research/        # 结项阶段的冻结报告、验收、用户手册
│   └── final_project_report_20261128/  # 结题报告 V2.0、材料目录
├── docs/                      # V5 runbook、消融、设计记录
├── reports/                   # 噪声、拓扑、资源等专题报告
├── experiments/               # V1/V2 等历史训练产物（checkpoint/日志）
├── experiments_v5/            # V5 训练产物
├── data_raw/                  # 原始数据（不随仓库提交）
├── data_processed/            # 预处理缓存（不随仓库提交）
├── tests/                     # 单元测试
├── deploy_service/            # 历史占位；V1.0 实际入口是 web_app
├── environment.yaml
├── requirements.txt
└── README.md
```

> `outputs/`、`experiments*/` 和 `data_raw/` 可能包含大文件/数据集，**不适合直接打包进普通 Git 仓库**。提交结项材料时只复制最终报告、必要权重和哈希清单。

---

## 7. 快速开始

### 7.1 环境要求

- Windows 10/11 或 Linux；
- Python 3.10；
- CUDA 11.8（FA2/Mamba 推理需要；无 GPU 时只能跑部分模型）；
- Node.js 18+；
- PostgreSQL 14+。

### 7.2 创建 Python 环境

```bash
conda env create -f environment.yaml
conda activate mambabird

# 后端额外依赖
pip install -r web_app/backend/requirements.txt
```

### 7.3 创建数据库

```bash
createdb mambabird

# Windows PowerShell 示例
$env:DATABASE_URL = "postgresql+asyncpg://postgres:你的密码@localhost:5432/mambabird"
```

`DATABASE_URL` 未设置时默认使用 `postgresql+asyncpg://postgres:postgres@localhost:5432/mambabird`。

初始化表、182 类鸟种、管理员和设备：

```bash
cd web_app
python -m backend.init_data \
  --csv ../data_raw/birdclef2024/train_metadata.csv \
  --taxonomy data/species_info.csv
```

默认管理员：`admin / admin123456`。**首次登录后必须修改密码**。

### 7.4 准备模型权重

模型路径在 `web_app/model_config.py` 中配置，主要包括：

```text
outputs/v5_fa2/runs/.../checkpoints/best.pt
outputs/v5_raw_pipeline_ab/runs/.../checkpoints/best.pt
outputs/v6_fa2_randomcrop/runs/.../checkpoints/best.pt
outputs/v6_perch_fusion/replication/perch_mlp_seed42.pt
outputs/v6_perch_fusion/replication/perch_fusion_seed42.pt
outputs/v6_perch_fusion/third_party/perch_v2_embedding_only.onnx
```

权重缺失时对应模型 `loaded=false`，服务仍可启动，其余模型可用。Perch ONNX 为第三方文件，需按项目记录单独准备，不随代码自动下载。

### 7.5 启动后端

```bash
cd web_app
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

启动时会加载五个模型并校验 182 类标签顺序；日志中会打印每个模型的 `loaded/device`。

### 7.6 启动前端

```bash
cd web_app/frontend
npm install
npm run dev
```

浏览器访问 `http://localhost:5173`。开发服务器通过 Vite 将 `/api` 代理到 `http://127.0.0.1:8000`。

生产构建：

```bash
npm run build
```

`dist/` 需由 Nginx 或 FastAPI 静态文件服务托管，并把 `/api` 反向代理到后端；单纯 `npm run preview` 不会自动带开发代理。

### 7.7 演示音频

`outputs/final_research/demo_audio/` 下有：

- `demo1_rorpar.ogg`（8.7 s，B42 结果示例）
- `demo2_comsan.ogg`
- `demo3_woosan.ogg`（6.6 s，A42 结果示例）
- `demo_long_houspa.ogg`（46.4 s，18 窗长音频）

---

## 8. 数据准备

### 8.1 BirdCLEF2024

将数据放入：

```text
data_raw/birdclef2024/
├── train_audio/
└── train_metadata.csv
```

数据划分固定为 seed42：

- train 19,567；
- val 2,445；
- test 2,447。

V5 主线在解码校验阶段剔除 3 条损坏/空文件，清洁测试有效 2,444 条 / 169 类；V3 最终测试仍为 2,447 条。二者是不同口径，不是数据矛盾。

### 8.2 WABAD

外部验证数据不随仓库提交。评测记录与筛选说明见：

- `outputs/final_research/final_external_validation.md`
- `outputs/external_validation/`

WABAD 仅 30 个交集物种、三个站点，不能代表全球跨域泛化。

### 8.3 音频协议

- 采样率：32 kHz；
- 窗口：5 s（160,000 点）；
- STFT：n_fft=1024，hop=320；
- Mel：128 带 × 501 帧，0–16 kHz；
- 验证/测试：固定头部 5 s + 五窗口 0/25/50/75/100% 概率平均；
- 系统推理：5 s 窗 / 2.5 s 步长滑窗。

---

## 9. 训练与评估

### 9.1 V5 主线

```bash
# B42：随机时间裁剪 + LNRF
python scripts/v5/train_fa2_randomcrop.py \
  --config configs/v5/base_182.yaml \
  --seed 42 \
  --epochs 30

# A42：固定头部裁剪 + LNRF
python scripts/v5/train_fa2.py --config configs/v5/base_182.yaml --seed 42

# M0：AudioMamba + SpecAug
python scripts/v5/train_specaugment.py --config configs/v5/base_182.yaml --seed 42
```

具体参数和运行说明见 `docs/v5_runbook.md`。

### 9.2 V3 mCAF

```bash
cd research/V3_mCAF

# 正式 A/B/C × 3 seeds（耗时长）
python scripts/run_formal_main.py

# 单元测试
python scripts/run_unit_tests.py

# 最终测试（仅在 C 冻结后）
python scripts/run_final_test.py
```

V3 的正式结论、逐 seed 结果、滤波器诊断和测试边界见：

- `outputs/V3_mCAF/formal_main/V3_formal_main_report.md`
- `outputs/V3_mCAF/formal_main/final_test/V3_final_test_report.md`

### 9.3 V4 DGCR

```bash
cd research/V4_dynamic_topology
python scripts/run_eta_diagnostic.py
```

V4 已停止归档，不建议继续作为主路线；机制与负结果见：

- `outputs/V4_dynamic_topology/final_archive/V4_DGCR_final_report.md`
- `outputs/V4_dynamic_topology/diagnostics_eta/V4_eta_diagnostic_report.md`

### 9.4 评估

常用入口：

```bash
python scripts/v5/run_fa2_eval.py
python scripts/v5/evaluate_noise_robustness.py
python scripts/v5/evaluate_robustness_multiseed.py
```

指标文件、冻结清单和 SHA 见 `outputs/` 对应实验目录。**不要在没有重新冻结的情况下覆盖正式测试结果。**

---

## 10. 文档与证据索引

### 10.1 结项报告与手册

- 结题报告 V2.0：
  - `outputs/final_project_report_20261128/MambaBird_结题报告_V2.0.pdf`
  - `outputs/final_project_report_20261128/MambaBird_结题报告_V2.0.docx`
- 用户手册 V4：
  - `outputs/final_research/user_manual_v2.0/MambaBird_V1.0_用户手册_V4.pdf`
  - `outputs/final_research/user_manual_v2.0/MambaBird_V1.0_用户手册_V4.docx`
- 结项材料目录：
  - `outputs/final_project_report_20261128/结项材料目录.md`

### 10.2 关键证据

| 内容 | 文件 |
|---|---|
| V5–V7 总览 | `outputs/final_research/final_experiment_report.md` |
| 系统验收 | `outputs/final_research/system_acceptance_report.md` |
| WABAD 外部验证 | `outputs/final_research/final_external_validation.md` |
| V3 正式报告 | `outputs/V3_mCAF/formal_main/V3_formal_main_report.md` |
| V3 最终测试 | `outputs/V3_mCAF/formal_main/final_test/V3_final_test_report.md` |
| V4 最终归档 | `outputs/V4_dynamic_topology/final_archive/V4_DGCR_final_report.md` |
| 全模型对比 | `outputs/project_route_review_20261128/all_models_comparison.md` |
| 模型冻结/SHA | `outputs/v6_model_freeze/`、`outputs/final_model_comparison/SHA256SUMS.txt` |
| 申请书完成情况 | `outputs/final_research/大创申请书完成情况对照报告.docx` |

### 10.3 运行与设计记录

- `docs/v5_runbook.md`：V5 训练/评估流程；
- `docs/v5_m0_m1_m2_comparison_report.md`：PI 对照；
- `reports/v5_noise_robustness_multiseed.md`：20 类噪声；
- `web_app/pictures/`：系统架构图、功能模块图、模型结构图、音频处理流程图。

---

## 11. 限制与未完成项

### 数据

- BirdCLEF2024 单数据集为主；
- 长尾严重：V5 测试 169 类、验证 174 类；
- WABAD 只有三站点、30 个交集物种，部分录音标注不完整；
- 20 类合成噪声不能代表 182 类。

### 方法

- V3 只有 C 进入最终测试，A/B 没有测试结果；
- Sinkhorn 约束的独立分类收益未获证明；
- V4 只有 seed42 的描述性结果；
- Perch 预训练语料与 BirdCLEF 可能存在来源关联；
- Perch-Fusion 未证明稳定增益。

### 工程

- V3/V4 未集成进 V1.0；
- 事件检测未接入；
- 没有模型量化、剪枝和边缘设备部署；
- 没有 CNN/Transformer 全量横向对比；
- 浏览器完成人工验收，但自动化 DOM/交互脚本未执行。

### 结论纪律

不能声称：

- “mCAF/Sinkhorn 显著提升”；
- “拓扑收缩提升分类/噪声鲁棒性”；
- “准确率提升 +5–10%”；
- “完成了真正多模态”；
- “完成了压缩/边缘部署”；
- “完成了 CNN/Transformer 全面对比”；
- “Perch/Fusion 已证明融合有效”。

---

## 12. 第三方组件与许可

| 组件 | 说明 |
|---|---|
| BirdCLEF2024 | 原始数据不随仓库提交；使用需遵守数据集许可 |
| WABAD | 外部验证数据；不随仓库提交原始音频 |
| Perch 2.0 | Google 第三方预训练编码器；ONNX 文件不随仓库自动分发，遵循其许可 |
| mamba_ssm / PyTorch / torchaudio | 按各自开源许可使用 |
| Vue / Element Plus / FastAPI / PostgreSQL | 按各自开源许可使用 |

本仓库目前**没有声明统一的开源许可证**。代码与模型主要用于项目结项、教学和 research 复现；对外使用、再分发或商用前，请先确认第三方数据/模型许可并联系项目组。

---

## 13. 项目信息

- 项目类别：国家级大学生创新创业训练计划
- 项目名称：基于流形约束和拓扑收缩的复杂环境下多模态鸟声识别方法研究
- 软件名称：MambaBird 鸟类声音识别系统 V1.0
- 所属学院：北京林业大学信息学院
- 指导教师：王新阳
- 结项方式：软件著作权结项
- 当前报告：结题报告 V2.0（2026-11-30）

### 引用与致谢

如果使用本仓库的代码或结果，请引用项目结题报告，并注明：

> MambaBird: 基于 AudioMamba 的鸟声识别系统与研究，大学生创新创业训练计划结题报告，2026。

感谢 BirdCLEF2024、WABAD、Google Perch、AudioMamba、mamba_ssm、PyTorch、Vue、FastAPI 等开源数据与工具。

---

## 14. 维护约定

- 训练配置放 `configs/`，不要硬编码超参数；
- 正式实验结果放 `outputs/<实验名>/`，保留 `config_snapshot`、`metrics`、SHA；
- V3/V4 等研究分支不改动 V1.0 registry；
- 任何新模型进入系统前，必须提供 checkpoint SHA、182 类标签校验和至少一次协议一致性测试；
- 更新 README 时同步检查 `web_app/model_config.py`、结题报告和用户手册的模型清单是否一致。
