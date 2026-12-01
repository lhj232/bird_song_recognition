# 软件版本与技术清单（software_version_manifest）

编制日期：2026-11-24

---

## 1. 软件基本信息

| 项 | 内容 |
|---|---|
| 软件名称 | MambaBird鸟类声音识别系统 |
| 软件版本 | V1.0 |
| 文档名称 | 用户操作手册 |
| 著作权人 | 【待确认】 |
| 开发方式 | 多人合作开发（权属依据待核实，见 `copyright_ownership_checklist.md`） |
| 项目目录 | `D:\Projects\MambaBird\web_app` |

> 说明：软件版本统一为 **V1.0**。模型侧存在内部实验编号（如 `v5_fa2_lnrf`、`v5_m0_specaug`），
> 这些是**模型标识**，不是软件版本号，不会出现在封面与页眉中。

---

## 2. 运行环境（实测）

| 项 | 实测值 |
|---|---|
| 操作系统 | Windows 10（本机） |
| Python | 3.10（conda 环境 `mamba`） |
| 深度学习框架 | PyTorch 2.1.1 + CUDA 11.8；`mamba_ssm` 1.1.3 |
| Web 框架 | FastAPI + Uvicorn |
| 数据库 | PostgreSQL（库名 `mambabird`，`localhost:5432`） |
| 前端 | Vue 3 + Vite + Element Plus + ECharts |
| 音频处理 | torchaudio / librosa / soundfile（libsndfile 1.2.0） |
| 推理设备 | NVIDIA GeForce RTX 4060 Laptop GPU（CUDA） |

---

## 3. 模型与权重

| 模型标识 | 界面显示名称 | 权重文件 | SHA256（前 16 位） | 大小 | 类别数 |
|---|---|---|---|---|---|
| `v5_fa2_lnrf` | V5-FA2-LNRF（局部非线性频率残差） | `outputs/v5_fa2/runs/V5_FA2_LNRF_seed42_m0lnrf_s42_20261123_163105/checkpoints/best.pt` | `aabcbd0bde930e66` | 6.1 MB | 182 |
| `v5_m0_specaug` | V5-M0-SpecAug（AudioMamba 基础对照） | `outputs/v5_raw_pipeline_ab/runs/v5_182cls_m0-specaug-headraw_s42_20261123_135156/checkpoints/best.pt` | `5f2cb4ac8c67c406` | 6.1 MB | 182 |

- 默认模型：`v5_fa2_lnrf`（登录后识别页默认选中）。
- 两个模型均在服务启动时加载（`load_all()`），实测 `loaded=true`、`device=cuda`。

## 4. 识别参数

| 项 | 值 | 来源 |
|---|---|---|
| 窗口长度 | 5.0 s | `model_config.WINDOW_SECONDS` |
| 窗口步长 | 2.5 s | `model_config.HOP_SECONDS` |
| 音频采样率 | 32000 Hz | 模型前端配置 `config_snapshot.yaml` |
| Log-Mel | n_fft=1024、win=1024、hop=320、n_mels=128、fmin=0、fmax=16000 | 同上 |
| 长音频处理 | 滑窗逐段识别，段内取 top-1，整段按概率平均 | `model_service.predict` |

## 5. 上传限制（配置值）

| 项 | 值 | 来源 |
|---|---|---|
| 允许格式 | wav / mp3 / flac / ogg / oga | `backend/config.py` + 格式补丁模块 |
| 单文件上限 | 20 MB | `MAX_UPLOAD_MB` |

## 6. 文档与截图

| 项 | 说明 |
|---|---|
| 截图来源 | 本机实际运行界面（后端 8000、前端 5173），Chrome 无头模式经 CDP 截取 |
| 截图数量 | 11 张 |
| 截图目录 | `outputs/software_copyright_manual/screenshots/` |
| 手册文件 | `MambaBird鸟类声音识别系统用户操作手册.docx` |
