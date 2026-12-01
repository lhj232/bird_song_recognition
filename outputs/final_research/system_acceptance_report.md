# MambaBird V1.0 系统功能验收报告

验收时间：2026-11-26 ｜ 方式：真实 HTTP 请求（测试端口 8010）+ 静态构建检查

## 1. 结论

**通过（附 1 项已修复问题）。** 五模型识别、多模型比较、连续窗口、历史权限、异常处理、长音频均正常；服务端推理与冻结实验协议**逐窗一致**（Top-1 23/23，整段概率差 ≤2.2e-5）。验收中发现服务端重采样实现与实验协议不一致（librosa/soxr vs polyphase），已修复并复验。

## 2. 测试环境

| 项 | 值 |
|---|---|
| 后端 | FastAPI + uvicorn（`backend.main:app`） |
| Python / torch / CUDA | 3.10.20 / 2.1.1+cu118 / 11.8 |
| onnxruntime | 1.23.2（CPUExecutionProvider） |
| 数据库 | PostgreSQL 18.4（`mambabird`） |
| 默认模型 | `v6_fa2_randomcrop`（B42） |
| 设备 | RTX 4060 Laptop；Mamba/头 CUDA，Perch ONNX CPU |

## 3. 测试结果

| # | 测试项 | 结果 | 证据 |
|---|---|---|---|
| T1 | 登录/注册 | ✅ | admin 200、普通用户 200（role=user/admin） |
| T2 | 模型列表 | ✅ | 5 个模型，全部 loaded，默认 B42 |
| T3 | MP3 单模型识别 | ✅ | 200，7 窗，Top-1 `labcro1`，67 ms |
| T4 | 格式支持 | ✅ | WAV / FLAC / MP3 / OGG 均 200 |
| T5 | 预处理（48 kHz→32 kHz） | ✅ | 60 s/48 kHz → 23 窗，`sample_rate=48000` |
| T6 | 五模型单模型 | ✅ | 5/5 成功，7 窗，182 维；设备 cuda / mix(onnx:cpu, head:cuda) |
| T7 | 多模型比较（2/3/5） | ✅ | 全部 200，窗口一致，普通用户不落库 |
| T8 | 与实验协议一致性 | ✅ | 整段概率最大差 6e-6–2.2e-5；**逐窗 Top-1 23/23 一致** |
| T9 | Fusion 分支 | ✅ | `mamba_sha256 = aabcbd0b…`（A42，非 B42） |
| T10 | 长音频（180 s） | ✅ | 200，71 窗（符合 5 s/2.5 s），579 ms |
| T11 | 确定性（B42 两次） | ✅ | 概率最大差 **0.0**（推理无随机裁剪） |
| T12 | 历史权限 | ✅ | 普通用户 40 条；管理员 100 条（管理员可见全部） |
| T13 | 异常处理 | ✅ | 非音频 400「不支持的音频格式」；未知模型 400「未知模型」 |
| T14 | 概率性质 | ✅ | 182 维、和 0.99998；softmax 为排序分数，未校准 |

## 4. 协议一致性核验（重点）

### 4.1 修复前发现

服务端使用 `librosa.resample`（soxr），而 V5/V6/V7 实验使用 `scipy.signal.resample_poly`。实测同一 48 kHz 录音、同一窗口：

| 处理 | 与冻结预测最大差 |
|---|---:|
| polyphase（实验协议） | **2.2e-4**（float16 舍入） |
| librosa/soxr | **0.305** |

→ 属实质性协议不一致，已修复。

### 4.2 修复内容

| 文件 | 修改 | 备份 SHA256 |
|---|---|---|
| `backend/services/adapters/audio.py` | `librosa.resample` → `resample_poly`（gcd 比） | `9c9ff8db…` |
| `backend/services/model_service.py` | 同上（legacy 路径） | `a21d7969…` |

备份位于 `outputs/final_research/backups_acceptance/`。

### 4.3 修复后复验

| 模型 | 整段概率最大差 | 逐窗 Top-1 一致 | 窗口起点 |
|---|---:|---|---|
| M0 | 1.1e-5 | 23/23 | 一致 |
| A42 | 6e-6 | 23/23 | 一致 |
| B42 | 1.9e-5 | 23/23 | 一致 |
| Perch-MLP | 6e-6 | 23/23 | 一致 |
| Fusion | 2.2e-5 | 23/23 | 一致 |

### 4.4 其他协议项

- **B42 推理确定性**：同一音频两次请求概率完全一致（max diff 0.0），确认推理不使用随机裁剪；
- **Perch 输入**：适配器直接以原始波形送 ONNX，不经过 LogMel（代码路径 + 设备 `mix(onnx:cpu, head:cuda)`）；
- **Fusion 分支**：A42 权重 SHA 与冻结清单一致；
- **连续结果**：60 s→23 窗、180 s→71 窗，五模型窗口起止完全一致；
- **Softmax 说明**：输出为 182 类 softmax，仅作排序分数，不是物种存在概率。

## 5. 用户界面（静态验证）

| 项 | 结果 |
|---|---|
| `npm run build` | ✅ 通过（26.6 s） |
| 路由 | 数据概览 / 声音识别 / 识别记录 / 鸟类科普 / 物种详情 / 管理页 / 登录 |
| 菜单 | 与路由一致（管理员额外设备、用户管理） |
| 真实浏览器渲染 | ❌ **未做**（无浏览器自动化环境），仅构建与路由静态检查 |

> 注：`/about` 页面已在阶段 4b 按用户要求删除，V1.0 无「关于系统」入口。

## 6. 已知问题

| # | 问题 | 影响 | 状态 |
|---|---|---|---|
| 1 | 未做浏览器交互验证 | 视觉效果未知 | 待人工验收 |
| 2 | 数据库默认口令与 `database.py` 默认值不符 | 需设置 `DATABASE_URL` | 部署说明中标注 |
| 3 | 前端无「关于系统」页 | 无 | 按需求删除 |
| 4 | 事件级检测未接入 Web | 不在 V1.0 范围 | 见功能边界文档 |

## 7. 验收产物

`acceptance_results.json`、`acceptance_protocol_check.json`、`uvicorn_acceptance.log`、本报告、`V1.0_feature_scope.md`。
