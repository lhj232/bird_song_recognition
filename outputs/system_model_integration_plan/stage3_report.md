# 阶段3 执行报告：API 与前端合并整合

执行时间：2026-11-25 ｜ 范围：后端 API 扩展 + 前端 4 个新页面 + 联调

---

## 1. 修改文件清单

### 1.1 后端

| 文件 | 操作 | 说明 |
|---|---|---|
| `web_app/backend/routers/recognition.py` | 改（**+79 / −34**） | Top-20 入库、比较结果权限、`models` 子集参数、`saved` 字段 |
| `web_app/backend/routers/system.py` | 改（约 +14） | `/api/system/models` 增 `default_model/n_models/n_loaded/system_protocol` |
| `web_app/backend/routers/models_meta.py` | **新增** | `/api/models/metadata` |
| `web_app/backend/routers/wabad.py` | **新增** | `/api/wabad/summary`（只读） |
| `web_app/backend/data/wabad_v2.json` | **新增**（12.6 KB） | 由冻结 v2 审计产物生成的静态数据 |
| `web_app/backend/data/build_wabad_v2.py` | **新增** | 生成上述 JSON 的脚本（可重跑校验） |

### 1.2 前端

| 文件 | 操作 | 说明 |
|---|---|---|
| `web_app/frontend/src/api/index.ts` | 改 | 新增 `modelsMetadata`/`wabadSummary` 端点、`predict` 支持模型子集与 `save_result`、扩展类型 |
| `web_app/frontend/src/views/Recognize.vue` | 改 | 按系列分组下拉、对比表增列（系列/参数量/设备/耗时）、协议提示 |
| `web_app/frontend/src/views/CompareView.vue` | **新增** | 多模型比较页 |
| `web_app/frontend/src/views/ModelIntro.vue` | **新增** | 模型介绍页 |
| `web_app/frontend/src/views/ExternalValidation.vue` | **新增** | WABAD 外部验证页 |
| `web_app/frontend/src/views/About.vue` | **新增** | 关于页 |
| `web_app/frontend/src/routers/index.ts` | 改 | 注册 4 条路由 |
| `web_app/frontend/src/layouts/MainLayout.vue` | 改 | 4 个菜单项 + 4 个图标导入 |
| `web_app/frontend/src/views/Overview.vue` | 改（**最小类型修复**） | 补 `Microphone` 图标导入、pie `graphic` 局部放宽类型 |
| `web_app/frontend/src/api/index.ts`（类型） | 改 | `Top5Item` 增 `display_name?`（修复既有 ResultPanel 类型错误） |

> `Overview.vue` 与 `ResultPanel.vue` 的 3 个 TS 错误是**本阶段之前就存在**的（文件 mtime 分别为 11-06、11-14，未被本阶段改动逻辑），仅做类型级最小修复以恢复 `npm run build`。

## 2. 备份清单

| 文件 | 备份 | 时间 |
|---|---|---|
| `recognition.py` | `recognition.py.bak_stage3_20261125` | 修改前 ✅ |
| 其余 13 个被改/新增文件 | `outputs/system_model_integration_plan/backups_stage3/`（**修改后快照**） | 阶段结束时 ⚠ |

> **流程说明（如实记录）**：本阶段仅对 `recognition.py` 在修改前做了备份；前端与 `system.py` 为先在原文件上编辑、后补快照。由于项目无 git，这些文件**无法用备份回滚到阶段 3 之前**，回滚需按 §9 的逐项反向修改。建议后续所有阶段严格执行"先备份再改"。

## 3. 环境安装与版本核对

| 项 | 值 |
|---|---|
| Python（`mamba`） | 3.10.20 |
| onnxruntime | **1.23.2**（用户已安装，本阶段复核可用） |
| numpy | 1.26.4（未变） |
| torch | 2.1.1+cu118（未变） |
| CUDA 可用 | True |
| 数据库 | PostgreSQL 18.4，`mambabird` 库 |

> **环境问题（已定位，未擅自修改）**：`backend/database.py` 默认 DSN 为 `postgres:postgres`，而本机实际口令为 `123456`，导致首次启动 `Application startup failed`。联调时通过**环境变量** `DATABASE_URL=postgresql+asyncpg://postgres:123456@localhost:5432/mambabird` 启动，未改代码、未改数据库。**建议正式部署时写入 `.env` 或启动脚本**。

## 4. API 测试命令与真实响应

启动命令：

```powershell
$env:DATABASE_URL='postgresql+asyncpg://postgres:123456@localhost:5432/mambabird'
cd D:\Projects\MambaBird\web_app
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8010
```

### 4.1 模型接口

| 测试 | 结果 |
|---|---|
| `GET /api/system/models` | 200；**5 个模型**，`default_model=v6_fa2_randomcrop`；含 `family/n_params/size_mb/lazy/weights_loaded`；`system_protocol={window:5.0, hop:2.5}` |
| `GET /api/models/metadata` | 200；5 条元数据；含"不是本系统实时识别准确率"提示 |
| `GET /api/wabad/summary` | 200；v2、1,548 窗、3 站点、33 组配对、严格 815 / OR 955、6 条 caveat |

### 4.2 识别与比较

| 测试 | 命令要点 | 真实结果 |
|---|---|---|
| 单模型（普通用户，B42） | `model_name=v6_fa2_randomcrop` | 200，`saved=true`，`record_id=44`，Top-1 `labcro1`，465 ms |
| 全量比较（普通用户） | `compare_all=true` | 200，`saved=false`，`record_id=null`，5/5 成功，`probs` 182 维，1,309 ms |
| 全量比较（管理员） | 同上 + admin token | 200，`saved=true`，`record_id=45` |
| 子集比较（普通用户，3 模型） | `models=v5_m0_specaug,v5_fa2_lnrf,v6_fa2_randomcrop` | 200，`saved=false`，3/3 成功，519 ms |
| 子集比较（管理员，2 模型） | `models=perch_mlp_s42,perch_fusion_s42` | 200，`saved=true`，`record_id=46` |
| 未知模型 | `models=not_a_model` | **400**，`未知模型:not_a_model` |
| 管理员不保存 | `compare_all=true&save_result=false` | 200，`saved=false` |

### 4.3 数据库持久化（Top-20）

`GET /api/recognition/45` 与 `/46` 返回的 `results[*]`：

| 检查 | 结果 |
|---|---|
| `probs_top20` 长度 | **20** |
| 是否存在完整 `probs`（182） | **否** |
| `top5` 是否保留 | 是（由 Top-20 派生，兼容旧页面） |

### 4.4 历史记录

`GET /api/recognition/history?page=1&page_size=5` → 200，正常返回（普通用户只看自己）。

## 5. 前端页面测试结果

| 项 | 结果 |
|---|---|
| `npm run build`（`vue-tsc --noEmit && vite build`） | ✅ 通过，23.66 s |
| 新页面产物 | `CompareView` 4.2 KB、`ModelIntro` 3.4 KB、`ExternalValidation` 5.1 KB、`About` 3.3 KB（+各自 CSS） |
| 预览服务（`vite preview --port 4173`） | ✅ `/`、`/compare`、`/models`、`/external-validation`、`/about`、`/recognize`、`/history` 均 HTTP 200 |
| 资源可达性 | 入口 JS/CSS、4 个新页面 chunk 全部 HTTP 200 |
| 浏览器控制台 | ⚠ **未做真实浏览器渲染验证**（无浏览器自动化环境）；已通过类型检查 + 构建 + 产物可达性间接验证 |

**页面功能映射**

| 路由 | 内容 |
|---|---|
| `/recognize` | 模型按「自研 Mamba / 迁移学习 / 融合」分组；对比表新增 系列·参数量·设备·耗时；含协议提示 |
| `/compare` | 勾选模型（默认 3 个）→ 上传 → 并列比较；显示 family/device/params/size/Top-1/耗时；失败项显示错误 |
| `/models` | 5 张模型卡（参数、SHA 前 16 位、输入、测试指标）+ 协议警告 + B43/B44 说明 |
| `/external-validation` | 3 站点卡片 + 33 组配对（可筛选站点，含 percentile/BCa 双区间）+ 6 条口径限制 |
| `/about` | 项目介绍、指标口径、数据来源、权限说明 |

## 6. 权限测试结果

| 场景 | 期望 | 实际 |
|---|---|---|
| 普通用户 `stage3_tester`（`/api/auth/register` 注册，role=user） | 可识别、可比较、比较不落库 | ✅ 单模型 `saved=true`；比较 `saved=false, record_id=null` |
| 管理员 `admin`（`/api/auth/login`） | 可保存比较 | ✅ `saved=true, record_id=45/46` |
| 管理员主动不保存 | 不落库 | ✅ `save_result=false → saved=false` |
| 权限校验位置 | 后端真实身份 | ✅ 依据 JWT 中 `current_user.role`，非前端隐藏 |
| 未登录 | 401 | 既有 `HTTPBearer` 依赖（未改） |

## 7. WABAD 数据一致性

| 检查 | 结果 |
|---|---|
| 站点 | DONG / PITI / POZO ✅ |
| 窗口/录音/物种 | 1,548 / 129 / 30 ✅ |
| 严格 / OR 正样本 | 815 / 955 ✅ |
| B42 cmAP（DONG/PITI/POZO） | 0.1588 / 0.3279 / 0.1303，与冻结 CSV **完全一致** |
| 配对比较全量比对 | **33 / 33 一致，0 mismatch** |
| percentile + BCa | 均有返回 ✅ |
| POZO 低支持度提示 | 页面显示"仅 1 个物种 ≥5 正样本" ✅ |
| 是否重新推理 | **否**，仅读取静态 JSON |

## 8. 尚未解决的问题

| # | 问题 | 影响 | 建议 |
|---|---|---|---|
| 1 | 默认数据库口令与 `database.py` 默认值不符 | 直接 `uvicorn` 启动会失败 | 写入 `.env`/启动脚本（需批准） |
| 2 | 前端无真实浏览器渲染验证 | 无法确认视觉/控制台 | 下一阶段人工打开验证 |
| 3 | `probs` 仍在 API 响应中（182 维） | 单次响应增大 | 前端已不展示全量；如需可加 `include_probs=false` |
| 4 | 比较结果由 `results` JSONB 存储 Top-20 | 与旧记录（全量）格式不同 | 读取端兼容（`probs_top20` 可选） |
| 5 | `stage3_tester` 测试账号留在数据库 | 无害 | 可保留或由管理员删除 |
| 6 | 前端旧文件的 3 处类型错误由本阶段修复 | 属于范围外的小改 | 已在 §1 说明 |

## 9. 回滚方法

```powershell
# 1) 后端识别路由（有修改前备份）
Copy-Item web_app\backend\routers\recognition.py.bak_stage3_20261125 `
          web_app\backend\routers\recognition.py -Force

# 2) 删除本阶段新增的后端文件
Remove-Item web_app\backend\routers\models_meta.py, web_app\backend\routers\wabad.py -Force
Remove-Item web_app\backend\data\wabad_v2.json, web_app\backend\data\build_wabad_v2.py -Force

# 3) 撤销 system.py 的 /models 扩展（删除 "阶段3" 注释起的 4 行 + import 中的 _model_cfg）
#    参照 outputs/system_model_integration_plan/backups_stage3/ 中快照对比编辑

# 4) 删除 4 个新页面并撤销路由/菜单/api 修改
Remove-Item web_app\frontend\src\views\CompareView.vue, web_app\frontend\src\views\ModelIntro.vue,
            web_app\frontend\src\views\ExternalValidation.vue, web_app\frontend\src\views\About.vue -Force
# routers/index.ts、MainLayout.vue、api/index.ts、Recognize.vue、Overview.vue：
#   按 backups_stage3/ 快照人工反向编辑（无阶段前原文件）

# 5) 重建前端
cd web_app\frontend; npm run build
```

> 数据库未做任何结构变更；回滚不需要动数据库。

## 10. 结论

- 五条路线均可通过真实 HTTP 请求使用；默认模型 B42；A42 历史 ID 兼容；
- 比较结果权限由后端强制执行（普通用户不落库、管理员可保存）；
- 全量概率仅 API 返回，数据库只存 Top-20；
- WABAD 页面数据与冻结 v2 **逐项一致**，无推理、无重算；
- 前端构建通过，4 个新页面产物可达；真实浏览器渲染仍需人工验证。
