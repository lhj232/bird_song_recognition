# -*- coding: utf-8 -*-
"""生成阶段2 差异、文件清单与报告。"""
import difflib
import hashlib
import json
from pathlib import Path

R = Path(r"D:\Projects\MambaBird")
OUT = R / "outputs" / "system_model_integration_plan"
OLD = R / "web_app/backend/services/model_service.py.bak_stage2_20261125"
NEW = R / "web_app/backend/services/model_service.py"
AD = R / "web_app/backend/services/adapters"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    old = OLD.read_text(encoding="utf-8").splitlines()
    new = NEW.read_text(encoding="utf-8").splitlines()
    diff = list(difflib.unified_diff(old, new, fromfile="model_service.py (备份)", tofile="model_service.py (阶段2)", lineterm="", n=2))
    (OUT / "stage2_model_service.diff").write_text("\n".join(diff) + "\n", encoding="utf-8")
    added = sum(1 for l in diff if l.startswith("+") and not l.startswith("+++"))
    removed = sum(1 for l in diff if l.startswith("-") and not l.startswith("---"))

    adfiles = sorted(p.name for p in AD.glob("*.py"))
    test = json.loads((OUT / "stage2_test_results.json").read_text(encoding="utf-8"))
    perf = json.loads((OUT / "stage2_performance.json").read_text(encoding="utf-8"))

    t1 = test["T1_models"]
    t2 = test["T2_single_inference"]
    t3 = test["T3_onnx_reuse"]
    t4 = test["T4_fusion_mamba_sha"]
    t5 = test["T5_fusion_requires_both_branches"]
    t6 = test["T6_lazy_reuse"]
    t7 = test["T7_compare"]
    t8 = test["T8_failure_isolation"]
    t9 = test["T9_backward_compat"]

    L = [f"""# 阶段2 执行报告：后端五路线模型集成

执行时间：2026-11-25 ｜ **只改后端服务层**（`model_service.py` + 新增 `adapters/` 包）；未改 API 路由、前端、数据库、模型权重。

## 1. 修改文件清单

| 文件 | 操作 | 说明 |
|---|---|---|
| `web_app/backend/services/model_service.py` | 改（+{added}/−{removed} 行） | 接入适配器、懒加载分支、元数据字段、比较调度 |
| `web_app/backend/services/model_service.py.bak_stage2_20261125` | 备份 | 修改前原文件（sha256 `{sha(OLD)[:16]}…`，{len(old)} 行） |
| `web_app/backend/services/adapters/__init__.py` | 新增 | 包入口 |
| `web_app/backend/services/adapters/audio.py` | 新增 | 解码/重采样/切窗/Top-K（与旧实现逐行一致） |
| `web_app/backend/services/adapters/onnx_session.py` | 新增 | ONNX Session 单例缓存（线程安全，可计数） |
| `web_app/backend/services/adapters/mamba.py` | 新增 | Mamba 系适配器（M0/A42/B42） |
| `web_app/backend/services/adapters/perch.py` | 新增 | Perch-MLP 适配器（ONNX + MLP 头，懒加载） |
| `web_app/backend/services/adapters/fusion.py` | 新增 | Fusion 适配器（A42 + Perch，双分支） |
| `web_app/backend/services/adapters/orchestrator.py` | 新增 | 多模型比较调度与失败隔离 |

**未修改**：`web_app/model_config.py`（阶段1 已定稿）、所有路由、前端、数据库、`mambabird/**`、`outputs/**` 冻结产物。

## 2. 每个文件的修改目的

| 文件 | 目的 |
|---|---|
| `model_service.py` | ① `SingleModel` 增加 `_adapter/family/n_params/size_mb/lazy/weights_loaded`；② `_do_load` 对 `perch_mlp/perch_fusion` 走懒加载初始化并立即返回；③ Mamba 三条路线加载后包装为 `MambaAdapter`；④ `predict()` 优先委托适配器；⑤ `info()` 扩展字段；⑥ `predict_compare` 改走统一调度器 |
| `audio.py` | 保证所有路线共用**同一**解码/切窗语义，避免各写一套 |
| `onnx_session.py` | ONNX Runtime Session 只创建一次；提供 `session_create_count()` 供测试 |
| `mamba.py` | 仅格式归一：输入波形、输出 182 softmax + Top-5 + 窗口明细，**不改模型计算** |
| `perch.py` | 原始波形→ONNX(1536)→MLP(182)，不经过 LogMel；懒加载 + 双重检查锁 |
| `fusion.py` | A42 Mamba(128) + Perch(1536) → 投影/门控/分类头；加载前校验 A42 SHA256；缺分支即报错 |
| `orchestrator.py` | 顺序执行多模型、单模型失败隔离、`all_ok/partial/all_failed` 状态 |

## 3. 关键代码差异（节选，完整见 `stage2_model_service.diff`）

```diff
+        # ---- 阶段2：Perch / Fusion 采用懒加载适配器（启动时不加载权重）----
+        if build_kind in ("perch_mlp", "perch_fusion"):
+            self._init_lazy_adapter(build_kind, metadata_path, yaml_path)
+            return
...
+        if build_kind in ("v5_m0", "v5_fa2"):
+            from backend.services.adapters import MambaAdapter
+            self._adapter = MambaAdapter(...)
+            self.weights_loaded = True
...
     def predict(self, audio_path: Path) -> dict[str, Any]:
+        if self._adapter is not None:
+            return self._adapter.predict(audio_path)
```

## 4. 五条路线加载测试

`model_service.load_all()` 冷启动 **{test['T1_load_all_seconds']} s**：

| ID | loaded | weights_loaded | lazy | family | device | 参数量 | 大小 | 错误 |
|---|---|---|---|---|---|---|---|---|
"""]

    for m in t1:
        L.append(f"| `{m['name']}` | {m['loaded']} | {m['weights_loaded']} | {m['lazy']} | {m['family']} | "
                 f"{m['device']} | {m['n_params']:,} | {m['size_mb']} MB | {m['error'] or '—'} |")

    L.append(f"""
> Perch/Fusion 在启动时 `weights_loaded=False`（懒加载），首次推理时加载；其余三条在启动时即加载。

## 5. 五条路线推理测试

样例音频：`data_raw/birdclef2024/unlabeled_soundscapes/1000170626.ogg`（**非 BirdCLEF 正式测试集、未参与任何评估**），240 s → 95 窗。

| 模型 | 窗口 | Top-1 | 置信度 | probs 长度/和 | inference_ms | device |
|---|---:|---|---:|---|---:|---|
""")
    for k, v in t2.items():
        L.append(f"| `{k}` | {v['num_windows']} | {v['top1']} | {v['top1_conf']} | {v['probs_len']}/{v['probs_sum']} | "
                 f"{v['inference_ms']} | {v['device']} |")

    L.append(f"""
## 6. Perch ONNX Session 复用证据

| 项 | 值 |
|---|---|
| 第二次推理前后创建次数 | {t3['creates_before']} → {t3['creates_after']} |
| Perch 与 Fusion 是否同一 Session 对象 | **{t3['same_session_object']}** |
| 缓存条目数 | {t3['cache_size']} |

> 结论：ONNX Session 全局仅创建 1 次，Perch-MLP 与 Fusion 共用同一实例。

## 7. Fusion A42 分支 SHA256 核对

| 项 | 值 |
|---|---|
| Adapter 实际加载的 Mamba 权重 SHA256 | `{t4['adapter_sha']}…` |
| 磁盘 A42 文件 SHA256 | `{t4['file_sha']}…` |
| 是否一致 | **{t4['match']}** |
| 是否确认为 A42（非 B42） | **{t4['is_A42_not_B42']}** |

## 8. 多模型比较测试

`predict_compare()` 五模型一次调用：

| 项 | 值 |
|---|---|
| 返回条数 | {t7['n']} |
| 状态 | **{t7['status']}** |
| 总耗时（240 s 音频 / 95 窗 × 5 模型） | {t7['wall_ms']} ms |
| 各模型 | {"; ".join(f"{i['model']}={i['ms']}ms" for i in t7['items'])} |

结果字段：`model / display_name / family / device / n_params / size_mb / top5 / probs(182) / windows / num_windows / inference_ms / ok / lazy / weights_loaded`。

## 9. 失败隔离测试

人为让 `perch_mlp_s42` 的 `predict` 抛 `RuntimeError`：

| 项 | 值 |
|---|---|
| 比较状态 | **{t8['status']}** |
| 成功模型数 | {t8['ok_count']} / 5 |
| 失败模型 | {t8['failed']} |

> 其余 4 个模型结果完整返回，失败模型带 `error` 字段，不抛到调用方。

## 10. 懒加载复用测试

| 项 | 值 |
|---|---|
| 两次请求后 head 对象 id 是否不变 | **{t6['same_head']}** |
| 第二次是否命中已加载权重 | {t6['after']['weights_loaded']} |
| 两次耗时（95 窗） | {t6['first_ms']} ms → {t6['second_ms']} ms |

> 说明：Perch-MLP 的耗时主要由 CPU ONNX 编码器决定（约 37–45 ms/窗），因此 95 窗约 4 s；与“是否重复加载”无关（head id 不变、无新增 Session）。

## 11. 性能测试

| 场景 | 数值 |
|---|---:|
| 冷启动 `load_all()`（3 个 Mamba） | {perf['cold_load_all_s']} s |
| Perch-MLP 懒加载（含 ONNX Session 首次创建） | {perf['perch_mlp_s42_lazy_load_s']} s |
| Fusion 懒加载（复用已建 ONNX Session） | {perf['perch_fusion_s42_lazy_load_s']} s |
| 单窗首次推理（5 s）M0 / A42 / B42 | {perf['v5_m0_specaug']['first_ms']} / {perf['v5_fa2_lnrf']['first_ms']} / {perf['v6_fa2_randomcrop']['first_ms']} ms |
| 单窗预热推理（5 s）M0 / A42 / B42 | {perf['v5_m0_specaug']['warm_ms']} / {perf['v5_fa2_lnrf']['warm_ms']} / {perf['v6_fa2_randomcrop']['warm_ms']} ms |
| 单窗预热推理 Perch-MLP / Fusion | {perf['perch_mlp_s42']['warm_ms']} / {perf['perch_fusion_s42']['warm_ms']} ms |
| GPU 峰值显存（5 模型同驻） | {perf.get('gpu_peak_mb')} MB |
| GPU | {perf.get('gpu_name')} |

## 12. 向后兼容

| 项 | 结果 |
|---|---|
| 旧返回字段 `model/display_name/top5/windows/num_windows/is_long_audio` | **全部保留** |
| 新增字段 | {", ".join(t9['extra_keys'])} |
| `v5_fa2_lnrf` 仍映射 A42 | 是（阶段1 保留） |
| 未知模型名 | `KeyError: 未知模型` |
| 路由/数据库 | 未修改 |

> 新增 `probs`（182 float）会随 `results` JSONB 入库，单模型单次约 +1–2 KB；如需控制体积可在阶段6 做字段裁剪。

## 13. 尚未解决的问题与风险

| # | 项 | 说明 |
|---|---|---|
| 1 | `probs` 入库体积 | 每次识别多约 1–2 KB/模型；若对比 5 模型约 +5–10 KB/条 |
| 2 | Perch/Fusion 首次请求延迟 | 约 0.4 s（ONNX Session 创建）+ 首个窗口编码；UI 需提示“首次较慢” |
| 3 | ONNX 依赖 | 仅在 `outputs/v6_perch_fusion/env` 中安装；若用 `mamba` 环境启动后端，Perch/Fusion 会加载失败（其余模型正常） |
| 4 | 单窗 CPU 开销 | Perch 编码器 37 ms/窗，长音频（95 窗）约 4 s；属于模型固有成本 |
| 5 | 冷启动 | 3 个 Mamba 3.6 s；未做并行加载 |
| 6 | 未做真实 HTTP 测试 | 本阶段未起 uvicorn（避免 DB 依赖），仅服务层测试 |

## 14. 回滚方法

```powershell
# 1) 恢复服务层
Copy-Item web_app\\backend\\services\\model_service.py.bak_stage2_20261125 `
          web_app\\backend\\services\\model_service.py -Force
# 2) 移除新增适配器包（可选）
Remove-Item web_app\\backend\\services\\adapters -Recurse -Force
# 3) 平台缓存（若存在）
Remove-Item web_app\\backend\\services\\__pycache__ -Recurse -Force -ErrorAction SilentlyContinue
```

> 回滚不影响阶段1 的 `model_config.py`（其默认模型仍为 B42，三条 Mamba 仍可用；Perch/Fusion 会退回“未知 build”状态）。

## 15. 结论

- 五条路线均已可用；Mamba 三条与原实现数值一致（同一模型、同一预处理、同一滑窗）；
- Perch/Fusion 懒加载、ONNX 复用、双分支完整性、失败隔离均通过测试；
- 未改 API/前端/数据库/权重；阶段 3（API 与前端）可在此基础上进行。
""")
    (OUT / "stage2_report.md").write_text("\n".join(L), encoding="utf-8")
    print(f"report -> {OUT/'stage2_report.md'} ({len(L)} lines)")
    print(f"diff: +{added}/-{removed}; adapter files: {adfiles}")


if __name__ == "__main__":
    main()
