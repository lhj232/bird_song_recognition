# 多模型系统结构设计

生成时间：2026-11-25 ｜ 设计稿，**本次不落地代码**

## 1. 目标

- 统一的音频上传入口；单模型推理 + 多模型并列推理；模型切换；
- 每个模型保留**自己的**特征提取流程；展示 Top-K、分数、耗时、参数量、大小、设备；
- 明确 GPU/CPU；不允许跨管线混用特征。

## 2. 分层设计

```
POST /api/recognition/predict
        │
        ├─ AudioLoader（解码/单声道/重采样 → 32 kHz float32）
        │
        ├─ ModelRegistry.get(name) → Adapter
        │        ├─ MambaAdapter   (logmel 内部前端, GPU)
        │        ├─ PerchMLPAdapter(ONNX→1536, CPU; MLP 头)
        │        └─ FusionAdapter  (ONNX + Mamba 128, 双分支)
        │
        └─ CompareOrchestrator（可选：对多个 adapter 并行/串行推理）
```

## 3. 统一 Adapter 接口

```python
class ModelAdapter(Protocol):
    name: str; display_name: str
    family: str          # mamba | perch | fusion
    device: str          # cuda / cpu / mixed
    n_params: int; size_mb: float
    def preprocess(self, wav: np.ndarray, sr: int) -> Any: ...
    def predict_window(self, x: Any) -> np.ndarray:   # (182,) softmax
    def info(self) -> dict: ...   # 参数/大小/设备/是否有测试成绩
```
> 关键：`preprocess` 由各 adapter 自己实现——Mamba 系返回波形（模型内部做 LogMel），
> Perch 系返回 ONNX 输入（32 kHz/160k），Fusion 返回 `(mamba_emb_128, perch_emb_1536)`。

## 4. 注册表扩展（建议）

在 `model_config.py` 的 `MODELS` 增字段：
```python
"fa2_randomcrop_b42": {
    "display_name": "FA2-RandomCrop B42（最终推荐）",
    "checkpoint": .../V5_FA2_RANDCROP_..._s42_.../best.pt,
    "build": "v5_fa2", "family": "mamba",
    "expected_sha256": "171038164da3b21e5a6d9667381856422bbf70827d2cd49fdbf027833e66b89b",
    "reported": {"test_f1_182": 0.4381, "eval_protocol": "5-window even"},
},
```

## 5. 结果 Schema（v2）

```json
{"model":"fa2_randomcrop_b42","display_name":"...","family":"mamba",
 "device":"cuda","n_params":507248,"size_mb":6.12,
 "inference_ms":12.3,"num_windows":3,
 "top5":[{"label":"...","confidence":0.42}],
 "windows":[{"index":0,"start":0.0,"end":5.0,"top5":[...]}],
 "warnings":[]}
```

## 6. 并行策略

| 场景 | 策略 |
|---|---|
| 单模型 | 直接调用 adapter |
| 多模型对比（≤4 个） | 串行（GPU 显存可控、实现简单）；Perch 编码器可缓存同一窗口的 embedding |
| 多模型对比（>4 个） | 不建议：维护成本与延迟线性上升 |

## 7. 缓存

- ONNX session 在进程内单例（首次加载 ~1 s，之后复用）；
- Perch embedding 对同一 (文件, 窗口) 可缓存，避免 Fusion 与 Perch-MLP 重复编码；
- 不给 FA2 缓存 LogMel（模型内部计算，改动会破坏与训练一致性）。
