# MambaBird 研究审计报告（只读）

- 脚本版本: 1.0.0
- 生成时间: 2026-11-21T18:29:26（耗时 23.1s）
- 项目根: `D:\Projects\MambaBird`；报告目录: `D:\Projects\MambaBird\outputs\research_audit_20261121_182902`
- 运行参数: `{'project_root': None, 'out_root': None, 'csv': None, 'cache_dir': None, 'only': None, 'no_hash': False, 'skip_source_snapshot': False, 'skip_gpu': False, 'skip_knn': False, 'knn_queries': 8000, 'duration_sample': 300, 'logmel_samples': 64, 'seed': 0}`
- 状态含义: PASS=已验证无问题；FAIL=已验证存在问题；WARN=存在风险/机制成立但影响未证；UNKNOWN=无法验证；ERROR=检查本身出错；INFO=信息性
- **本报告中的任何数值均来自你本地环境的实际运行输出；脚本未训练模型，随机输入的数值不代表性能。**

## 0. 总览

### 0.1 P1–P8 判定（取各子结论中最严重者；各子结论见右栏）
| P | 问题 | 综合状态 | 子结论 |
|---|---|---|---|
| P1 | input_proj 惰性初始化 / 是否在优化器内 | WARN | [C05:PASS] 静态：input_proj 未在 forward 内惰性创建 ‖ [C06:PASS] 构造时 input_proj 已登记 ‖ [C07:WARN] V2 优化器登记 48，forward 前参数数 50，无法直接判定（形状吻合=False） |
| P2 | V2→V4 权重加载的 missing / unexpected 键 | FAIL | [C07:FAIL] 仿真复现不完整加载：missing=0, unexpected=2；unexpected 键名: ['_input_proj.weight', '_input_proj.bias']（完整列表见报告） |
| P3 | 全部参数是否受优化器管理（梯度 / 参数变化） | WARN | [C06:PASS] 所有参数在优化器内 ‖ [C13:WARN] 训练代码/脚本中未发现 dummy/warmup 预热前向，优化器极可能先于 input_proj 创建（静态推断） |
| P4 | 拓扑缓存编码器随机初始化一致性 / 同一特征空间 | WARN | [C09:WARN] 启发式发现某早期块的均值方向偏离大块（可能来自不同编码器随机初始化，需重算确认） |
| P5 | 拓扑缓存 ↔ 音频 filename 映射 | FAIL | [C09:FAIL] 映射结构或与 CSV 的 filename 对照存在缺口（详见表格） ‖ [C09:UNKNOWN] “某 filename 对应的行内容确实是该文件的拓扑向量”无法只读验证，需重算抽样（阶段 1b） ‖ [C10:PASS] get_batch 含 raise（静态） |
| P6 | 拓扑缓存音频片段 ↔ 训练裁剪方式一致性 | WARN | [C10:WARN] 取值不同：cache=False, dataset=random_crop，需人工判断 |
| P7 | 拓扑特征是否携带鸟种类别信息（而非录音质量/噪声） | UNKNOWN | [C11:UNKNOWN] kNN 门槛通过且代理 R² 未超阈值；但“同录音不同裁剪相似度”部分尚未测，无法宣告通过 D0 |
| P8 | LogMel 是否需要逐频带标准化 | WARN | [C12:WARN] 频带间均值极差≈全局标准差的 3.35 倍，输入未标准化且量级较大，值得做对照实验（尚未实验） |

### 0.2 各检查项状态
| ID | 检查 | 状态 | 摘要 | 耗时(s) |
|---|---|---|---|---|
| C01 | 运行环境 / GPU / mamba_ssm | PASS | 环境与声明一致 | 5.8 |
| C02 | 项目目录与关键文件 | PASS | 关键文件齐全 | 0.0 |
| C03 | 受保护产物清单与哈希 | INFO | 已生成清单（224 个文件）protected_artifacts_manifest.csv | 5.7 |
| C04 | 源码与实验文本快照（复制到报告目录） | INFO | 源码 97 个、实验文本 15 个已快照 | 0.2 |
| C05 | AudioMamba 静态结构（input_proj） | PASS | 未发现 forward 内惰性创建 input_proj | 0.0 |
| C06 | AudioMamba 动态检查：Shape / 优化器 / 梯度 / 显存 | PASS | 所有参数均在优化器内（本构造方式下） | 0.5 |
| C07 | Checkpoint 结构、优化器内容、V2→V4 加载仿真 | FAIL | P1:WARN; P2:FAIL | 0.2 |
| C08 | 数据集与类别分布 | PASS | 24459 行, 182 类, 重建划分 19567/2445/2447, 缺失音频 0 | 2.1 |
| C09 | 拓扑缓存完整性与 filename 映射 | WARN | N=24459, 映射结构完整=True, 与CSV一致=False, 全零行=11, NaN/Inf=0/0, 有效秩≈2.8 | 0.2 |
| C10 | 拓扑/裁剪/映射 静态代码检查 | WARN | P6:WARN; P5:PASS | 1.2 |
| C11 | 拓扑特征类别信息诊断（kNN / 噪声代理） | UNKNOWN | kNN 门槛通过且代理 R² 未超阈值；但“同录音不同裁剪相似度”部分尚未测，无法宣告通过 D0 | 4.6 |
| C12 | LogMel 统计（P8 前置） | WARN | 频带间均值极差≈全局标准差的 3.35 倍，输入未标准化且量级较大，值得做对照实验（尚未实验） | 2.3 |
| C13 | 配置与训练代码关键参数 | INFO | 解析 28 个配置；训练代码关键语句已列出 | 0.1 |

### 0.3 仍为 UNKNOWN / ERROR 的事项
- P7 拓扑特征是否携带鸟种类别信息（而非录音质量/噪声）: UNKNOWN（见 0.1 子结论）

## C01 运行环境 / GPU / mamba_ssm
**状态: PASS** — 环境与声明一致

本节只做 import / 版本读取 / 极小 CUDA 前向冒烟测试；未安装或升级任何包。
| 期望（用户声明） | 实际 | 判定 |
|---|---|---|
| Python 3.10 | 3.10 | 符合 |
| PyTorch 2.1.1+cu118 | 2.1.1+cu118 | 符合 |
| RTX 4060 8GB | NVIDIA GeForce RTX 4060 Laptop GPU / 8.0 GB | 符合 |
| mamba_ssm 可 import 且 CUDA 前向正常 | {"find_spec": "D:\\python_soft\\miniconda\\envs\\mamba\\lib\\site-packages\\mamba_ssm\\__init__.py", "Mamba_class": "mamba_ssm.modules.mamba_simple.Mamba", "smoke_forward_out_shape": [2, 501, 128], "smoke_forward_finite": true} | 符合 |

```json
{
  "python": "3.10.20 | packaged by Anaconda, Inc. | (main, Jun 11 2026, 15:13:20) [MSC v.1942 64 bit (AMD64)]",
  "executable": "D:\\python_soft\\miniconda\\envs\\mamba\\python.exe",
  "platform": "Windows-10-10.0.26340-SP0",
  "hostname": "CHINAMI-90H41PV",
  "conda_env": "mamba",
  "torch": "2.1.1+cu118",
  "torch_cuda": "11.8",
  "cuda_available": true,
  "cudnn": 8700,
  "torch_default_cpu_seed(initial_seed)": 60124948490300,
  "gpu_name": "NVIDIA GeForce RTX 4060 Laptop GPU",
  "gpu_total_mem_GB": 8.0,
  "gpu_capability": "8.9",
  "gpu_free_mem_GB_now": 6.93,
  "packages(importlib.metadata)": {
    "numpy": "1.26.4",
    "pandas": "2.3.3",
    "scipy": "1.15.3",
    "scikit-learn": "1.7.2",
    "PyYAML": "6.0.3",
    "torchaudio": "2.1.1+cu118",
    "soundfile": "0.12.1",
    "librosa": "0.10.2.post1",
    "ripser": "0.6.15",
    "persim": "0.3.8",
    "tensorboard": "2.20.0",
    "einops": "0.8.2",
    "triton": "2.0.0",
    "tqdm": "4.68.3",
    "causal_conv1d": "1.1.1",
    "causal-conv1d": "1.1.1",
    "mamba_ssm": "1.1.3",
    "mamba-ssm": "1.1.3"
  },
  "mamba_ssm": {
    "find_spec": "D:\\python_soft\\miniconda\\envs\\mamba\\lib\\site-packages\\mamba_ssm\\__init__.py",
    "__version__": "1.1.3",
    "Mamba_class": "mamba_ssm.modules.mamba_simple.Mamba",
    "find_spec(selective_scan_cuda)": true,
    "find_spec(causal_conv1d_cuda)": true,
    "smoke_forward_out_shape": [
      2,
      501,
      128
    ],
    "smoke_forward_finite": true
  }
}
```

## C02 项目目录与关键文件
**状态: PASS** — 关键文件齐全

| 级别 | 名称 | 路径 | 状态 | 字节数 |
|---|---|---|---|---|
| 关键 | 项目根 | D:\Projects\MambaBird | 存在 |  |
| 关键 | mambabird 包 | D:\Projects\MambaBird\mambabird | 存在 |  |
| 关键 | audio_mamba.py | D:\Projects\MambaBird\mambabird\backbone\mamba\audio_mamba.py | 存在 | 3037 |
| 关键 | train_metadata.csv | D:\Projects\MambaBird\data_raw\birdclef2024\train_metadata.csv | 存在 | 5132829 |
| 关键 | train_audio 目录 | D:\Projects\MambaBird\data_raw\birdclef2024\train_audio | 存在 |  |
| 关键 | 拓扑缓存 embeddings.npy | D:\Projects\MambaBird\outputs\topology_cache\embeddings.npy | 存在 | 12523136 |
| 关键 | 拓扑缓存 filename_to_idx.json | D:\Projects\MambaBird\outputs\topology_cache\filename_to_idx.json | 存在 | 736600 |
| 关键 | experiments 目录 | D:\Projects\MambaBird\experiments | 存在 |  |
| 关键 | configs 目录 | D:\Projects\MambaBird\configs | 存在 |  |
| 可选 | topology_fusion.py | D:\Projects\MambaBird\mambabird\models\topology_fusion.py | 存在 | 11359 |
| 可选 | base_trainer.py | D:\Projects\MambaBird\mambabird\trainer\base_trainer.py | 存在 | 18576 |
| 可选 | topology_fusion_trainer.py | D:\Projects\MambaBird\mambabird\trainer\topology_fusion_trainer.py | 存在 | 9196 |
| 可选 | birdclef_dataset.py | D:\Projects\MambaBird\mambabird\data\datasets\birdclef_dataset.py | 存在 | 8529 |
| 可选 | dataloader_builder.py | D:\Projects\MambaBird\mambabird\data\dataloader_builder.py | 存在 | 4488 |
| 可选 | topology_cache.py | D:\Projects\MambaBird\mambabird\data\topology_cache.py | 存在 | 13014 |
| 可选 | audio_cleaning.py | D:\Projects\MambaBird\mambabird\data\preprocessing\audio_cleaning.py | 存在 | 2619 |
| 可选 | cache_topology_features.py | D:\Projects\MambaBird\scripts\cache_topology_features.py | 存在 | 14397 |
| 可选 | logmel_frontend.py | D:\Projects\MambaBird\mambabird\frontend\logmel_frontend.py | 存在 | 2126 |
| 可选 | failed_samples.json | D:\Projects\MambaBird\outputs\topology_cache\failed_samples.json | 存在 | 2 |
| 可选 | outputs/topology_validation | D:\Projects\MambaBird\outputs\topology_validation | 存在 |  |
| 可选 | topology_v3.yaml | D:\Projects\MambaBird\configs\topology\topology_v3.yaml | 存在 | 2281 |
| 可选 | v2 yaml | D:\Projects\MambaBird\configs\experiments\v2_logmel_audiomamba.yaml | 存在 | 1939 |
| 可选 | v4 yaml | D:\Projects\MambaBird\configs\experiments\v4_topology_fusion.yaml | 存在 | 2951 |
| 可选 | v1 yaml | D:\Projects\MambaBird\configs\experiments\v1_logmel_resnet18.yaml | 存在 | 2356 |

### experiments 目录内容（只读列举）
| 实验目录 | checkpoints/*.pt | 是否含 metrics.json |
|---|---|---|
| v1_logmel_resnet18_20260621_130845 | best.pt,epoch_0.pt,epoch_1.pt,epoch_10.pt,epoch_11.pt,epoch_12.pt,epoch_13.pt,epoch_14.pt,epoch_16.pt,epoch_17.pt,epoch_19.pt,epoch_2.pt,epoch_23.pt,epoch_24.pt,epoch_29.pt,epoch_3.pt,epoch_4.pt,epoch_5.pt,epoch_6.pt,epoch_7.pt,epoch_9.pt | 无 |
| v2_fixed_input_proj_20261121_152229 | best.pt,epoch_0.pt,epoch_1.pt,epoch_11.pt,epoch_12.pt,epoch_13.pt,epoch_14.pt,epoch_15.pt,epoch_2.pt,epoch_3.pt,epoch_4.pt,epoch_5.pt,epoch_6.pt,epoch_8.pt,epoch_9.pt | 无 |
| v2_logmel_audiomamba_20260622_153310 | best.pt,epoch_0.pt,epoch_1.pt,epoch_10.pt,epoch_11.pt,epoch_12.pt,epoch_13.pt,epoch_14.pt,epoch_17.pt,epoch_18.pt,epoch_19.pt,epoch_2.pt,epoch_21.pt,epoch_23.pt,epoch_24.pt,epoch_26.pt,epoch_28.pt,epoch_29.pt,epoch_3.pt,epoch_4.pt,epoch_5.pt,epoch_6.pt,epoch_7.pt,epoch_8.pt,epoch_9.pt | 无 |
| v4_topology_fusion_baseline_20261027_200758 | best.pt,epoch_0.pt,epoch_1.pt,epoch_13.pt,epoch_14.pt,epoch_17.pt,epoch_19.pt,epoch_2.pt,epoch_24.pt,epoch_29.pt,epoch_3.pt,epoch_4.pt,epoch_5.pt,epoch_7.pt,epoch_8.pt,epoch_9.pt | 有 |
| v4_topology_fusion_baseline_20261028_112422 | best.pt,epoch_0.pt,epoch_1.pt,epoch_10.pt,epoch_11.pt,epoch_12.pt,epoch_13.pt,epoch_14.pt,epoch_15.pt,epoch_17.pt,epoch_19.pt,epoch_2.pt,epoch_20.pt,epoch_21.pt,epoch_22.pt,epoch_24.pt,epoch_29.pt,epoch_3.pt,epoch_4.pt,epoch_5.pt,epoch_7.pt,epoch_9.pt | 有 |
| v4_topology_fusion_topology_fusion_20261028_122959 | best.pt,epoch_0.pt,epoch_1.pt,epoch_10.pt,epoch_11.pt,epoch_12.pt,epoch_13.pt,epoch_14.pt,epoch_15.pt,epoch_17.pt,epoch_19.pt,epoch_2.pt,epoch_23.pt,epoch_24.pt,epoch_29.pt,epoch_3.pt,epoch_4.pt,epoch_5.pt,epoch_6.pt,epoch_7.pt,epoch_8.pt,epoch_9.pt | 有 |

## C03 受保护产物清单与哈希
**状态: INFO** — 已生成清单（224 个文件）protected_artifacts_manifest.csv

共登记 224 个文件（checkpoint、拓扑缓存、V3 验证产物、CSV、源码、配置）。哈希已计算，耗时 5.7s。
用途：作为 V1/V2/V4 与拓扑缓存的“保护快照”；之后任何阶段可再次运行本脚本并对比 sha256，证明原始产物未被改动。

## C04 源码与实验文本快照（复制到报告目录）
**状态: INFO** — 源码 97 个、实验文本 15 个已快照

已把 97 个源码/配置文件复制到 `source_snapshot/`，15 个实验文本（metrics.json、日志、yaml 等，不含 .pt）复制到 `experiment_text/`。
这些是**副本**，原文件未被触碰。回传报告目录后，我即可基于你的真实本地代码继续设计，无需再逐个索要文件。

## C05 AudioMamba 静态结构（input_proj）
**状态: PASS** — 未发现 forward 内惰性创建 input_proj

文件: `D:\Projects\MambaBird\mambabird\backbone\mamba\audio_mamba.py`；方法: ['__init__', 'forward']

### 与 input_proj / Linear / add_module 相关的语句（AST 提取）
| 方法 | 行号 | 类型 | 源码 |
|---|---|---|---|
| __init__ | 38 | self.input_proj = ... | self.input_proj = nn.Linear(feature_dim, self.d_model) |
| __init__ | 38 | Linear | nn.Linear(feature_dim, self.d_model) |
| __init__ | 57 | Linear | nn.Linear(self.d_model, num_classes) |

- 在 forward（非 `__init__`）中构造 Linear/add_module: **False**
- 同时出现 `self._input_proj = ...` 与 `add_module('input_proj', ...)`（重复注册）: **False**
- `__init__` 中已有 input_proj 相关语句: **True**

### AudioMamba.__init__（第 21-57 行，原文）
```python
    def __init__(self, backbone_config: Dict[str, Any]) -> None:
        super().__init__()

        self.d_model = backbone_config["d_model"]
        n_layers = backbone_config["n_layers"]
        d_state = backbone_config.get("d_state", 16)
        d_conv = backbone_config.get("d_conv", 4)
        expand_factor = backbone_config.get("expand_factor", 2)
        num_classes = backbone_config["num_classes"]
        self.in_channels = backbone_config.get("in_channels", 1)
        
        # 你的 LogMel 前端输出是 (B, 1, 128, T)，所以频带数固定是 128
        # 如果未来换成其他前端，可以通过 backbone_config 传入 n_mels
        n_mels = backbone_config.get("n_mels", 128)
        feature_dim = self.in_channels * n_mels

        # 【核心修复】在 __init__ 中就创建好 input_proj，它一定会进入优化器
        self.input_proj = nn.Linear(feature_dim, self.d_model)

        self.mamba_layers = nn.ModuleList(
            [
                SelectiveSSMBlock(
                    d_model=self.d_model,
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=expand_factor,
                )
                for _ in range(n_layers)
            ]
        )

        self.layer_norms = nn.ModuleList(
            [nn.LayerNorm(self.d_model) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(self.d_model)
        self.dropout = nn.Dropout(0.1)
        self.classifier_head = nn.Linear(self.d_model, num_classes)
```

### AudioMamba.forward（第 59-87 行，原文）
```python
    def forward(
        self,
        features: torch.Tensor,
        return_embedding: bool = False,
    ) -> torch.Tensor:
        batch_size, channels, freq_bins, time_steps = features.shape

        # features: (B, 1, 128, T) -> (B, T, 128)
        x = features.permute(0, 3, 1, 2).contiguous()
        x = x.view(batch_size, time_steps, channels * freq_bins)

        # 直接调用，不需要再判断 None
        x = self.input_proj(x)

        for mamba_block, norm in zip(self.mamba_layers, self.layer_norms):
            residual = x
            x = norm(x)
            x = mamba_block(x)
            x = x + residual

        x = self.final_norm(x)
        x = self.dropout(x)
        pooled = x.mean(dim=1)

        if return_embedding:
            return pooled

        logits = self.classifier_head(pooled)
        return logits
```

## C06 AudioMamba 动态检查：Shape / 优化器 / 梯度 / 显存
**状态: PASS** — 所有参数均在优化器内（本构造方式下）

AudioMamba 构造参数: `{'d_model': 128, 'n_layers': 4, 'd_state': 16, 'd_conv': 4, 'expand_factor': 2, 'in_channels': 1, 'num_classes': 182}`（来源: v2_logmel_audiomamba.yaml 中含 d_model/n_layers 的子字典 + 默认值补全）。输入为随机张量，仅验证机制与 Shape，不代表性能。
构造函数签名: `AudioMamba(self, backbone_config: Dict[str, Any]) -> None`

### A. 机制复现：优化器在首次前向之前创建（与交接文档所述 Trainer 顺序一致）
| 项 | 结果 |
|---|---|
| 前向前子模块 | ['input_proj', 'mamba_layers', 'layer_norms', 'final_norm', 'dropout', 'classifier_head'] |
| 前向前参数张量数 | 50 |
| 首次前向后参数张量数 | 50 |
| 不在优化器中的参数 | [] |
| input_proj 相关 state_dict 键 | ['input_proj.weight', 'input_proj.bias'] |
| named_parameters(remove_duplicate=False) 中 input_proj 条目 | ['input_proj.weight', 'input_proj.bias'] |
| _input_proj 与 input_proj 是同一对象 | False |

### B. 3 步训练后的梯度与参数变化（合成数据）
| 项 | 参数名列表 |
|---|---|
| grad is None | 无 |
| 首步梯度全为 0 | 无 |
| 3 步 optimizer.step 后数值完全未变 | 无 |

### C. 逐模块输入/输出 Shape（eval，B=2，输入 (2,1,128,501)）——M1/M2 设计依据
- logits: (2, 182)；return_embedding=True: (2, 128)
| 模块名 | 类型 | 输入 Shape | 输出 Shape |
|---|---|---|---|
| input_proj | Linear | [(2, 501, 128)] | (2, 501, 128) |
| layer_norms.0 | LayerNorm | [(2, 501, 128)] | (2, 501, 128) |
| mamba_layers.0 | Mamba | [(2, 501, 128)] | (2, 501, 128) |
| layer_norms.1 | LayerNorm | [(2, 501, 128)] | (2, 501, 128) |
| mamba_layers.1 | Mamba | [(2, 501, 128)] | (2, 501, 128) |
| layer_norms.2 | LayerNorm | [(2, 501, 128)] | (2, 501, 128) |
| mamba_layers.2 | Mamba | [(2, 501, 128)] | (2, 501, 128) |
| layer_norms.3 | LayerNorm | [(2, 501, 128)] | (2, 501, 128) |
| mamba_layers.3 | Mamba | [(2, 501, 128)] | (2, 501, 128) |
| final_norm | LayerNorm | [(2, 501, 128)] | (2, 501, 128) |
| dropout | Dropout | [(2, 501, 128)] | (2, 501, 128) |
| classifier_head | Linear | [(2, 128)] | (2, 182) |

### D. B=32 合成输入训练一步（不含 LogMel 前端）
- 峰值显存: 480.6 MB；耗时: 0.088 s

### E. 修复方式预演（先创建 input_proj 再建优化器）
- 不在优化器中的参数: 无；唯一参数张量数: 50

## C07 Checkpoint 结构、优化器内容、V2→V4 加载仿真
**状态: FAIL** — P1:WARN; P2:FAIL

### 发现的 checkpoint 及结构（完整键列表已写入 `checkpoint_keys/*.keys.txt`）
| 路径 | 顶层键 | state_dict 键 | 键数 | input_proj 相关键 | epoch | best_val_acc |
|---|---|---|---|---|---|---|
| experiments\v1_logmel_resnet18_20260621_130845\checkpoints\best.pt | ['epoch', 'model_state_dict', 'optimizer_state_dict', 'best_val_accuracy'] | model_state_dict | 124 | [] | 29 | 0.7132924335378323 |
| experiments\v2_fixed_input_proj_20261121_152229\checkpoints\best.pt | ['epoch', 'model_state_dict', 'optimizer_state_dict', 'best_val_accuracy', 'self_check'] | model_state_dict | 52 | ['backbone.input_proj.weight', 'backbone.input_proj.bias'] | 15 | 0.48384458077709613 |
| experiments\v2_logmel_audiomamba_20260622_153310\checkpoints\best.pt | ['epoch', 'model_state_dict', 'optimizer_state_dict', 'best_val_accuracy'] | model_state_dict | 54 | ['backbone._input_proj.weight', 'backbone._input_proj.bias', 'backbone.input_proj.weight', 'backbone.input_proj.bias'] | 28 | 0.48302658486707567 |
| experiments\v4_topology_fusion_baseline_20261027_200758\checkpoints\best.pt | ['epoch', 'model_state_dict', 'optimizer_state_dict', 'best_val_accuracy'] | model_state_dict | 98 | ['audio_encoder._input_proj.weight', 'audio_encoder._input_proj.bias', 'audio_encoder.input_proj.weight', 'audio_encoder.input_proj.bias'] | 19 | 0.5431492842535788 |
| experiments\v4_topology_fusion_baseline_20261028_112422\checkpoints\best.pt | ['epoch', 'model_state_dict', 'optimizer_state_dict', 'best_val_accuracy'] | model_state_dict | 54 | ['audio_encoder._input_proj.weight', 'audio_encoder._input_proj.bias', 'audio_encoder.input_proj.weight', 'audio_encoder.input_proj.bias'] | 22 | 0.5333333333333333 |
| experiments\v4_topology_fusion_topology_fusion_20261028_122959\checkpoints\best.pt | ['epoch', 'model_state_dict', 'optimizer_state_dict', 'best_val_accuracy'] | model_state_dict | 58 | ['audio_encoder._input_proj.weight', 'audio_encoder._input_proj.bias', 'audio_encoder.input_proj.weight', 'audio_encoder.input_proj.bias'] | 29 | 0.5186094069529652 |
- `experiments\v1_logmel_resnet18_20260621_130845\checkpoints\best.pt` 键前缀统计: {'frontend': 2, 'backbone': 122}；参数元素总数 11339914
- `experiments\v2_fixed_input_proj_20261121_152229\checkpoints\best.pt` 键前缀统计: {'frontend': 2, 'backbone': 50}；参数元素总数 573878
- `experiments\v2_logmel_audiomamba_20260622_153310\checkpoints\best.pt` 键前缀统计: {'frontend': 2, 'backbone': 52}；参数元素总数 590390
- `experiments\v4_topology_fusion_baseline_20261027_200758\checkpoints\best.pt` 键前缀统计: {'frontend': 2, 'audio_encoder': 96}；参数元素总数 3686198
- `experiments\v4_topology_fusion_baseline_20261028_112422\checkpoints\best.pt` 键前缀统计: {'frontend': 2, 'audio_encoder': 52}；参数元素总数 590390
- `experiments\v4_topology_fusion_topology_fusion_20261028_122959\checkpoints\best.pt` 键前缀统计: {'frontend': 2, 'audio_encoder': 52, 'fusion_mlp': 4}；参数元素总数 702956

### P1 实证：checkpoint 中优化器登记的参数数量 vs AudioMamba 参数
| checkpoint | 角色 | param_groups | 优化器登记参数数 | 优化器 state 条目 | AudioMamba forward 前参数数 | 形状比对 |
|---|---|---|---|---|---|---|
| experiments\v1_logmel_resnet18_20260621_130845\checkpoints\best.pt | V1 | 1 | 62 | 62 | 50 |  |
| experiments\v2_fixed_input_proj_20261121_152229\checkpoints\best.pt | ? | 1 | 50 | 50 | 50 |  |
| experiments\v2_logmel_audiomamba_20260622_153310\checkpoints\best.pt | V2 | 1 | 48 | 48 | 50 | 前50项形状与“forward 前的 AudioMamba 参数顺序”一致=False |
| experiments\v4_topology_fusion_baseline_20261027_200758\checkpoints\best.pt | V4 | 1 | 92 | 92 | 50 | 前50项形状与“forward 前的 AudioMamba 参数顺序”一致=False |
| experiments\v4_topology_fusion_baseline_20261028_112422\checkpoints\best.pt | V4 | 1 | 48 | 48 | 50 | 前50项形状与“forward 前的 AudioMamba 参数顺序”一致=False |
| experiments\v4_topology_fusion_topology_fusion_20261028_122959\checkpoints\best.pt | V4 | 1 | 52 | 50 | 50 | 前50项形状与“forward 前的 AudioMamba 参数顺序”一致=False |

### P2 仿真：V2 backbone 权重 → 新建 AudioMamba（完整 missing/unexpected 键名）
```
使用的 backbone 键前缀: 'backbone.'（交接文档推断为 'backbone.'）
V2 checkpoint: experiments\v2_logmel_audiomamba_20260622_153310\checkpoints\best.pt
V2 state_dict 总键数 54；以 'backbone.' 为前缀 52；非 backbone 键 2（这些键不会被送入 AudioMamba）
非 backbone 键完整列表:
  frontend.mel_spectrogram.spectrogram.window
  frontend.mel_spectrogram.mel_scale.fb
backbone 子字典键完整列表:
  mamba_layers.0.A_log	(256, 16)
  mamba_layers.0.D	(256,)
  mamba_layers.0.in_proj.weight	(512, 128)
  mamba_layers.0.conv1d.weight	(256, 1, 4)
  mamba_layers.0.conv1d.bias	(256,)
  mamba_layers.0.x_proj.weight	(40, 256)
  mamba_layers.0.dt_proj.weight	(256, 8)
  mamba_layers.0.dt_proj.bias	(256,)
  mamba_layers.0.out_proj.weight	(128, 256)
  mamba_layers.1.A_log	(256, 16)
  mamba_layers.1.D	(256,)
  mamba_layers.1.in_proj.weight	(512, 128)
  mamba_layers.1.conv1d.weight	(256, 1, 4)
  mamba_layers.1.conv1d.bias	(256,)
  mamba_layers.1.x_proj.weight	(40, 256)
  mamba_layers.1.dt_proj.weight	(256, 8)
  mamba_layers.1.dt_proj.bias	(256,)
  mamba_layers.1.out_proj.weight	(128, 256)
  mamba_layers.2.A_log	(256, 16)
  mamba_layers.2.D	(256,)
  mamba_layers.2.in_proj.weight	(512, 128)
  mamba_layers.2.conv1d.weight	(256, 1, 4)
  mamba_layers.2.conv1d.bias	(256,)
  mamba_layers.2.x_proj.weight	(40, 256)
  mamba_layers.2.dt_proj.weight	(256, 8)
  mamba_layers.2.dt_proj.bias	(256,)
  mamba_layers.2.out_proj.weight	(128, 256)
  mamba_layers.3.A_log	(256, 16)
  mamba_layers.3.D	(256,)
  mamba_layers.3.in_proj.weight	(512, 128)
  mamba_layers.3.conv1d.weight	(256, 1, 4)
  mamba_layers.3.conv1d.bias	(256,)
  mamba_layers.3.x_proj.weight	(40, 256)
  mamba_layers.3.dt_proj.weight	(256, 8)
  mamba_layers.3.dt_proj.bias	(256,)
  mamba_layers.3.out_proj.weight	(128, 256)
  layer_norms.0.weight	(128,)
  layer_norms.0.bias	(128,)
  layer_norms.1.weight	(128,)
  layer_norms.1.bias	(128,)
  layer_norms.2.weight	(128,)
  layer_norms.2.bias	(128,)
  layer_norms.3.weight	(128,)
  layer_norms.3.bias	(128,)
  final_norm.weight	(128,)
  final_norm.bias	(128,)
  classifier_head.weight	(182, 128)
  classifier_head.bias	(182,)
  _input_proj.weight	(128, 128)
  _input_proj.bias	(128,)
  input_proj.weight	(128, 128)
  input_proj.bias	(128,)

[仿真 A] 新建 AudioMamba（尚未前向，input_proj 不存在）→ load_state_dict(strict=False)
  missing_keys   (0):
    (空)
  unexpected_keys(2):
    _input_proj.weight
    _input_proj.bias

[仿真 B] 先 dummy 前向创建 input_proj → load_state_dict(strict=False)
  missing_keys   (0):
    (空)
  unexpected_keys(2):
    _input_proj.weight
    _input_proj.bias
  strict=True 加载: 失败 RuntimeError('Error(s) in loading state_dict for AudioMamba:\n\tUnexpected key(s) in state_dict: "_input_proj.weight", "_input_proj.bias". ')

[V4 checkpoint 的 audio_encoder.* 与 V2 backbone.* 键集合对比]
- experiments\v4_topology_fusion_baseline_20261027_200758\checkpoints\best.pt: audio_encoder.* 键数=96；仅 V2 有=[]；仅 V4 有=['layer_norms.4.bias', 'layer_norms.4.weight', 'layer_norms.5.bias', 'layer_norms.5.weight', 'layer_norms.6.bias', 'layer_norms.6.weight', 'layer_norms.7.bias', 'layer_norms.7.weight', 'mamba_layers.4.A_log', 'mamba_layers.4.D', 'mamba_layers.4.conv1d.bias', 'mamba_layers.4.conv1d.weight', 'mamba_layers.4.dt_proj.bias', 'mamba_layers.4.dt_proj.weight', 'mamba_layers.4.in_proj.weight', 'mamba_layers.4.out_proj.weight', 'mamba_layers.4.x_proj.weight', 'mamba_layers.5.A_log', 'mamba_layers.5.D', 'mamba_layers.5.conv1d.bias', 'mamba_layers.5.conv1d.weight', 'mamba_layers.5.dt_proj.bias', 'mamba_layers.5.dt_proj.weight', 'mamba_layers.5.in_proj.weight', 'mamba_layers.5.out_proj.weight', 'mamba_layers.5.x_proj.weight', 'mamba_layers.6.A_log', 'mamba_layers.6.D', 'mamba_layers.6.conv1d.bias', 'mamba_layers.6.conv1d.weight', 'mamba_layers.6.dt_proj.bias', 'mamba_layers.6.dt_proj.weight', 'mamba_layers.6.in_proj.weight', 'mamba_layers.6.out_proj.weight', 'mamba_layers.6.x_proj.weight', 'mamba_layers.7.A_log', 'mamba_layers.7.D', 'mamba_layers.7.conv1d.bias', 'mamba_layers.7.conv1d.weight', 'mamba_layers.7.dt_proj.bias', 'mamba_layers.7.dt_proj.weight', 'mamba_layers.7.in_proj.weight', 'mamba_layers.7.out_proj.weight', 'mamba_layers.7.x_proj.weight']；形状不一致=['_input_proj.bias', '_input_proj.weight', 'classifier_head.weight', 'final_norm.bias', 'final_norm.weight', 'input_proj.bias', 'input_proj.weight', 'layer_norms.0.bias', 'layer_norms.0.weight', 'layer_norms.1.bias', 'layer_norms.1.weight', 'layer_norms.2.bias', 'layer_norms.2.weight', 'layer_norms.3.bias', 'layer_norms.3.weight', 'mamba_layers.0.A_log', 'mamba_layers.0.D', 'mamba_layers.0.conv1d.bias', 'mamba_layers.0.conv1d.weight', 'mamba_layers.0.dt_proj.bias', 'mamba_layers.0.dt_proj.weight', 'mamba_layers.0.in_proj.weight', 'mamba_layers.0.out_proj.weight', 'mamba_layers.0.x_proj.weight', 'mamba_layers.1.A_log', 'mamba_layers.1.D', 'mamba_layers.1.conv1d.bias', 'mamba_layers.1.conv1d.weight', 'mamba_layers.1.dt_proj.bias', 'mamba_layers.1.dt_proj.weight', 'mamba_layers.1.in_proj.weight', 'mamba_layers.1.out_proj.weight', 'mamba_layers.1.x_proj.weight', 'mamba_layers.2.A_log', 'mamba_layers.2.D', 'mamba_layers.2.conv1d.bias', 'mamba_layers.2.conv1d.weight', 'mamba_layers.2.dt_proj.bias', 'mamba_layers.2.dt_proj.weight', 'mamba_layers.2.in_proj.weight', 'mamba_layers.2.out_proj.weight', 'mamba_layers.2.x_proj.weight', 'mamba_layers.3.A_log', 'mamba_layers.3.D', 'mamba_layers.3.conv1d.bias', 'mamba_layers.3.conv1d.weight', 'mamba_layers.3.dt_proj.bias', 'mamba_layers.3.dt_proj.weight', 'mamba_layers.3.in_proj.weight', 'mamba_layers.3.out_proj.weight', 'mamba_layers.3.x_proj.weight']
- experiments\v4_topology_fusion_baseline_20261028_112422\checkpoints\best.pt: audio_encoder.* 键数=52；仅 V2 有=[]；仅 V4 有=[]；形状不一致=[]
- experiments\v4_topology_fusion_topology_fusion_20261028_122959\checkpoints\best.pt: audio_encoder.* 键数=52；仅 V2 有=[]；仅 V4 有=[]；形状不一致=[]
```
说明：这是对 V4 加载逻辑的**本地仿真**（按交接文档 §5.5 描述），并非 V4 日志实测；V4 实际日志中的键名仍需你回传以交叉验证。

### 跨 checkpoint 张量比对（max|Δ|；identical=逐元素完全相同）
| A | B | _input_proj.bias | _input_proj.weight | classifier_head.weight | input_proj.bias | input_proj.weight |
|---|---|---|---|---|---|---|
| v1_logmel_resnet18_20260621_130845 | v2_fixed_input_proj_20261121_152229 | n/a | n/a | n/a | n/a | n/a |
| v1_logmel_resnet18_20260621_130845 | v2_logmel_audiomamba_20260622_153310 | n/a | n/a | n/a | n/a | n/a |
| v1_logmel_resnet18_20260621_130845 | v4_topology_fusion_baseline_20261027_200758 | n/a | n/a | n/a | n/a | n/a |
| v1_logmel_resnet18_20260621_130845 | v4_topology_fusion_baseline_20261028_112422 | n/a | n/a | n/a | n/a | n/a |
| v1_logmel_resnet18_20260621_130845 | v4_topology_fusion_topology_fusion_20261028_122959 | n/a | n/a | n/a | n/a | n/a |
| v2_fixed_input_proj_20261121_152229 | v2_logmel_audiomamba_20260622_153310 | n/a | n/a | 6.562e-01 | 3.187e-01 | 3.030e-01 |
| v2_fixed_input_proj_20261121_152229 | v4_topology_fusion_baseline_20261027_200758 | n/a | n/a | n/a | n/a | n/a |
| v2_fixed_input_proj_20261121_152229 | v4_topology_fusion_baseline_20261028_112422 | n/a | n/a | 8.407e-01 | 3.165e-01 | 3.319e-01 |
| v2_fixed_input_proj_20261121_152229 | v4_topology_fusion_topology_fusion_20261028_122959 | n/a | n/a | 6.562e-01 | 2.913e-01 | 3.086e-01 |
| v2_logmel_audiomamba_20260622_153310 | v4_topology_fusion_baseline_20261027_200758 | n/a | n/a | n/a | n/a | n/a |
| v2_logmel_audiomamba_20260622_153310 | v4_topology_fusion_baseline_20261028_112422 | 1.659e-01 | 1.766e-01 | 3.922e-01 | 1.659e-01 | 1.766e-01 |
| v2_logmel_audiomamba_20260622_153310 | v4_topology_fusion_topology_fusion_20261028_122959 | 1.552e-01 | 1.765e-01 | identical | 1.552e-01 | 1.765e-01 |
| v4_topology_fusion_baseline_20261027_200758 | v4_topology_fusion_baseline_20261028_112422 | n/a | n/a | n/a | n/a | n/a |
| v4_topology_fusion_baseline_20261027_200758 | v4_topology_fusion_topology_fusion_20261028_122959 | n/a | n/a | n/a | n/a | n/a |
| v4_topology_fusion_baseline_20261028_112422 | v4_topology_fusion_topology_fusion_20261028_122959 | 1.642e-01 | 1.758e-01 | 3.922e-01 | 1.642e-01 | 1.758e-01 |
解读提示：若若干次训练中 input_proj 张量彼此 identical，而其他层权重不同，说明 input_proj 在这些运行中未被更新（与 P1 结论互证）。

## C08 数据集与类别分布
**状态: PASS** — 24459 行, 182 类, 重建划分 19567/2445/2447, 缺失音频 0

CSV: `D:\Projects\MambaBird\data_raw\birdclef2024\train_metadata.csv`；行数 24459；列: ['primary_label', 'secondary_labels', 'type', 'latitude', 'longitude', 'scientific_name', 'common_name', 'author', 'license', 'rating', 'url', 'filename']
- 类别数: **182**（交接文档: 182）；filename 重复条数: 0
- 含 `common_name`: True；含 `scientific_name`: True；含 `author`: True；含 `rating`: True
- 按交接文档重建划分（seed=42, 0.8/0.1/0.1）: train=19567, val=2445, test=2447（交接文档: 19567/2445/2447）。**这是重建，非项目函数输出。**

### 训练集类别样本数分布（重建划分）
- min=2, 25%=20, median=48, 75%=129, max=426
| 阈值 t | train 样本数 ≥ t 的类别数 |
|---|---|
| 10 | 166 |
| 20 | 139 |
| 30 | 120 |
| 50 | 90 |
| 75 | 75 |
| 100 | 61 |
| 150 | 42 |
| 200 | 32 |
| 300 | 24 |

训练集样本数前 30 名（用于观察“断崖”位置；只依赖训练数据）:
| rank | class | n_train |
|---|---|---|
| 1 | houspa | 426 |
| 2 | eaywag1 | 420 |
| 3 | comsan | 419 |
| 4 | lirplo | 414 |
| 5 | eucdov | 411 |
| 6 | eurcoo | 411 |
| 7 | bcnher | 407 |
| 8 | litgre1 | 407 |
| 9 | commoo3 | 405 |
| 10 | bkwsti | 402 |
| 11 | blrwar1 | 402 |
| 12 | grnsan | 401 |
| 13 | barswa | 399 |
| 14 | grywag | 399 |
| 15 | comkin1 | 397 |
| 16 | hoopoe | 396 |
| 17 | comros | 394 |
| 18 | comgre | 393 |
| 19 | grewar3 | 390 |
| 20 | zitcis1 | 390 |
| 21 | graher1 | 385 |
| 22 | woosan | 381 |
| 23 | rorpar | 336 |
| 24 | litegr | 318 |
| 25 | comtai1 | 244 |
| 26 | asikoe2 | 224 |
| 27 | grtdro1 | 222 |
| 28 | greegr | 220 |
| 29 | kenplo1 | 220 |
| 30 | wemhar1 | 216 |

### 候选类别预览（仅作数据驱动参考；最终 20/10 类将在阶段 2 依据数量/质量/合理性固定，不使用任何准确率）
**Top-20（按 train 样本数）**
| class | n_train | n_val | n_test | n_authors | mean_rating | frac_secondary≠[] |
|---|---|---|---|---|---|---|
| houspa | 426 | 49 | 25 | 162 | 3.598 | 0.116 |
| eaywag1 | 420 | 29 | 51 | 161 | 3.743 | 0.038 |
| comsan | 419 | 37 | 44 | 186 | 3.697 | 0.024 |
| lirplo | 414 | 45 | 41 | 221 | 3.698 | 0.044 |
| eucdov | 411 | 42 | 47 | 175 | 3.768 | 0.184 |
| eurcoo | 411 | 46 | 43 | 222 | 3.859 | 0.032 |
| bcnher | 407 | 45 | 48 | 220 | 3.859 | 0.032 |
| litgre1 | 407 | 39 | 54 | 232 | 3.73 | 0.034 |
| commoo3 | 405 | 49 | 46 | 232 | 3.664 | 0.03 |
| bkwsti | 402 | 46 | 52 | 168 | 4.064 | 0.064 |
| blrwar1 | 402 | 46 | 52 | 215 | 3.984 | 0.046 |
| grnsan | 401 | 48 | 51 | 215 | 3.743 | 0.034 |
| barswa | 399 | 52 | 49 | 185 | 3.874 | 0.044 |
| grywag | 399 | 50 | 51 | 181 | 3.606 | 0.04 |
| comkin1 | 397 | 53 | 50 | 164 | 3.852 | 0.034 |
| hoopoe | 396 | 50 | 54 | 179 | 3.726 | 0.092 |
| comros | 394 | 48 | 58 | 189 | 3.795 | 0.052 |
| comgre | 393 | 54 | 53 | 205 | 4.041 | 0.06 |
| grewar3 | 390 | 61 | 49 | 199 | 3.718 | 0.048 |
| zitcis1 | 390 | 50 | 60 | 179 | 3.738 | 0.058 |

**Top-10（按 train 样本数）**
| class | n_train | n_val | n_test | n_authors | mean_rating | frac_secondary≠[] |
|---|---|---|---|---|---|---|
| houspa | 426 | 49 | 25 | 162 | 3.598 | 0.116 |
| eaywag1 | 420 | 29 | 51 | 161 | 3.743 | 0.038 |
| comsan | 419 | 37 | 44 | 186 | 3.697 | 0.024 |
| lirplo | 414 | 45 | 41 | 221 | 3.698 | 0.044 |
| eucdov | 411 | 42 | 47 | 175 | 3.768 | 0.184 |
| eurcoo | 411 | 46 | 43 | 222 | 3.859 | 0.032 |
| bcnher | 407 | 45 | 48 | 220 | 3.859 | 0.032 |
| litgre1 | 407 | 39 | 54 | 232 | 3.73 | 0.034 |
| commoo3 | 405 | 49 | 46 | 232 | 3.664 | 0.03 |
| bkwsti | 402 | 46 | 52 | 168 | 4.064 | 0.064 |

完整 182 类表: `class_distribution.csv`

### 随机行划分的潜在泄漏代理（同一录音者）
- val 中录音者也出现在 train 的比例: 0.964；test: 0.964
- val 中 (类别, 录音者) 组合也出现在 train 的比例: 0.701；test: 0.693
- 该比例越高，随机行划分越可能高估泛化性能；论文中应作为局限说明（推断，需阶段 2 评估是否改用分组划分）。

### 音频文件存在性（`D:\Projects\MambaBird\data_raw\birdclef2024\train_audio`）
- CSV 中 filename 对应文件存在: 24459 / 24459；缺失: 0

- 重建标签映射（primary_label 排序唯一值）类别数 182；前 5: ['asbfly', 'ashdro1', 'ashpri1', 'ashwoo2', 'asikoe2']

## C09 拓扑缓存完整性与 filename 映射
**状态: WARN** — N=24459, 映射结构完整=True, 与CSV一致=False, 全零行=11, NaN/Inf=0/0, 有效秩≈2.8

embeddings.npy: shape=(24459, 128), dtype=float32；filename_to_idx.json: 24459 条
failed_samples.json 内容: `{}`

### 数值与几何
| 项 | 值 |
|---|---|
| NaN / Inf 个数 | 0 / 0 |
| 全零行数（未写入/占位） | 11 |
| 唯一行数 / 总行数 | 24449 / 24459 |
| 行范数 min/median/max | 0.000 / 11.213 / 11.279 |
| 行均值 的 mean±std（LayerNorm 迹象） | 0.0000 ± 0.0000 |
| 行标准差 mean±std | 0.9897 ± 0.0328 |
| 各维度 std min/median/max | 0.0995 / 0.2589 / 0.5981 |
| 近常数维度数 (std<1e-4) | 0 |
| 有效秩(参与比) / 解释 90% 方差所需维数 | 2.8 / 6  (总维 128) |
| 随机 2000 样本平均两两余弦 | 0.9108 |
说明：LayerNorm 会把每行均值/方差归一，“std≈1”是构造出来的，不能证明信息量；平均余弦接近 1 或有效秩很低，说明向量缺乏多样性。

### filename_to_idx.json 映射完整性
| 项 | 值 |
|---|---|
| 映射条数 / 嵌入行数 | 24459 / 24459 |
| idx 全为 int | True |
| idx 唯一数 | 24459 |
| idx 在 [0,N) 内条数 | 24459 |
| 未被任何 filename 映射的嵌入行数 | 0 |
| 含反斜杠的 key 数 | 0 |
| 首尾含空白的 key 数 | 0 |

### 与 train_metadata.csv 的 filename 对照
| 项 | 值 |
|---|---|
| CSV 唯一 filename 数 | 24459 |
| CSV 有、缓存无 | 0 |
| 缓存有、CSV 无 | 0 |
| idx == CSV 行号 的比例（若≈1，说明缓存按 CSV 顺序构建；仍禁止按行号匹配） | 1.0000 |
- 映射到全零行的 filename 数: 11（这些样本相当于“无拓扑信息”）
CSV 前 5 行 → 缓存 idx: [(0, 'asbfly/XC134896.ogg', 0), (1, 'asbfly/XC164848.ogg', 1), (2, 'asbfly/XC175797.ogg', 2), (3, 'asbfly/XC207738.ogg', 3), (4, 'asbfly/XC209218.ogg', 4)]

### P4 启发式：分阶段构建的缓存块是否来自同一特征空间（无法替代“重算抽样”）
方法：假设 idx 为构建顺序（4→16→100→全量）。比较各早期块的“均值方向”与大块（idx≥100）整体均值方向的余弦，并用大块内同样长度的**连续窗口**作零分布（连续窗口可吸收“CSV 按类别排序”造成的类别混杂）。
| idx 块 | 块大小 | 与大块均值方向余弦 | 零分布 1%/50% 分位 | 观测值在零分布中的分位 | 判定 |
|---|---|---|---|---|---|
| 0-3 | 4 | -0.0098 | 0.8936/0.9901 | 0.000 | 低于零分布 1% 分位 ⚠ |
| 4-15 | 12 | 0.0462 | 0.9439/0.9952 | 0.000 | 低于零分布 1% 分位 ⚠ |
| 16-99 | 84 | 0.0123 | 0.9721/0.9972 | 0.000 | 低于零分布 1% 分位 ⚠ |
结论解读：“在范围内”仅表示**未发现**不一致证据，不是一致性证明；真正的 P4/P5 验证需要对 idx 0–3、4–15、16–99、≥100 各抽样重算比对（阶段 1b，需看到缓存脚本后生成）。

## C10 拓扑/裁剪/映射 静态代码检查
**状态: WARN** — P6:WARN; P5:PASS

本节只读取源码文本（AST/正则）；若本地代码与下列输出不同，以本地输出为准。

### P6：缓存脚本 vs 训练 Dataset 的裁剪方式
- `fix_length` 定义文件: `D:\Projects\MambaBird\mambabird\data\preprocessing\audio_cleaning.py`；`random_crop` 默认值: `True`
`fix_length` 原文（第 48-80 行）:
```python
def fix_length(
    waveform: torch.Tensor,
    target_num_samples: int,
    random_crop: bool = True,
) -> torch.Tensor:
    """
    将波形裁剪或补零至固定长度，保证一个batch内所有样本长度一致。

    参数：
        waveform: 形状为 (num_samples,) 的一维波形张量。
        target_num_samples: 目标采样点数。
        random_crop: 当波形长度超过目标长度时，是否随机裁剪起点
                     （训练阶段建议True以增加多样性，验证/测试阶段建议False取开头）。

    返回：
        形状为 (target_num_samples,) 的定长波形张量。
    """
    current_length = waveform.shape[0]

    if current_length == target_num_samples:
        return waveform

    if current_length > target_num_samples:
        if random_crop:
            max_start = current_length - target_num_samples
            start = torch.randint(low=0, high=max_start + 1, size=(1,)).item()
        else:
            start = 0
        return waveform[start: start + target_num_samples]

    # current_length < target_num_samples：末尾补零
    padding_length = target_num_samples - current_length
    return torch.nn.functional.pad(waveform, (0, padding_length), mode="constant", value=0.0)
```
- 缓存脚本 `cache_topology_features.py` 中 fix_length 调用: [(125, 'waveform = fix_length(waveform, target_num_samples=target_num_samples, random_crop=False)')]
  → 有效 random_crop = `False`
- Dataset `birdclef_dataset.py` 中 fix_length 调用: [(117, 'waveform = fix_length( waveform, target_num_samples=self.target_num_samples, random_crop=random_crop, )')]
  → 有效 random_crop = `random_crop`
- dataloader_builder.py 第 88 行附近（±6 行）:
```python
82:         label_to_idx=label_to_idx,
83:         sample_rate=sample_rate,
84:         clip_duration=clip_duration,
85:         return_filename=return_filename,   # 【V4新增透传】
86:     )
87: 
88:     train_dataset = BirdCLEFDataset(metadata_df=train_df, is_train=True, **common_kwargs)
89:     val_dataset   = BirdCLEFDataset(metadata_df=val_df, is_train=False, **common_kwargs)
90:     test_dataset  = BirdCLEFDataset(metadata_df=test_df, is_train=False, **common_kwargs)
91: 
92:     # 4. 封装DataLoader
93:     train_loader = DataLoader(
94:         train_dataset,
```
- dataloader_builder.py 第 89 行附近（±6 行）:
```python
83:         sample_rate=sample_rate,
84:         clip_duration=clip_duration,
85:         return_filename=return_filename,   # 【V4新增透传】
86:     )
87: 
88:     train_dataset = BirdCLEFDataset(metadata_df=train_df, is_train=True, **common_kwargs)
89:     val_dataset   = BirdCLEFDataset(metadata_df=val_df, is_train=False, **common_kwargs)
90:     test_dataset  = BirdCLEFDataset(metadata_df=test_df, is_train=False, **common_kwargs)
91: 
92:     # 4. 封装DataLoader
93:     train_loader = DataLoader(
94:         train_dataset,
95:         batch_size=loader_cfg["batch_size"],
```
- dataloader_builder.py 第 90 行附近（±6 行）:
```python
84:         clip_duration=clip_duration,
85:         return_filename=return_filename,   # 【V4新增透传】
86:     )
87: 
88:     train_dataset = BirdCLEFDataset(metadata_df=train_df, is_train=True, **common_kwargs)
89:     val_dataset   = BirdCLEFDataset(metadata_df=val_df, is_train=False, **common_kwargs)
90:     test_dataset  = BirdCLEFDataset(metadata_df=test_df, is_train=False, **common_kwargs)
91: 
92:     # 4. 封装DataLoader
93:     train_loader = DataLoader(
94:         train_dataset,
95:         batch_size=loader_cfg["batch_size"],
96:         shuffle=loader_cfg.get("shuffle_train", True),
```
- 录音时长抽样（n=300）: 超过 5 秒的比例 ≈ 0.9766666666666667；中位 20.5453125 秒；P10/P90 = 7.36653125/78.16920000000005 秒。该比例≈训练时“拓扑向量与输入片段可能错位”所影响的样本占比上限。

### P5：TopologyCache 读取逻辑与行号式访问
`get_batch` 原文（第 125-164 行）:
```python
    def get_batch(
        self,
        filenames: List[str],
        device: Union[torch.device, str] = "cpu",
        fail_fast: bool = True,        # [P5修复] 默认 fail-fast
    ) -> torch.Tensor:
        """
        [P5修复] 默认 fail_fast=True：任一 filename 缺失即抛 KeyError。
        旧的 warn_on_missing/填零行为已删除——静默填零会掩盖映射错误，
        让训练在"部分样本拓扑信息全零"的情况下悄悄继续，污染实验结论。
        """
        if isinstance(device, str):
            device = torch.device(device)

        if not self._loaded or self._embeddings is None:
            raise RuntimeError(
                f"TopologyCache 未加载，无法 get_batch。cache_dir={self.cache_dir}\n"
                f"  请先运行: python scripts/cache_topology_features.py"
            )

        batch_size = len(filenames)
        embed_dim = self._embeddings.shape[1]

        missing = [f for f in filenames if f not in self._filename_to_idx]
        if missing and fail_fast:
            raise KeyError(
                f"batch 中有 {len(missing)} 个 filename 不在 topology cache 中"
                f"（共 {batch_size} 个）:\n"
                + "\n".join(f"  - {f}" for f in missing[:10])
                + ("\n  ..." if len(missing) > 10 else "")
                + f"\n  cache_dir: {self.cache_dir}"
            )

        result = np.zeros((batch_size, embed_dim), dtype=np.float32)
        for i, fname in enumerate(filenames):
            idx = self._filename_to_idx.get(fname)
            if idx is not None:
                result[i] = self._embeddings[idx]

        return torch.from_numpy(result).to(device)
```
- 含零向量填充: **True**；含 raise: **True**
- 代码中对 `embeddings` 的直接下标/加载位置（排查“仅凭行号匹配”）共 3 处:
```
mambabird\data\topology_cache.py:123: return self._embeddings[idx].copy()
mambabird\data\topology_cache.py:162: result[i] = self._embeddings[idx]
mambabird\data\topology_cache.py:191: emb_arr = self._embeddings[:]  # 全量读取用于检查（仅在 validate 时）
```
- topology_fusion_trainer.py 中与 filename / get_batch 相关的行:
```
mambabird\trainer\topology_fusion_trainer.py:10: - use_topology=True:  batch = (waveform, label, filename) → 多解包一个 filename
mambabird\trainer\topology_fusion_trainer.py:60: train_loader:    训练集 DataLoader（use_topology=True时需return_filename=True）
mambabird\trainer\topology_fusion_trainer.py:95: - use_topology=True:  (waveform, label, filename) → 3-tuple
mambabird\trainer\topology_fusion_trainer.py:99: waveform, label, filenames = batch
mambabird\trainer\topology_fusion_trainer.py:100: return waveform, label, list(filenames)
mambabird\trainer\topology_fusion_trainer.py:104: "请确认 DataLoader 的 return_filename=True。"
mambabird\trainer\topology_fusion_trainer.py:115: filenames: Optional[List[str]],
mambabird\trainer\topology_fusion_trainer.py:128: if self.topology_cache is None or filenames is None:
mambabird\trainer\topology_fusion_trainer.py:133: return self.topology_cache.get_batch(filenames, device="cpu")
mambabird\trainer\topology_fusion_trainer.py:150: waveform, label, filenames = self._unpack_batch(batch)
mambabird\trainer\topology_fusion_trainer.py:155: topo_emb = self._get_topology_embedding(filenames, batch_size=waveform.shape[0])
mambabird\trainer\topology_fusion_trainer.py:206: waveform, label, filenames = self._unpack_batch(batch)
mambabird\trainer\topology_fusion_trainer.py:210: topo_emb = self._get_topology_embedding(filenames, batch_size=waveform.shape[0])
```

### P4：缓存脚本中拓扑编码器的随机初始化
```
scripts\cache_topology_features.py:68: SEED = 42
scripts\cache_topology_features.py:217: torch.manual_seed(SEED)
scripts\cache_topology_features.py:218: np.random.seed(SEED)
scripts\cache_topology_features.py:220: torch.cuda.manual_seed_all(SEED)
scripts\cache_topology_features.py:221: print(f"  随机种子已固定: {SEED}")
scripts\cache_topology_features.py:240: frontend = LogMelFrontend(frontend_config=frontend_cfg, sample_rate=sample_rate)
scripts\cache_topology_features.py:241: frontend.eval()
scripts\cache_topology_features.py:246: pipeline = TopologyPipeline(topo_config["topology"])
scripts\cache_topology_features.py:252: pipeline.load_state_dict(torch.load(pipeline_state_path, map_location="cpu"))
scripts\cache_topology_features.py:253: pipeline.eval()
scripts\cache_topology_features.py:257: pipeline.eval()
scripts\cache_topology_features.py:258: torch.save(pipeline.state_dict(), pipeline_state_path)
```
- 缓存脚本含显式随机种子设置: **True**；保存/加载编码器权重: **True**
- PyTorch 默认 CPU 生成器在每个新进程启动时使用固定默认种子（见 C01 `torch_default_cpu_seed`）。因此“不设种子”不等于“每次不同”；各阶段向量一致性取决于构造编码器前的 RNG 消耗是否完全相同——这是**推断**，需重算抽样验证。
- outputs/ 下的 .pt/.pth 文件（可能是已保存的拓扑编码器权重）: 无

### 拓扑模块关键参数（正则命中，辅助 P7/重建描述子）
```
mambabird\topology\persistence_image.py:20: 单样本单维度: (resolution, resolution) torch.Tensor
mambabird\topology\persistence_image.py:21: 批量多维度:   (B, n_dims, resolution, resolution) torch.Tensor，可直接输入CNN
mambabird\topology\persistence_image.py:42: resolution: int = 32,
mambabird\topology\persistence_image.py:43: sigma: float = 0.15,
mambabird\topology\persistence_image.py:47: persistence_max: float = 3.5,
mambabird\topology\persistence_image.py:54: resolution: 输出图像的边长（输出形状为 resolution × resolution）。
mambabird\topology\persistence_image.py:55: sigma: 高斯核的标准差。建议设置为网格步长的 1~2 倍，
mambabird\topology\persistence_image.py:56: 即 sigma ≈ (birth_max - birth_min) / resolution * 1.5。
mambabird\topology\persistence_image.py:59: persistence_min / persistence_max: 持续时间（persistence）的覆盖范围。
mambabird\topology\persistence_image.py:62: "linear"    → w(p) = p / persistence_max（线性，默认）
mambabird\topology\persistence_image.py:64: "sqrt"      → w(p) = √(p / persistence_max)
mambabird\topology\persistence_image.py:65: "quadratic" → w(p) = (p / persistence_max)²
mambabird\topology\persistence_image.py:75: self.resolution = resolution
mambabird\topology\persistence_image.py:76: self.sigma = sigma
mambabird\topology\persistence_image.py:80: self.persistence_max = persistence_max
mambabird\topology\persistence_image.py:85: # 预计算固定网格（形状均为 (resolution,)）
mambabird\topology\persistence_image.py:88: self._birth_grid = np.linspace(birth_min, birth_max, resolution)
mambabird\topology\persistence_image.py:89: self._persistence_grid = np.linspace(persistence_min, persistence_max, resolution)
mambabird\topology\persistence_image.py:92: self._gaussian_norm = 2.0 * np.pi * (sigma ** 2)
mambabird\topology\persistence_image.py:103: p_norm = np.clip(persistences / max(self.persistence_max, self.eps), 0.0, 1.0)
mambabird\topology\persistence_image.py:116: 核心计算：将单个维度的持续图（n_bars, 2）转换为 (resolution, resolution) numpy 数组。
mambabird\topology\persistence_image.py:122: 形状为 (resolution, resolution) 的持续图像。
mambabird\topology\persistence_image.py:124: image = np.zeros((self.resolution, self.resolution), dtype=np.float64)
mambabird\topology\persistence_image.py:143: # birth_grid:       (resolution, 1)
mambabird\topology\persistence_image.py:145: # diff_b^2:         (resolution, n_bars)
mambabird\topology\persistence_image.py:149: # gaussian_b: (resolution, n_bars), gaussian_p: (resolution, n_bars)
mambabird\topology\persistence_image.py:150: gaussian_b = np.exp(-diff_b_sq / (2.0 * self.sigma ** 2))
mambabird\topology\persistence_image.py:151: gaussian_p = np.exp(-diff_p_sq / (2.0 * self.sigma ** 2))
mambabird\topology\persistence_image.py:153: # 外积 → (resolution, resolution, n_bars)
mambabird\topology\persistence_image.py:157: # 加权求和 → (resolution, resolution)
mambabird\topology\persistence_image.py:161: return image  # (resolution, resolution)
mambabird\topology\persistence_image.py:180: 形状为 (resolution, resolution) 的 torch.FloatTensor。
mambabird\topology\persistence_image.py:207: 形状为 (n_dims, resolution, resolution) 的 Tensor。
mambabird\topology\persistence_image.py:214: images = torch.zeros(n_dims, self.resolution, self.resolution, device=device)
mambabird\topology\persistence_image.py:220: return images  # (n_dims, resolution, resolution)
mambabird\topology\persistence_image.py:238: 形状为 (B, n_dims, resolution, resolution) 的 Tensor。
mambabird\topology\persistence_image.py:247: batch_size, n_dims, self.resolution, self.resolution, device=device
mambabird\topology\persistence_image.py:257: return batch_images  # (B, n_dims, resolution, resolution)
mambabird\topology\persistence_image.py:268: (n_dims, resolution, resolution)
mambabird\topology\persistence_image.py:270: return (n_dims, self.resolution, self.resolution)
mambabird\topology\persistent_homology.py:12: 频谱图 (n_mels, T) → 点云 (T', n_mels)，其中 T' ≤ max_points
mambabird\topology\persistent_homology.py:86: max_points: int,
mambabird\topology\persistent_homology.py:87: n_pca_components: int = 15,  # ← 新增参数
mambabird\topology\persistent_homology.py:96: if n_time_frames > max_points:
mambabird\topology\persistent_homology.py:97: indices = np.linspace(0, n_time_frames - 1, max_points, dtype=int)
mambabird\topology\persistent_homology.py:100: # ← 新增：PCA降维
mambabird\topology\persistent_homology.py:101: if point_cloud.shape[1] > n_pca_components:
mambabird\topology\persistent_homology.py:103: from sklearn.decomposition import PCA
mambabird\topology\persistent_homology.py:104: pca = PCA(n_components=n_pca_components)
mambabird\topology\persistent_homology.py:105: point_cloud = pca.fit_transform(point_cloud)
mambabird\topology\persistent_homology.py:143: diagram: (n_points, 2) 的出生-死亡数组，死亡值可能含 np.inf。
mambabird\topology\persistent_homology.py:147: 处理后的 (n_points, 2) 数组，不含 np.inf。
mambabird\topology\persistent_homology.py:189: max_points: int = 150,
mambabird\topology\persistent_homology.py:203: max_points: 点云降采样后的最大点数。Ripser 的时间复杂度与点数高度相关，
mambabird\topology\persistent_homology.py:228: max_points=max_points,
mambabird\topology\persistent_homology.py:229: n_pca_components=15,  # ← 添加这行
mambabird\topology\persistent_homology.py:239: maxdim=max_homology_dim,
mambabird\topology\persistent_homology.py:274: max_points: int = 150,
mambabird\topology\persistent_homology.py:316: max_points=max_points,
mambabird\topology\pipeline.py:16: Persistence Images: (B, n_dims, resolution, resolution)（GPU Tensor）
mambabird\topology\pipeline.py:100: image_resolution=repr_config.get("resolution", 32),
mambabird\topology\pipeline.py:134: max_points=self.ph_config.get("max_points", 150),
mambabird\topology\pipeline.py:152: 形状为 (B, n_dims, resolution, resolution) 的 GPU Tensor。
mambabird\topology\pipeline.py:167: 形状为 (B, n_dims, resolution, resolution)。
mambabird\topology\registry.py:121: resolution: int = 32,
mambabird\topology\registry.py:122: sigma: float = 0.15,
mambabird\topology\registry.py:126: persistence_max: float = 3.5,
mambabird\topology\registry.py:131: resolution=resolution,
mambabird\topology\registry.py:132: sigma=sigma,
mambabird\topology\registry.py:136: persistence_max=persistence_max,
mambabird\topology\registry.py:148: 返回: (n_dims, resolution, resolution)
mambabird\topology\registry.py:163: 返回: (B, n_dims, resolution, resolution)
mambabird\topology\registry.py:182: 输出形状: (n_dims, n_landscapes, resolution)
mambabird\topology\registry.py:225: 输出形状: (n_dims, resolution)
mambabird\topology\registry.py:255: config={"resolution": 32, "sigma": 0.15, ...}
mambabird\topology\topology_encoder.py:12: 输入:  (B, n_dims, resolution, resolution)
mambabird\topology\topology_encoder.py:14: resolution = 持续图像边长（如32）
mambabird\topology\topology_encoder.py:22: LayerNorm → 稳定后续融合
mambabird\topology\topology_encoder.py:68: 输入：  (B, n_homology_dims, image_resolution, image_resolution)
mambabird\topology\topology_encoder.py:75: image_resolution: int = 32,
```

## C11 拓扑特征类别信息诊断（kNN / 噪声代理）
**状态: UNKNOWN** — kNN 门槛通过且代理 R² 未超阈值；但“同录音不同裁剪相似度”部分尚未测，无法宣告通过 D0

按 filename 映射对齐后可用样本 M=24442（剔除缺失映射/全零行）。**仅用 filename 对齐，不使用行号。**
本节是 D0 诊断的**只读部分**：kNN 同类率（含排除同录音者）与廉价噪声代理回归。“同一录音不同裁剪相似度”需重算音频，留待阶段 1b。以下阈值（1.5×基线、R²<0.5）来自交接文档的**设计提案**，不是已验证标准。

### kNN 同类率（余弦，留一；查询 8000 个，候选为全部 24442 个；耗时 4.4s）
| 变体 | 观测同类率 | 95% bootstrap CI | 随机基线(解析) | 观测/基线 | 是否满足 ≥1.5× 且 CI 下界>基线 |
|---|---|---|---|---|---|
| plain_k1 | 0.0229 | [0.0196, 0.0260] | 0.0129 | 1.78 | 通过 |
| plain_k5 | 0.0229 | [0.0209, 0.0250] | 0.0129 | 1.77 | 通过 |
| excl_k1 | 0.0217 | [0.0186, 0.0250] | 0.0126 | 1.73 | 通过 |
| excl_k5 | 0.0220 | [0.0203, 0.0240] | 0.0126 | 1.75 | 通过 |
- plain：近邻可来自同一录音者；excl：近邻**排除**同一 author（排除录音者/设备/地点相关的捷径）。
- 参考：最大类占比 0.0205；类别数 182。

### 廉价噪声代理回归（ridge，固定 80/20 分割）
| 代理变量 | 拓扑向量→代理 R²(ridge) | 类别均值→代理 R²(对照) | R²≥0.5? |
|---|---|---|---|
| rating(Xeno-canto 质量评分) | 0.0281 | 0.0233 | 否 |
| log(音频文件字节数) | 0.0744 | 0.1076 | 否 |
说明：这些代理很粗糙（rating 是人工质量分，文件大小混杂时长/码率）。真正的噪声代理（RMS、谱平坦度、底噪能量）需读音频，留待阶段 1b。

## C12 LogMel 统计（P8 前置）
**状态: WARN** — 频带间均值极差≈全局标准差的 3.35 倍，输入未标准化且量级较大，值得做对照实验（尚未实验）

LogMel 配置（来源: v2_logmel_audiomamba.yaml 的 frontend 段）: `{'type': 'logmel', 'n_mels': 128, 'n_fft': 1024, 'hop_length': 320, 'win_length': 1024, 'fmin': 0, 'fmax': 16000}`；sample_rate=32000；clip=5.0s（160000 采样点）
LogMelFrontend 构造签名: `LogMelFrontend(self, frontend_config: Dict[str, Any], sample_rate: int) -> None`
使用的前端: **torchaudio 复现（⚠ 非项目前端；按 power=2.0 + AmplitudeToDB('power') 假设）**

成功 64 条（失败 0）；取训练划分（重建）前 64 条的**前 5.0 秒**，仅作统计，未使用 val/test。
| 统计量 | 值 |
|---|---|
| 全局均值 / 标准差 (dB) | -24.21 / 22.59 |
| 1% / 50% / 99% 分位 (dB) | -100.00 / -21.09 / 16.23 |
| 单样本 min 的均值 / max 的均值 | -100.00 / 26.50 |
| 逐频带均值：最小 / 最大 / 极差 | -95.74 / -20.16 / 75.59 |
| 逐频带帧内标准差：最小 / 最大 | 6.60 / 10.72 |
| 频带均值极差 / 全局标准差 | 3.35 |
| 样本间频带均值的标准差（跨录音增益差异）均值 | 16.85 |
逐频带统计已写入 `logmel_band_stats.csv`。
解读：统计量只能说明输入是否存在跨频带的巨大尺度差异；是否值得标准化，必须通过“同一模型、同种子、仅差标准化”的独立小实验判定（统计量只用 train 集）。

## C13 配置与训练代码关键参数
**状态: INFO** — 解析 28 个配置；训练代码关键语句已列出

### 各配置中的关键参数（按末级键名匹配）

**configs\backbone\cnn\efficientnet.yaml**
| 键路径 | 值 |
|---|---|
| backbone.num_classes | 182 |

**configs\backbone\cnn\mobilenet.yaml**
| 键路径 | 值 |
|---|---|
| backbone.num_classes | 182 |

**configs\backbone\cnn\resnet.yaml**
| 键路径 | 值 |
|---|---|
| backbone.num_classes | 182 |

**configs\backbone\mamba\mamba.yaml**
| 键路径 | 值 |
|---|---|
| backbone.d_model | 256 |
| backbone.n_layers | 8 |
| backbone.d_state | 16 |
| backbone.d_conv | 4 |
| backbone.expand_factor | 2 |
| backbone.num_classes | 182 |

**configs\backbone\transformer\ast.yaml**
| 键路径 | 值 |
|---|---|
| backbone.num_classes | 182 |

**configs\backbone\transformer\vit.yaml**
| 键路径 | 值 |
|---|---|
| backbone.num_classes | 182 |

**configs\data\augmentation.yaml**
| 键路径 | 值 |
|---|---|
| (无) |  |

**configs\data\birdclef2024.yaml**
| 键路径 | 值 |
|---|---|
| audio.sample_rate | 32000 |
| audio.clip_duration | 5.0 |
| split.train_ratio | 0.8 |
| split.val_ratio | 0.1 |
| split.test_ratio | 0.1 |
| dataloader.batch_size | 32 |
| dataloader.num_workers | 4 |

**configs\distill\kd_config.yaml**
| 键路径 | 值 |
|---|---|
| distillation.epochs | 50 |

**configs\experiments\exp01_mcaf_vs_logmel.yaml**
| 键路径 | 值 |
|---|---|
| (无) |  |

**configs\experiments\exp02_topology_ablation.yaml**
| 键路径 | 值 |
|---|---|
| (无) |  |

**configs\experiments\exp03_multi_backbone_compare.yaml**
| 键路径 | 值 |
|---|---|
| (无) |  |

**configs\experiments\exp04_compression_pipeline.yaml**
| 键路径 | 值 |
|---|---|
| (无) |  |

**configs\experiments\v1_logmel_resnet18.yaml**
| 键路径 | 值 |
|---|---|
| data.sample_rate | 32000 |
| data.clip_duration | 5.0 |
| data.split.train_ratio | 0.8 |
| data.split.val_ratio | 0.1 |
| data.split.test_ratio | 0.1 |
| data.dataloader.batch_size | 32 |
| data.dataloader.num_workers | 4 |
| frontend.n_mels | 128 |
| frontend.n_fft | 1024 |
| frontend.hop_length | 320 |
| frontend.win_length | 1024 |
| frontend.fmin | 0 |
| frontend.fmax | 16000 |
| backbone.num_classes | -1 |
| train.epochs | 30 |
| train.optimizer.learning_rate | 0.001 |
| train.optimizer.weight_decay | 0.0001 |

**configs\experiments\v2_fixed_input_proj.yaml**
| 键路径 | 值 |
|---|---|
| data.sample_rate | 32000 |
| data.clip_duration | 5.0 |
| data.split.train_ratio | 0.8 |
| data.split.val_ratio | 0.1 |
| data.split.test_ratio | 0.1 |
| data.dataloader.batch_size | 8 |
| data.dataloader.num_workers | 0 |
| frontend.n_mels | 128 |
| frontend.n_fft | 1024 |
| frontend.hop_length | 320 |
| frontend.win_length | 1024 |
| frontend.fmin | 0 |
| frontend.fmax | 16000 |
| backbone.d_model | 128 |
| backbone.n_layers | 4 |
| backbone.d_state | 16 |
| backbone.d_conv | 4 |
| backbone.expand_factor | 2 |
| backbone.num_classes | -1 |
| train.epochs | 30 |
| train.optimizer.learning_rate | 0.0003 |
| train.optimizer.weight_decay | 0.0001 |
| train.mixed_precision | False |

**configs\experiments\v2_logmel_audiomamba.yaml**
| 键路径 | 值 |
|---|---|
| data.sample_rate | 32000 |
| data.clip_duration | 5.0 |
| data.split.train_ratio | 0.8 |
| data.split.val_ratio | 0.1 |
| data.split.test_ratio | 0.1 |
| data.dataloader.batch_size | 8 |
| data.dataloader.num_workers | 0 |
| frontend.n_mels | 128 |
| frontend.n_fft | 1024 |
| frontend.hop_length | 320 |
| frontend.win_length | 1024 |
| frontend.fmin | 0 |
| frontend.fmax | 16000 |
| backbone.d_model | 128 |
| backbone.n_layers | 4 |
| backbone.d_state | 16 |
| backbone.d_conv | 4 |
| backbone.expand_factor | 2 |
| backbone.num_classes | -1 |
| train.epochs | 30 |
| train.optimizer.learning_rate | 0.0003 |
| train.optimizer.weight_decay | 0.0001 |
| train.mixed_precision | False |

**configs\experiments\v4_topology_fusion.yaml**
| 键路径 | 值 |
|---|---|
| data.sample_rate | 32000 |
| data.clip_duration | 5.0 |
| data.split.train_ratio | 0.8 |
| data.split.val_ratio | 0.1 |
| data.split.test_ratio | 0.1 |
| data.dataloader.batch_size | 32 |
| data.dataloader.num_workers | 4 |
| frontend.n_mels | 128 |
| frontend.n_fft | 1024 |
| frontend.hop_length | 320 |
| frontend.win_length | 1024 |
| frontend.fmin | 0 |
| frontend.fmax | 16000 |
| backbone.d_model | 128 |
| backbone.n_layers | 4 |
| backbone.d_state | 16 |
| backbone.d_conv | 4 |
| backbone.expand_factor | 2 |
| backbone.num_classes | -1 |
| model.use_topology | True |
| model.v2_checkpoint_path | experiments/v2_logmel_audiomamba_20260622_153310/checkpoints/best.pt |
| model.fusion.dropout | 0.2 |
| topology.cache_dir | outputs/topology_cache |
| train.epochs | 30 |
| train.optimizer.learning_rate | 0.001 |
| train.optimizer.weight_decay | 0.0001 |
| train.mixed_precision | False |

**configs\frontend\leaf.yaml**
| 键路径 | 值 |
|---|---|
| frontend.sample_rate | 32000 |

**configs\frontend\logmel.yaml**
| 键路径 | 值 |
|---|---|
| frontend.n_mels | 128 |
| frontend.n_fft | 1024 |
| frontend.hop_length | 320 |
| frontend.win_length | 1024 |
| frontend.fmin | 0 |
| frontend.fmax | 16000 |

**configs\frontend\mcaf.yaml**
| 键路径 | 值 |
|---|---|
| frontend.sample_rate | 32000 |

**configs\quantize\pruning.yaml**
| 键路径 | 值 |
|---|---|
| (无) |  |

**configs\quantize\qat.yaml**
| 键路径 | 值 |
|---|---|
| (无) |  |

**configs\topology\meta_controller.yaml**
| 键路径 | 值 |
|---|---|
| meta_controller.rl.learning_rate | 0.0003 |

**configs\topology\persistent_homology.yaml**
| 键路径 | 值 |
|---|---|
| (无) |  |

**configs\topology\topo_loss.yaml**
| 键路径 | 值 |
|---|---|
| (无) |  |

**configs\topology\topology_v3.yaml**
| 键路径 | 值 |
|---|---|
| (无) |  |

**configs\train\base_train.yaml**
| 键路径 | 值 |
|---|---|
| train.epochs | 100 |
| train.optimizer.learning_rate | 0.001 |
| train.optimizer.weight_decay | 0.0001 |
| train.mixed_precision | True |

**configs\train\bilevel_train.yaml**
| 键路径 | 值 |
|---|---|
| bilevel_train.inner_loop.optimizer | adamw |
| bilevel_train.inner_loop.learning_rate | 0.001 |
| bilevel_train.outer_loop.optimizer | ppo |
| bilevel_train.outer_loop.learning_rate | 0.0003 |

### V2 vs V4 配置差异（逐键）
| 键 | V2 | V4 |
|---|---|---|
| data.dataloader.batch_size | 8 | 32 |
| data.dataloader.num_workers | 0 | 4 |
| data.train_random_crop | True | <缺> |
| experiment.description | V2修复重跑：input_proj 进入优化器后的 AudioMamba 基线 | V4: AudioMamba + TopologyEmbedding 特征级融合 |
| experiment.name | v2_fixed_input_proj | v4_topology_fusion |
| model.audio_embed_dim | <缺> | 128 |
| model.fusion.dropout | <缺> | 0.2 |
| model.fusion.hidden_dim | <缺> | 256 |
| model.topology_dim | <缺> | 128 |
| model.type | <缺> | topology_fusion |
| model.use_topology | <缺> | True |
| model.v2_checkpoint_path | <缺> | experiments/v2_logmel_audiomamba_20260622_153310/checkpoints/best.pt |
| topology.cache_dir | <缺> | outputs/topology_cache |
| topology.config_path | <缺> | configs/topology/topology_v3.yaml |
| topology.enabled | <缺> | True |
| train.optimizer.learning_rate | 0.0003 | 0.001 |

### 训练代码关键语句（正则命中，完整列表见 `static_grep_trainer.txt`）

**优化器构建/参数登记**（19 处，显示前 25）
```
mambabird\trainer\base_trainer.py:9: 原代码使用 `torch.optim.lr_scheduler._LRScheduler` 作为类型标注，
mambabird\trainer\base_trainer.py:119: self.optimizer = self._build_optimizer()
mambabird\trainer\base_trainer.py:145: def _build_optimizer(self) -> torch.optim.Optimizer:
mambabird\trainer\base_trainer.py:146: """根据配置构建优化器（V1仅支持AdamW，未来可扩展注册器模式）。"""
mambabird\trainer\base_trainer.py:148: optimizer_type = opt_cfg.get("type", "adamw").lower()
mambabird\trainer\base_trainer.py:150: if optimizer_type == "adamw":
mambabird\trainer\base_trainer.py:151: return torch.optim.AdamW(
mambabird\trainer\base_trainer.py:152: self.model.parameters(),
mambabird\trainer\base_trainer.py:166: model_ids = {id(p) for p in self.model.parameters()}
mambabird\trainer\base_trainer.py:167: opt_ids = {id(p) for g in self.optimizer.param_groups for p in g["params"]}
mambabird\trainer\base_trainer.py:189: 【修复说明】返回类型标注由私有API `torch.optim.lr_scheduler._LRScheduler`
mambabird\trainer\base_trainer.py:199: return torch.optim.lr_scheduler.CosineAnnealingLR(
mambabird\trainer\base_trainer.py:238: torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip_norm)
mambabird\trainer\base_trainer.py:316: model_ids = {id(p) for p in self.model.parameters()}
mambabird\trainer\base_trainer.py:317: opt_ids = {id(p) for g in self.optimizer.param_groups for p in g["params"]}
mambabird\trainer\topology_fusion_trainer.py:42: 其余方法（fit / save_checkpoint / _build_optimizer / _build_scheduler）
mambabird\trainer\topology_fusion_trainer.py:168: torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip_norm)
scripts\extract_topology_features.py:244: total_params = sum(p.numel() for p in encoder.parameters())
scripts\validate_real_topology.py:502: total_params = sum(p.numel() for p in encoder.parameters())
```

**是否有预热前向(dummy/warm)**（0 处，显示前 25）
```
(无命中)
```

**调度器**（15 处，显示前 25）
```
mambabird\trainer\base_trainer.py:9: 原代码使用 `torch.optim.lr_scheduler._LRScheduler` 作为类型标注，
mambabird\trainer\base_trainer.py:121: self.scheduler = self._build_scheduler()
mambabird\trainer\base_trainer.py:185: def _build_scheduler(self) -> Optional[Any]:
mambabird\trainer\base_trainer.py:189: 【修复说明】返回类型标注由私有API `torch.optim.lr_scheduler._LRScheduler`
mambabird\trainer\base_trainer.py:192: scheduler_cfg = self.train_config.get("scheduler", {})
mambabird\trainer\base_trainer.py:193: scheduler_type = scheduler_cfg.get("type", None)
mambabird\trainer\base_trainer.py:195: if scheduler_type is None:
mambabird\trainer\base_trainer.py:197: if scheduler_type == "cosine_annealing":
mambabird\trainer\base_trainer.py:199: return torch.optim.lr_scheduler.CosineAnnealingLR(
mambabird\trainer\base_trainer.py:202: raise ValueError(f"未支持的学习率调度器类型: {scheduler_type}")
mambabird\trainer\base_trainer.py:254: if self.scheduler is not None:
mambabird\trainer\base_trainer.py:255: self.scheduler.step()
mambabird\trainer\topology_fusion_trainer.py:42: 其余方法（fit / save_checkpoint / _build_optimizer / _build_scheduler）
mambabird\trainer\topology_fusion_trainer.py:185: if self.scheduler is not None:
mambabird\trainer\topology_fusion_trainer.py:186: self.scheduler.step()
```

**混合精度/梯度裁剪**（10 处，显示前 25）
```
mambabird\trainer\base_trainer.py:15: 原配置文件中 mixed_precision: true 从未被实际使用，现实现自动混合精度
mambabird\trainer\base_trainer.py:124: # 仅在CUDA可用且配置开启mixed_precision时启用，CPU上AMP收益有限且兼容性较差，
mambabird\trainer\base_trainer.py:126: self.use_amp = bool(self.train_config.get("mixed_precision", False)) and self.device.type == "cuda"
mambabird\trainer\base_trainer.py:127: self.grad_scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)
mambabird\trainer\base_trainer.py:229: with torch.cuda.amp.autocast(enabled=self.use_amp):
mambabird\trainer\base_trainer.py:238: torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip_norm)
mambabird\trainer\base_trainer.py:284: with torch.cuda.amp.autocast(enabled=self.use_amp):
mambabird\trainer\topology_fusion_trainer.py:159: with torch.amp.autocast("cuda", enabled=self.use_amp):
mambabird\trainer\topology_fusion_trainer.py:168: torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip_norm)
mambabird\trainer\topology_fusion_trainer.py:212: with torch.amp.autocast("cuda", enabled=self.use_amp):
```

**最佳模型选择**（24 处，显示前 25）
```
mambabird\trainer\base_trainer.py:140: self.best_val_accuracy = 0.0
mambabird\trainer\base_trainer.py:325: "best_val_accuracy": self.best_val_accuracy,
mambabird\trainer\base_trainer.py:336: def save_checkpoint(self, epoch: int, is_best: bool = False) -> None:
mambabird\trainer\base_trainer.py:342: is_best: 是否为当前验证集表现最优的模型（若是，额外保存为 best.pt）。
mambabird\trainer\base_trainer.py:348: "best_val_accuracy": self.best_val_accuracy,
mambabird\trainer\base_trainer.py:358: if is_best:
mambabird\trainer\base_trainer.py:359: best_ckpt_path = self.checkpoint_dir / "best.pt"
mambabird\trainer\base_trainer.py:393: is_best = val_metrics["accuracy"] > self.best_val_accuracy
mambabird\trainer\base_trainer.py:394: if is_best:
mambabird\trainer\base_trainer.py:395: self.best_val_accuracy = val_metrics["accuracy"]
mambabird\trainer\base_trainer.py:397: if (epoch + 1) % save_interval == 0 or is_best or (epoch == total_epochs - 1):
mambabird\trainer\base_trainer.py:398: self.save_checkpoint(epoch, is_best=is_best)
mambabird\trainer\base_trainer.py:403: logger.info(f"训练完成。最优验证集准确率: {self.best_val_accuracy:.4f}")
scripts\train_resnet.py:11: 4. 自动保存验证集表现最优的模型（best.pt）。
scripts\train_resnet.py:105: checkpoint_path: best.pt 的文件路径。
scripts\train_resnet.py:148: print(f"  最优模型路径: {experiment_dir / 'checkpoints' / 'best.pt'}")
scripts\train_resnet.py:219: f"训练完成。训练过程中最优验证集准确率: {trainer.best_val_accuracy:.4f}"
scripts\train_resnet.py:223: best_checkpoint_path = experiment_dir / "checkpoints" / "best.pt"
scripts\train_resnet.py:225: logger.info("正在加载最优模型(best.pt)进行最终评估 ...")
scripts\train_resnet.py:235: "未找到 best.pt，可能训练epoch数过少导致未触发最优模型保存逻辑。"
scripts\train_topology_fusion.py:268: found_ckpts.extend(d.rglob("best.pt"))
scripts\train_topology_fusion.py:312: logger.info(f"训练完成。最优验证集准确率: {trainer.best_val_accuracy:.4f}")
scripts\train_topology_fusion.py:315: best_ckpt = experiment_dir / "checkpoints" / "best.pt"
scripts\train_topology_fusion.py:317: logger.info("正在用 best.pt 进行最终评估 ...")
```

**随机种子**（30 处，显示前 25）
```
mambabird\trainer\reproducibility.py:27: def set_seed(seed: int, deterministic: bool = True) -> None:
mambabird\trainer\reproducibility.py:32: seed: 随机种子数值。
mambabird\trainer\reproducibility.py:36: random.seed(seed)
mambabird\trainer\reproducibility.py:37: np.random.seed(seed)
mambabird\trainer\reproducibility.py:38: torch.manual_seed(seed)
mambabird\trainer\reproducibility.py:39: torch.cuda.manual_seed_all(seed)
scripts\cache_topology_features.py:68: SEED = 42
scripts\cache_topology_features.py:217: torch.manual_seed(SEED)
scripts\cache_topology_features.py:218: np.random.seed(SEED)
scripts\cache_topology_features.py:220: torch.cuda.manual_seed_all(SEED)
scripts\cache_topology_features.py:221: print(f"  随机种子已固定: {SEED}")
scripts\debug_topology.py:525: np.random.seed(42)
scripts\debug_topology.py:804: np.random.seed(42)
scripts\train.py:29: from mambabird.trainer.reproducibility import save_git_commit_hash, set_seed  # noqa: E402
scripts\train.py:89: random_seed = exp_cfg.get("random_seed", 42)
scripts\train.py:90: set_seed(random_seed, deterministic=True)
scripts\train.py:91: logger.info(f"已固定随机种子: {random_seed}")
scripts\train_resnet.py:43: from mambabird.trainer.reproducibility import save_git_commit_hash, set_seed  # noqa: E402
scripts\train_resnet.py:174: random_seed = exp_cfg.get("random_seed", 42)
scripts\train_resnet.py:175: set_seed(random_seed, deterministic=True)
scripts\train_resnet.py:176: logger.info(f"已固定随机种子: {random_seed}")
scripts\train_topology_fusion.py:45: from mambabird.trainer.reproducibility import save_git_commit_hash, set_seed
scripts\train_topology_fusion.py:210: random_seed = config["experiment"].get("random_seed", 42)
scripts\train_topology_fusion.py:211: set_seed(random_seed, deterministic=True)
scripts\train_topology_fusion.py:212: logger.info(f"随机种子: {random_seed}")
```

**加载权重**（6 处，显示前 25）
```
mambabird\models\topology_fusion.py:276: missing, unexpected = audio_encoder.load_state_dict(
mambabird\models\topology_fusion.py:277: backbone_state, strict=False
scripts\cache_topology_features.py:252: pipeline.load_state_dict(torch.load(pipeline_state_path, map_location="cpu"))
scripts\evaluate.py:101: model.load_state_dict(checkpoint["model_state_dict"])
scripts\train_resnet.py:113: model.load_state_dict(checkpoint["model_state_dict"])
scripts\train_topology_fusion.py:319: model.load_state_dict(checkpoint["model_state_dict"])
```

**drop_last / shuffle**（0 处，显示前 25）
```
(无命中)
```

`BaseTrainer._build_optimizer` 原文（第 145-156 行）:
```python
    def _build_optimizer(self) -> torch.optim.Optimizer:
        """根据配置构建优化器（V1仅支持AdamW，未来可扩展注册器模式）。"""
        opt_cfg = self.train_config["optimizer"]
        optimizer_type = opt_cfg.get("type", "adamw").lower()

        if optimizer_type == "adamw":
            return torch.optim.AdamW(
                self.model.parameters(),
                lr=opt_cfg["learning_rate"],
                weight_decay=opt_cfg.get("weight_decay", 0.0),
            )
        raise ValueError(f"未支持的优化器类型: {optimizer_type}")
```

`BaseTrainer.__init__`（第 40-44 行）中与构建顺序相关的行（按源码顺序）:
```
(无)
```

## 附录：本次写入的文件

见报告目录；`report.md` 与 `report.json` 在写入时生成。