# -*- coding: utf-8 -*-
"""模型适配器包：统一推理接口，各自保留独立预处理。

- MambaAdapter   : M0 / A42 / B42（LogMel 在模型内部）
- PerchMLPAdapter: Perch ONNX(1536) → MLP 头
- FusionAdapter  : A42 Mamba(128) + Perch ONNX(1536) → 门控融合头
- orchestrator   : 多模型比较调度
"""
from .mamba import MambaAdapter  # noqa: F401
from .perch import PerchMLPAdapter  # noqa: F401
from .fusion import FusionAdapter  # noqa: F401
