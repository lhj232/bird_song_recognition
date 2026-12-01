"""多模型服务：按名加载 V1 ResNet18 / V2 AudioMamba / Mamba+拓扑，并支持对比推理。

设计原则：
    1. 不重新实现预处理：复用原项目的 build_frontend / build_backbone /
       build_label_mapping / BirdSoundClassifier。
    2. 显式校验：任一模型加载失败只影响该模型，不影响其它模型与服务。
    3. 长音频滑窗：5s 窗口、2.5s 步长，末窗覆盖结尾，逐窗 softmax 概率取平均。
    4. 对比推理：对同一音频依次用多个模型推理，返回并排结果。
    5. V2 AudioMamba 使用 legacy_audiomamba.LegacyAudioMambaBackbone 构建，
       与训练 checkpoint 完全对齐；其余模型走 bird_sound_classifier 通用路径。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from time import perf_counter as _perf_counter
from typing import Any, Optional

import numpy as np

_WEB_APP_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_WEB_APP_ROOT))
sys.path.insert(0, str(_WEB_APP_ROOT.parent))


def _load_model_config():
    cfg_path = _WEB_APP_ROOT / "model_config.py"
    spec = importlib.util.spec_from_file_location("model_config", cfg_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载模型配置文件: {cfg_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_model_cfg = _load_model_config()


class SingleModel:
    """单个已加载模型的状态与推理能力。"""

    def __init__(self, name: str, cfg: dict) -> None:
        self.name = name
        self.cfg = cfg
        self.display_name: str = cfg.get("display_name", name)
        self.loaded: bool = False
        self.load_error: Optional[str] = None
        self.model: Any = None
        self.device: str = "cpu"
        self.num_classes: int = 0
        self.idx_to_label: dict[int, str] = {}
        self.sample_rate: int = 32000
        self.clip_duration: float = 5.0
        self.checkpoint_path: Optional[str] = None
        self._topology_cache_dir: Optional[str] = None
        self._use_topology: bool = False
        self._topology_cache = None  # 延迟初始化
        # ---- 2026-11-25 阶段2：适配器与注册元数据 ----
        self._adapter: Any = None
        self.family: str = str(cfg.get("family") or "")
        self.n_params: int = int(cfg.get("n_params") or 0)
        self.size_mb: float = float(cfg.get("size_mb") or 0.0)
        self.lazy: bool = bool(cfg.get("lazy", False))
        self.weights_loaded: bool = False

    def _get_topology_cache(self):
        if self._topology_cache is not None:
            return self._topology_cache
        if not self._topology_cache_dir:
            return None
        try:
            from mambabird.data.topology_cache import TopologyCache
            self._topology_cache = TopologyCache(cache_dir=self._topology_cache_dir)
            return self._topology_cache
        except Exception as e:  # noqa: BLE001
            self.load_error = (self.load_error or "") + f" | topology cache 加载失败: {e}"
            return None

    # ---------------- 加载 ----------------
    def load(self) -> bool:
        self.load_error = None
        try:
            self._do_load()
            self.loaded = True
            return True
        except Exception as e:  # noqa: BLE001
            self.loaded = False
            self.load_error = f"{type(e).__name__}: {e}"
            return False

    def _do_load(self) -> None:
        import torch
        import yaml

        ckpt_path = Path(self.cfg["checkpoint"])
        yaml_path = Path(self.cfg["experiment_yaml"])
        metadata_path = Path(self.cfg["metadata_csv"])

        if not ckpt_path.is_file():
            raise FileNotFoundError(f"checkpoint 不存在: {ckpt_path}")
        if not yaml_path.is_file():
            raise FileNotFoundError(f"实验 YAML 不存在: {yaml_path}")
        if not metadata_path.is_file():
            raise FileNotFoundError(f"metadata 不存在: {metadata_path}")

        from mambabird.backbone.registry import build_backbone
        from mambabird.frontend.registry import build_frontend
        from mambabird.trainer.base_trainer import BirdSoundClassifier
        from mambabird.data.preprocessing.label_parser import build_label_mapping

        with yaml_path.open("r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        data_cfg = config["data"]
        frontend_cfg = config["frontend"]
        backbone_cfg = dict(config["backbone"])

        self.sample_rate = int(data_cfg["sample_rate"])
        self.clip_duration = float(data_cfg["clip_duration"])

        label_to_idx, idx_to_label = build_label_mapping(
            metadata_csv=metadata_path,
            label_column=data_cfg["label_column"],
        )
        self.idx_to_label = idx_to_label
        num_classes = len(label_to_idx)
        self.num_classes = num_classes

        build_kind = self.cfg.get("build", "bird_sound_classifier")

        # ---- 阶段2：Perch / Fusion 采用懒加载适配器（启动时不加载权重）----
        if build_kind in ("perch_mlp", "perch_fusion"):
            self._init_lazy_adapter(build_kind, metadata_path, yaml_path)
            return

        if build_kind == "bird_sound_classifier":
            backbone_cfg["num_classes"] = num_classes
            frontend = build_frontend(frontend_cfg, sample_rate=self.sample_rate)
            backbone = build_backbone(backbone_cfg)
            model = BirdSoundClassifier(frontend=frontend, backbone=backbone)

        elif build_kind == "legacy_audiomamba":
            # V2：使用与训练 checkpoint 完全对齐的 LegacyAudioMambaBackbone
            from backend.services.legacy_audiomamba import LegacyAudioMambaBackbone

            backbone_cfg["num_classes"] = num_classes
            backbone_cfg["n_mels"] = int(frontend_cfg["n_mels"])
            frontend = build_frontend(frontend_cfg, sample_rate=self.sample_rate)
            backbone = LegacyAudioMambaBackbone(backbone_cfg)
            model = BirdSoundClassifier(frontend=frontend, backbone=backbone)

        elif build_kind == "topology_fusion":
            from mambabird.models.topology_fusion import build_topology_fusion_model
            import yaml as _yaml

            with yaml_path.open("r", encoding="utf-8") as f:
                full_cfg = _yaml.safe_load(f)

            full_cfg.setdefault("model", {})
            full_cfg["model"]["num_classes"] = num_classes
            full_cfg["model"]["v2_checkpoint_path"] = None  # 禁用 V2 预加载
            full_cfg["model"]["use_topology"] = bool(self.cfg.get("extra", {}).get("use_topology", True))

            model = build_topology_fusion_model(config=full_cfg, num_classes=num_classes)

            cache_dir = self.cfg.get("extra", {}).get("topology_cache_dir")
            self._topology_cache_dir = cache_dir
            self._use_topology = bool(self.cfg.get("extra", {}).get("use_topology", True))

            device_str = _model_cfg.DEVICE
            if device_str == "auto":
                device_str = "cuda" if torch.cuda.is_available() else "cpu"
            device = torch.device(device_str)
            ckpt = torch.load(str(ckpt_path), map_location=device)
            if "model_state_dict" not in ckpt:
                raise KeyError("checkpoint 中缺少 'model_state_dict' 键")
            state_dict = ckpt["model_state_dict"]

            # 只过滤掉模型中不存在的冗余 key（_input_proj / input_proj 是训练时的别名冗余），
            # 其余 key 原样保留，strict=True 加载。
            model_keys = set(model.state_dict().keys())
            filtered = {k: v for k, v in state_dict.items() if k in model_keys}
            dropped = set(state_dict.keys()) - model_keys

            if dropped:
                print(f"[v4_fusion] 忽略 {len(dropped)} 个模型不存在的冗余 key: {sorted(dropped)[:6]}")
            missing = model_keys - set(filtered.keys())
            if missing:
                print(f"[v4_fusion] 仍缺少 {len(missing)} 个 key: {sorted(missing)[:6]}")

            # 显式 strict=True：只要还有 missing 就会报错，不会被静默吞掉
            model.load_state_dict(filtered, strict=True)
            model.to(device)
            model.eval()

            out_dim = self._infer_output_dim(model)
            if out_dim != num_classes:
                raise ValueError(f"模型输出维度({out_dim})与标签数量({num_classes})不一致")

            self.model = model
            self.device = str(device)
            self.checkpoint_path = str(ckpt_path)
            return

        elif build_kind == "v5_m0":
            # V5-M0-SpecAug：M0 AudioMamba + SpecAugment（无 LNRF）
            # 只做构造；权重由下面的公共路径以 strict=True 加载（52 个张量）
            from mambabird.v5.specaugment import SpecAugModel

            model = SpecAugModel(config, num_classes=num_classes)

        elif build_kind == "v5_fa2":
            # V5 FA-2 / LNRF：由独立部署适配层构建，权重走下面的公共加载路径（strict=True）
            from mambabird.v5.deploy import build_fa2_model

            model = build_fa2_model(yaml_path, num_classes=num_classes)

        elif build_kind == "custom":
            raise NotImplementedError(
                f"模型 {self.name} 的 build='custom' 尚未实现，请补构建逻辑。"
            )
        else:
            raise ValueError(f"未知 build 类型: {build_kind}")

        device_str = _model_cfg.DEVICE
        if device_str == "auto":
            device_str = "cuda" if torch.cuda.is_available() else "cpu"
        device = torch.device(device_str)
        checkpoint = torch.load(str(ckpt_path), map_location=device)
        if "model_state_dict" not in checkpoint:
            raise KeyError("checkpoint 中缺少 'model_state_dict' 键")
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        model.eval()

        out_dim = self._infer_output_dim(model)
        if out_dim != num_classes:
            raise ValueError(
                f"模型输出维度({out_dim})与标签数量({num_classes})不一致。"
            )

        self.model = model
        self.device = str(device)
        self.checkpoint_path = str(ckpt_path)
        # ---- 阶段2：Mamba 系统一包装（仅格式归一，计算逻辑不变）----
        if build_kind in ("v5_m0", "v5_fa2"):
            from backend.services.adapters import MambaAdapter

            self._adapter = MambaAdapter(
                self.name, self.display_name, self.model, self.device,
                self.idx_to_label, self.sample_rate,
                n_params=self.n_params, size_mb=self.size_mb,
                window_s=_model_cfg.WINDOW_SECONDS, hop_s=_model_cfg.HOP_SECONDS,
            )
            self.weights_loaded = True

    # ---------------- 阶段2：懒加载适配器初始化 ----------------
    def _init_lazy_adapter(self, build_kind: str, metadata_path: Path, yaml_path: Path) -> None:
        import json

        from backend.services.adapters import FusionAdapter, PerchMLPAdapter

        label_map = _WEB_APP_ROOT.parent / "outputs" / "v6_perch_fusion" / "features" / "label_map.json"
        if label_map.is_file():
            codes = json.loads(label_map.read_text(encoding="utf-8"))
            self.idx_to_label = {i: c for i, c in enumerate(codes)}
            self.num_classes = len(codes)
        else:
            import yaml as _yaml

            from mambabird.data.preprocessing.label_parser import build_label_mapping

            with yaml_path.open("r", encoding="utf-8") as f:
                _cfg = _yaml.safe_load(f)
            l2i, self.idx_to_label = build_label_mapping(
                metadata_csv=metadata_path, label_column=_cfg["data"]["label_column"])
            self.num_classes = len(l2i)

        self.sample_rate = 32000
        extra = self.cfg.get("extra") or {}
        onnx_path = extra.get("onnx_path")
        if not onnx_path:
            raise KeyError(f"模型 {self.name} 缺少 extra.onnx_path")

        if build_kind == "perch_mlp":
            self._adapter = PerchMLPAdapter(
                self.name, self.display_name, self.cfg["checkpoint"], onnx_path,
                self.idx_to_label, self.sample_rate,
                n_params=self.n_params, size_mb=self.size_mb,
                window_s=_model_cfg.WINDOW_SECONDS, hop_s=_model_cfg.HOP_SECONDS,
            )
        else:
            if not extra.get("mamba_checkpoint"):
                raise KeyError(f"模型 {self.name} 缺少 extra.mamba_checkpoint（Fusion 的 A42 分支）")
            self._adapter = FusionAdapter(
                self.name, self.display_name, self.cfg["checkpoint"], onnx_path,
                extra["mamba_checkpoint"], yaml_path, self.idx_to_label,
                expected_mamba_sha256=extra.get("mamba_checkpoint_sha256"),
                sample_rate=self.sample_rate,
                n_params=self.n_params, size_mb=self.size_mb,
                window_s=_model_cfg.WINDOW_SECONDS, hop_s=_model_cfg.HOP_SECONDS,
            )

        self.loaded = True        # 注册项可用（权重在首次推理时加载）
        self.weights_loaded = False
        self.device = "lazy"
        self.checkpoint_path = str(self.cfg["checkpoint"])

    @staticmethod
    def _infer_output_dim(model: Any) -> int:
        import torch
        last_linear = None
        for m in model.modules():
            if isinstance(m, torch.nn.Linear):
                last_linear = m
        if last_linear is None:
            raise RuntimeError("模型中找不到 Linear 层")
        return int(last_linear.out_features)

    # ---------------- 推理 ----------------
    def predict(self, audio_path: Path) -> dict[str, Any]:
        # ---- 阶段2：有适配器时统一走适配器（懒加载模型在此触发首次加载）----
        if self._adapter is not None:
            return self._adapter.predict(audio_path)

        if not self.loaded or self.model is None:
            raise RuntimeError(f"模型 {self.name} 尚未加载")

        import torch
        import soundfile as sf

        wav, sr = sf.read(str(audio_path), always_2d=False)
        if isinstance(wav, np.ndarray) and wav.ndim > 1:
            wav = wav.mean(axis=1)
        wav = np.asarray(wav, dtype=np.float32)
        if sr != self.sample_rate:
            # 与实验协议一致：polyphase
            from math import gcd

            from scipy.signal import resample_poly

            _g = gcd(int(sr), int(self.sample_rate))
            wav = resample_poly(wav, int(self.sample_rate) // _g, int(sr) // _g).astype(np.float32)

        duration = len(wav) / self.sample_rate
        win_samples = int(round(_model_cfg.WINDOW_SECONDS * self.sample_rate))
        hop_samples = int(round(_model_cfg.HOP_SECONDS * self.sample_rate))

        windows: list[tuple[float, float, np.ndarray]] = []
        if len(wav) <= win_samples:
            clip = self._pad_or_trim(wav, win_samples)
            windows.append((0.0, round(len(wav) / self.sample_rate, 3), clip))
        else:
            starts = list(range(0, len(wav) - win_samples + 1, hop_samples))
            last_start = len(wav) - win_samples
            if starts[-1] != last_start:
                starts.append(last_start)
            for s in starts:
                windows.append((
                    round(s / self.sample_rate, 3),
                    round((s + win_samples) / self.sample_rate, 3),
                    wav[s:s + win_samples],
                ))

        # topology_fusion 分支：查 cache（新上传音频文件名不在 cache → 零向量）
        topo_cache = None
        topo_warning = None
        if self._use_topology and self.cfg.get("build") == "topology_fusion":
            topo_cache = self._get_topology_cache()
            # 用上传文件名匹配 cache（大概率匹配不到）
            upload_name = audio_path.name
            if topo_cache is not None and upload_name in topo_cache:
                pass  # 能匹配到，正常
            else:
                topo_warning = (
                    "该音频不在训练集拓扑缓存中，拓扑分支输入为零向量；"
                    "融合结果仅供参考，不代表真实拓扑融合效果。"
                )

        window_results = []
        all_probs = []
        for i, (start, end, seg) in enumerate(windows):
            probs = self._forward_probs_with_topo(seg, topo_cache, audio_path.name)
            all_probs.append(probs)
            window_results.append({
                "index": i, "start": start, "end": end,
                "top5": self._top5(probs),
            })

        agg = np.mean(np.stack(all_probs, axis=0), axis=0)
        out = {
            "model": self.name,
            "display_name": self.display_name,
            "top5": self._top5(agg),
            "windows": window_results,
            "num_windows": len(windows),
            "is_long_audio": duration > _model_cfg.WINDOW_SECONDS,
        }
        if topo_warning:
            out["warning"] = topo_warning
        return out

    def _forward_probs_with_topo(self, seg: np.ndarray, topo_cache, upload_name: str) -> np.ndarray:
        import torch
        with torch.no_grad():
            x = torch.from_numpy(seg).float().unsqueeze(0).to(self.device)
            if self.cfg.get("build") == "topology_fusion" and self._use_topology:
                if topo_cache is not None and upload_name in topo_cache:
                    topo_emb = topo_cache.get_batch([upload_name], device=self.device)
                else:
                    topo_emb = torch.zeros(1, 128, dtype=torch.float32, device=self.device)
                logits = self.model(x, topology_embedding=topo_emb)
            else:
                logits = self.model(x)
            return torch.softmax(logits, dim=1).cpu().numpy()[0]

    def _pad_or_trim(self, wav: np.ndarray, n: int) -> np.ndarray:
        if len(wav) >= n:
            return wav[:n]
        return np.concatenate([wav, np.zeros(n - len(wav), dtype=np.float32)])

    def _forward_probs(self, seg: np.ndarray) -> np.ndarray:
        import torch
        with torch.no_grad():
            x = torch.from_numpy(seg).float().unsqueeze(0).to(self.device)
            logits = self.model(x)
            return torch.softmax(logits, dim=1).cpu().numpy()[0]

    def _top5(self, probs: np.ndarray) -> list[dict[str, Any]]:
        k = min(5, len(probs))
        idxs = np.argsort(-probs)[:k]
        return [
            {"label": self.idx_to_label.get(int(i), f"class_{int(i)}"),
             "confidence": float(probs[int(i)])}
            for i in idxs
        ]

    def info(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "display_name": self.display_name,
            "display_name_cn": self.cfg.get("display_name_cn", self.display_name),
            "loaded": self.loaded,
            "load_error": self.load_error,
            "device": self.device,
            "num_classes": self.num_classes,
            "checkpoint_path": self.checkpoint_path,
            # ---- 阶段2 新增（向后兼容）----
            "family": self.family,
            "n_params": self.n_params,
            "size_mb": self.size_mb,
            "lazy": self.lazy,
            "weights_loaded": self.weights_loaded,
            "has_test_result": bool(self.cfg.get("has_test_result", False)),
            "eval_protocol": self.cfg.get("eval_protocol", ""),
            "system_protocol": self.cfg.get("system_protocol", ""),
        }


class ModelService:
    def __init__(self) -> None:
        self.models: dict[str, SingleModel] = {}
        for name, cfg in _model_cfg.MODELS.items():
            self.models[name] = SingleModel(name, cfg)

    def load_all(self) -> None:
        for m in self.models.values():
            m.load()

    def is_loaded(self, name: Optional[str] = None) -> bool:
        if name is None:
            return any(m.loaded for m in self.models.values())
        m = self.models.get(name)
        return bool(m and m.loaded)

    def predict(self, audio_path: Path, model_name: str) -> dict[str, Any]:
        m = self.models.get(model_name)
        if m is None:
            raise KeyError(f"未知模型: {model_name}")
        return m.predict(audio_path)

    def predict_compare(self, audio_path: Path, model_names: list[str]) -> list[dict[str, Any]]:
        # ---- 阶段2：统一调度器（单模型失败隔离，返回结构向后兼容）----
        from backend.services.adapters.orchestrator import compare_models

        return compare_models(self.models, audio_path, model_names)

    def get_model_info(self) -> dict[str, Any]:
        return {
            "default_model": _model_cfg.DEFAULT_MODEL,
            "models": [m.info() for m in self.models.values()],
        }


model_service = ModelService()