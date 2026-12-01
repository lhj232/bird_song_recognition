"""读取 train_metadata.csv，构建 primary_label -> 名称映射。

适配多模型结构：从 model_config.MODELS 里取第一个模型的 metadata_csv
（所有模型训练时用的是同一个 metadata，取谁都一样）。
若找不到任何 metadata，则 loaded=False，前端只显示类别代码。
"""
from __future__ import annotations

import csv
import importlib.util
from pathlib import Path
from typing import Optional


def _load_model_config():
    cfg_path = Path(__file__).resolve().parent.parent.parent / "model_config.py"
    spec = importlib.util.spec_from_file_location("model_config_for_class", cfg_path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _candidate_metadata_paths() -> list[Path]:
    """按优先级收集候选 metadata 路径。"""
    paths: list[Path] = []

    # 1) 优先：model_config.MODELS 里第一个模型的 metadata_csv
    try:
        cfg = _load_model_config()
        if cfg is not None and hasattr(cfg, "MODELS"):
            for model_cfg in cfg.MODELS.values():
                p = model_cfg.get("metadata_csv")
                if p:
                    paths.append(Path(p))
                    break  # 所有模型 metadata 相同，取第一个即可
    except Exception:
        pass

    # 2) 回退：常见的硬编码位置
    try:
        cfg = _load_model_config()
        project_root = Path(cfg.PROJECT_ROOT) if cfg else None
    except Exception:
        project_root = None
    if project_root:
        paths.extend([
            project_root / "data_raw" / "birdclef2024" / "train_metadata.csv",
            project_root / "train_metadata.csv",
            project_root / "data" / "train_metadata.csv",
            project_root / "dataset" / "train_metadata.csv",
        ])
    return paths


class ClassMap:
    def __init__(self) -> None:
        self.loaded: bool = False
        self.source: Optional[str] = None
        self.columns: list[str] = []
        self.label_to_common: dict[str, str] = {}
        self.label_to_scientific: dict[str, str] = {}

    def load(self) -> None:
        for candidate in _candidate_metadata_paths():
            if candidate.is_file():
                self._parse(candidate)
                if self.loaded:
                    return

    def _parse(self, path: Path) -> None:
        try:
            with path.open("r", encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                fieldnames = reader.fieldnames or []
                self.columns = fieldnames
                if "primary_label" not in fieldnames:
                    return
                has_common = "common_name" in fieldnames
                has_sci = "scientific_name" in fieldnames
                for row in reader:
                    label = (row.get("primary_label") or "").strip()
                    if not label:
                        continue
                    if has_common:
                        cn = (row.get("common_name") or "").strip()
                        if cn:
                            self.label_to_common[label] = cn
                    if has_sci:
                        sn = (row.get("scientific_name") or "").strip()
                        if sn:
                            self.label_to_scientific[label] = sn
            self.loaded = True
            self.source = str(path)
        except Exception:
            self.loaded = False
            self.source = None

    def display_name(self, label: str) -> Optional[str]:
        return self.label_to_common.get(label) or self.label_to_scientific.get(label)


class_map = ClassMap()