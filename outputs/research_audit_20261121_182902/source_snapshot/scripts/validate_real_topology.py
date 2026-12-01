# -*- coding: utf-8 -*-
"""
scripts/validate_real_topology.py

V3-RealData：真实 BirdCLEF2024 数据拓扑特征提取验证脚本。

验证完整流水线：
    真实 WAV -> LogMel -> 点云(PCA降维) -> Ripser
    -> Persistence Diagram -> Persistence Image
    -> TopologyEncoder -> 128维拓扑Embedding

使用方法：
    python scripts/validate_real_topology.py

输出目录：
    outputs/topology_validation/
        real_topology_statistics.json
        real_topology_embeddings.npy
        real_persistence_images.npy
        real_persistence_images.png
"""

import json
import sys
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch

# ── 输出目录 ──
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "topology_validation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── 固定随机种子 ──
RANDOM_SEED = 42
N_SAMPLES = 4

# ── 日志缓冲 ──
_log_lines = []


def log(msg: str = "") -> None:
    print(msg)
    _log_lines.append(str(msg))


def section(title: str) -> None:
    sep = "=" * 60
    log(f"\n{sep}")
    log(f"  {title}")
    log(sep)


def subsection(title: str) -> None:
    log(f"\n{'─' * 50}")
    log(f"  {title}")
    log(f"{'─' * 50}")


# =============================================================================
# 验证状态追踪
# =============================================================================

class ValidationStatus:
    """追踪每个验证步骤的 PASS/FAIL 状态。"""

    def __init__(self) -> None:
        self.results = {
            "audio_loading":           None,
            "logmel_extraction":       None,
            "point_cloud_construction":None,
            "ripser_h0":               None,
            "ripser_h1":               None,
            "persistence_image":       None,
            "topology_encoder":        None,
            "end_to_end_pipeline":     None,
        }
        self.notes = {}

    def mark(self, key: str, passed: bool, note: str = "") -> None:
        self.results[key] = "PASS" if passed else "FAIL"
        if note:
            self.notes[key] = note

    def print_summary(self) -> None:
        section("V3 REAL DATA VALIDATION - FINAL REPORT")
        log("=" * 60)
        for key, status in self.results.items():
            label = key.replace("_", " ").title()
            icon = "✅" if status == "PASS" else ("❌" if status == "FAIL" else "⚠ ")
            note = f"  [{self.notes[key]}]" if key in self.notes else ""
            log(f"  {icon} {label:<35}: {status or 'NOT RUN'}{note}")
        log("=" * 60)

        all_pass = all(v == "PASS" for v in self.results.values() if v is not None)
        any_fail = any(v == "FAIL" for v in self.results.values())

        if all_pass and not any_fail:
            log("\n  🎉 V3 REAL DATA VALIDATION: ALL PASS")
            log("  → 合成数据 + 真实数据均已验证，V3 拓扑特征提取模块完成。")
            log("  → 可汇报结果并等待 V4 确认。")
        else:
            log("\n  ❌ V3 REAL DATA VALIDATION: PARTIAL FAIL")
            log("  → 请根据上方 FAIL 项目定位问题后再进入 V4。")


STATUS = ValidationStatus()


# =============================================================================
# Step 1：读取 BirdCLEF2024 Metadata，随机选取 4 个样本
# =============================================================================

def step1_select_samples(
    metadata_csv: Path,
    audio_root: Path,
    n_samples: int = 4,
    seed: int = 42,
) -> list:
    """
    从 train_metadata.csv 中随机选取 n_samples 个有效样本。

    返回：
        list of dict，每个 dict 包含 filename / primary_label / audio_path
    """
    section("Step 1: 读取 BirdCLEF2024 Metadata，随机选取样本")

    import pandas as pd

    if not metadata_csv.exists():
        log(f"❌ Metadata 文件不存在: {metadata_csv}")
        STATUS.mark("audio_loading", False, "metadata CSV missing")
        return []

    df = pd.read_csv(metadata_csv)
    log(f"Metadata 总行数  : {len(df)}")
    log(f"列名             : {list(df.columns)}")

    # 确认必要字段存在
    required_cols = {"filename", "primary_label"}
    missing = required_cols - set(df.columns)
    if missing:
        log(f"❌ Metadata 缺少必要字段: {missing}")
        STATUS.mark("audio_loading", False, f"missing columns: {missing}")
        return []

    # 过滤：只保留音频文件真实存在的行
    log("\n正在过滤音频文件是否存在（最多检查500行以节省时间）...")
    valid_rows = []
    rng = np.random.default_rng(seed)
    sample_indices = rng.choice(len(df), size=min(500, len(df)), replace=False)

    for idx in sample_indices:
        row = df.iloc[int(idx)]
        audio_path = audio_root / str(row["filename"])
        if audio_path.exists():
            valid_rows.append(row)
        if len(valid_rows) >= n_samples:
            break

    if len(valid_rows) < n_samples:
        log(f"⚠ 只找到 {len(valid_rows)} 个有效样本（需要 {n_samples} 个）")
        log("  → 将使用找到的全部有效样本继续验证")

    samples = []
    for i, row in enumerate(valid_rows[:n_samples]):
        audio_path = audio_root / str(row["filename"])
        entry = {
            "index": i + 1,
            "filename": str(row["filename"]),
            "primary_label": str(row["primary_label"]),
            "audio_path": audio_path,
        }
        samples.append(entry)

        log(f"\n  样本 {i+1}:")
        log(f"    filename      : {entry['filename']}")
        log(f"    primary_label : {entry['primary_label']}")
        log(f"    audio_path    : {audio_path}")
        log(f"    文件存在      : {audio_path.exists()}")

    return samples


# =============================================================================
# Step 2：使用项目现有 audio loading + LogMel Frontend
# =============================================================================

def step2_load_logmel(
    samples: list,
    sample_rate: int = 32000,
    clip_duration: float = 5.0,
) -> torch.Tensor:
    """
    复用项目现有的 audio_cleaning + LogMelFrontend 读取真实音频并提取 LogMel。

    返回：
        (B, n_mels, T) torch.Tensor（已去除通道维度）
    """
    section("Step 2: 读取真实音频 + LogMel 提取")

    from mambabird.data.preprocessing.audio_cleaning import load_and_resample, fix_length
    from mambabird.frontend.logmel_frontend import LogMelFrontend

    target_samples = int(sample_rate * clip_duration)

    # 初始化 LogMel 前端（与 v1/v2 实验配置一致）
    frontend_config = {
        "n_mels":      128,
        "n_fft":       1024,
        "hop_length":  320,
        "win_length":  1024,
        "fmin":        0,
        "fmax":        16000,
    }
    frontend = LogMelFrontend(frontend_config=frontend_config, sample_rate=sample_rate)
    frontend.eval()

    waveform_list = []
    failed_indices = []

    for entry in samples:
        audio_path = entry["audio_path"]
        try:
            # 使用项目现有 audio_cleaning 模块
            waveform = load_and_resample(audio_path, target_sample_rate=sample_rate)
            waveform = fix_length(waveform, target_num_samples=target_samples, random_crop=False)
            waveform_list.append(waveform)
            log(f"  ✅ 样本{entry['index']} 读取成功: shape={tuple(waveform.shape)}")
        except Exception as exc:
            log(f"  ❌ 样本{entry['index']} 读取失败: {exc}")
            failed_indices.append(entry["index"])
            # 使用静音波形占位，保证 batch 维度完整
            waveform_list.append(torch.zeros(target_samples))

    if len(failed_indices) == len(samples):
        STATUS.mark("audio_loading", False, "all samples failed to load")
        return torch.zeros(1, 128, 1)

    STATUS.mark("audio_loading", len(failed_indices) == 0,
                f"{len(failed_indices)} samples failed" if failed_indices else "")

    # 堆叠为 batch
    waveform_batch = torch.stack(waveform_list, dim=0)  # (B, num_samples)
    log(f"\n  waveform_batch shape: {tuple(waveform_batch.shape)}")

    # 提取 LogMel
    with torch.no_grad():
        logmel_batch = frontend(waveform_batch)  # (B, 1, n_mels, T)

    log(f"  LogMel shape (含通道维): {tuple(logmel_batch.shape)}")

    # 去除通道维度 → (B, n_mels, T)
    if logmel_batch.dim() == 4 and logmel_batch.shape[1] == 1:
        logmel_batch = logmel_batch.squeeze(1)

    log(f"  LogMel shape (最终):    {tuple(logmel_batch.shape)}  (B, n_mels, T)")
    STATUS.mark("logmel_extraction", True)

    return logmel_batch


# =============================================================================
# Step 3：检查真实 LogMel 数值健康状况
# =============================================================================

def step3_check_logmel(logmel_batch: torch.Tensor) -> bool:
    """
    检查真实 LogMel 的数值状态，确保不含 NaN/Inf 且 std > 0。

    返回：
        True 表示数值健康，可以继续；False 表示有严重异常。
    """
    section("Step 3: 检查真实 LogMel 数值状态")

    arr = logmel_batch.numpy()

    log(f"  shape  : {arr.shape}")
    log(f"  dtype  : {arr.dtype}")
    log(f"  min    : {np.min(arr):.4f}")
    log(f"  max    : {np.max(arr):.4f}")
    log(f"  mean   : {np.mean(arr):.4f}")
    log(f"  std    : {np.std(arr):.4f}")
    log(f"  NaN 数量: {np.sum(np.isnan(arr))}")
    log(f"  Inf 数量: {np.sum(np.isinf(arr))}")
    log(f"  -Inf数量: {np.sum(np.isneginf(arr))}")

    has_nan = np.isnan(arr).any()
    has_inf = np.isinf(arr).any()
    std_ok = np.std(arr) > 1e-6

    if has_nan:
        log("  ❌ [严重] LogMel 含 NaN！")
    if has_inf:
        log("  ❌ [严重] LogMel 含 Inf（通常是 -Inf dB 导致，请检查 AmplitudeToDB 参数）")
        log("     → torchaudio AmplitudeToDB 默认 top_db=80，但静音段可能产生 -Inf")
        log("     → 解决方案：在送入拓扑流水线前将 -Inf 替换为合理下限值")
    if not std_ok:
        log("  ❌ [严重] LogMel std ≈ 0，数据退化！")

    all_ok = not has_nan and not has_inf and std_ok

    if has_inf:
        log("\n  自动修复：将 -Inf / Inf 替换为批次内有限值的 min/max...")
        finite_mask = np.isfinite(arr)
        if finite_mask.any():
            finite_min = arr[finite_mask].min()
            arr_fixed = np.where(np.isneginf(arr), finite_min, arr)
            arr_fixed = np.where(np.isposinf(arr_fixed), arr[finite_mask].max(), arr_fixed)
            log(f"  修复后 min: {arr_fixed.min():.4f}, max: {arr_fixed.max():.4f}")
            log(f"  修复后 NaN: {np.isnan(arr_fixed).any()}, Inf: {np.isinf(arr_fixed).any()}")
            # 将修复后的值写回 tensor（不影响原始 tensor，仅在此函数中标注）
            all_ok = not np.isnan(arr_fixed).any() and not np.isinf(arr_fixed).any()
            log("  ✅ 自动修复成功，将使用修复后的 LogMel 进行拓扑计算")
        else:
            log("  ❌ 无有限值，无法修复，终止")
            all_ok = False

    if all_ok:
        log("  ✅ LogMel 数值健康（std > 0，无 NaN/Inf）")

    return all_ok


def fix_logmel_infs(logmel_batch: torch.Tensor) -> torch.Tensor:
    """
    将 LogMel 中的 -Inf（来自静音段的 AmplitudeToDB）替换为批次内有限值的最小值。
    这是进入拓扑流水线的必要预处理，不修改原始训练数据。
    """
    arr = logmel_batch.numpy().copy()
    finite_mask = np.isfinite(arr)
    if not finite_mask.all():
        finite_min = arr[finite_mask].min() if finite_mask.any() else -80.0
        finite_max = arr[finite_mask].max() if finite_mask.any() else 0.0
        arr = np.where(np.isneginf(arr), finite_min, arr)
        arr = np.where(np.isposinf(arr), finite_max, arr)
        arr = np.where(np.isnan(arr), finite_min, arr)
    return torch.from_numpy(arr)


# =============================================================================
# Step 4：拓扑流水线（复用现有模块）
# =============================================================================

def step4_run_topology_pipeline(
    logmel_batch: torch.Tensor,
    samples: list,
) -> dict:
    """
    复用现有 mambabird/topology/ 模块运行完整拓扑特征提取。

    返回：
        results dict，包含每个样本的拓扑统计、持续图像、嵌入向量。
    """
    section("Step 4: 拓扑特征提取（复用 mambabird/topology/）")

    from mambabird.topology.persistent_homology import (
        batch_compute_persistence_diagrams,
        get_persistence_statistics,
    )
    from mambabird.topology.persistence_image import PersistenceImageConverter
    from mambabird.topology.topology_encoder import TopologyEncoder
    from mambabird.utils.config_parser import load_yaml_config

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"  计算设备: {device}")

    # 加载拓扑配置
    topo_config_path = PROJECT_ROOT / "configs" / "topology" / "topology_v3.yaml"
    if topo_config_path.exists():
        topo_config = load_yaml_config(topo_config_path)["topology"]
        ph_cfg = topo_config.get("persistent_homology", {})
        repr_cfg = topo_config.get("representation", {})
        enc_cfg = topo_config.get("topology_encoder", {})
        log(f"  已加载配置: {topo_config_path}")
    else:
        log(f"  ⚠ 配置文件不存在，使用默认参数: {topo_config_path}")
        ph_cfg = {}
        repr_cfg = {}
        enc_cfg = {}

    homology_dims = ph_cfg.get("homology_dims", [0, 1])
    max_homology_dim = ph_cfg.get("max_homology_dim", 1)
    max_points = ph_cfg.get("max_points", 150)
    resolution = repr_cfg.get("resolution", 32)

    logmel_np = logmel_batch.numpy()
    batch_size = logmel_np.shape[0]

    all_stats = []
    all_diagrams = []

    # ── 逐样本打印拓扑统计 ──
    subsection("各样本拓扑统计")

    log("\n  正在计算持续同调（每个样本约需 1~5 秒）...")
    diagrams_batch = batch_compute_persistence_diagrams(
        feature_maps=logmel_np,
        max_homology_dim=max_homology_dim,
        max_points=max_points,
        metric=ph_cfg.get("metric", "euclidean"),
        normalize_input=ph_cfg.get("normalize_input", True),
        clip_infinite=ph_cfg.get("clip_infinite", True),
        verbose=True,
    )

    STATUS.mark("point_cloud_construction", True)

    h0_all_zero = True
    h1_all_zero = True

    for i, (diagram_dict, sample) in enumerate(zip(diagrams_batch, samples)):
        stats = get_persistence_statistics(diagram_dict)
        all_stats.append({
            "sample": i + 1,
            "filename": sample["filename"],
            "label": sample["primary_label"],
            **{k: round(v, 6) for k, v in stats.items()},
        })
        all_diagrams.append(diagram_dict)

        log(f"\n{'=' * 60}")
        log(f"  Sample {i + 1}")
        log(f"{'=' * 60}")
        log(f"  filename      : {sample['filename']}")
        log(f"  label         : {sample['primary_label']}")
        log(f"\n  H0:")
        log(f"    num_bars          : {stats.get('H0_num_bars', 0):.0f}")
        log(f"    max_persistence   : {stats.get('H0_max_persistence', 0):.4f}")
        log(f"    mean_persistence  : {stats.get('H0_mean_persistence', 0):.4f}")
        log(f"    total_persistence : {stats.get('H0_total_persistence', 0):.4f}")
        log(f"\n  H1:")
        log(f"    num_bars          : {stats.get('H1_num_bars', 0):.0f}")
        log(f"    max_persistence   : {stats.get('H1_max_persistence', 0):.4f}")
        log(f"    mean_persistence  : {stats.get('H1_mean_persistence', 0):.4f}")
        log(f"    total_persistence : {stats.get('H1_total_persistence', 0):.4f}")

        if stats.get("H0_num_bars", 0) > 0:
            h0_all_zero = False
        if stats.get("H1_num_bars", 0) > 0:
            h1_all_zero = False

    STATUS.mark("ripser_h0", not h0_all_zero,
                "all H0 zero" if h0_all_zero else "")
    STATUS.mark("ripser_h1", not h1_all_zero,
                "all H1 zero (may be OK for some samples)" if h1_all_zero else "")

    # ── Step 5: Persistence Image ──
    subsection("Step 5: Persistence Image 检查")

    converter = PersistenceImageConverter(
        resolution=resolution,
        sigma=repr_cfg.get("sigma", 0.15),
        birth_min=repr_cfg.get("birth_min", -2.5),
        birth_max=repr_cfg.get("birth_max", 2.5),
        persistence_min=repr_cfg.get("persistence_min", 0.0),
        persistence_max=repr_cfg.get("persistence_max", 3.5),
        weight_type=repr_cfg.get("weight_type", "linear"),
        normalize_image=repr_cfg.get("normalize_image", True),
    )

    persistence_images = converter.convert_batch(
        diagrams_batch=all_diagrams,
        homology_dims=homology_dims,
        device=device,
    )

    pi_arr = persistence_images.cpu().numpy()
    log(f"\n  Persistence Image:")
    log(f"    shape : {pi_arr.shape}  (B, n_dims={len(homology_dims)}, H={resolution}, W={resolution})")
    log(f"    min   : {pi_arr.min():.6f}")
    log(f"    max   : {pi_arr.max():.6f}")
    log(f"    mean  : {pi_arr.mean():.6f}")
    log(f"    std   : {pi_arr.std():.6f}")
    log(f"    NaN   : {np.isnan(pi_arr).any()}")
    log(f"    Inf   : {np.isinf(pi_arr).any()}")

    pi_nonzero = pi_arr.max() > 1e-8
    if pi_nonzero:
        log("  ✅ Persistence Image 非零（正常）")
    else:
        log("  ❌ Persistence Image 全零！请检查 Ripser 输出是否为空。")

    STATUS.mark("persistence_image", pi_nonzero)

    # ── Step 6: TopologyEncoder ──
    subsection("Step 6: TopologyEncoder 输出检查")

    encoder = TopologyEncoder(
        n_homology_dims=len(homology_dims),
        image_resolution=resolution,
        embed_dim=enc_cfg.get("embed_dim", 128),
        hidden_channels=enc_cfg.get("hidden_channels", [32, 64]),
        dropout_rate=enc_cfg.get("dropout_rate", 0.1),
    ).to(device)
    encoder.eval()

    total_params = sum(p.numel() for p in encoder.parameters())
    log(f"\n  TopologyEncoder 参数量: {total_params:,}")

    with torch.no_grad():
        topology_embeddings = encoder(persistence_images)

    emb_arr = topology_embeddings.cpu().numpy()
    log(f"\n  Topology Embedding:")
    log(f"    shape : {emb_arr.shape}  (B={batch_size}, embed_dim={enc_cfg.get('embed_dim', 128)})")
    log(f"    min   : {emb_arr.min():.4f}")
    log(f"    max   : {emb_arr.max():.4f}")
    log(f"    mean  : {emb_arr.mean():.4f}")
    log(f"    std   : {emb_arr.std():.4f}")
    log(f"    NaN   : {np.isnan(emb_arr).any()}")

    emb_shape_ok = emb_arr.shape == (batch_size, enc_cfg.get("embed_dim", 128))
    emb_nonzero = emb_arr.std() > 1e-6
    encoder_ok = emb_shape_ok and emb_nonzero and not np.isnan(emb_arr).any()

    if emb_shape_ok:
        log(f"  ✅ Embedding shape 正确: {emb_arr.shape}")
    else:
        log(f"  ❌ Embedding shape 异常，期望 ({batch_size}, 128)，实际 {emb_arr.shape}")

    if emb_nonzero:
        log("  ✅ Embedding 非零（正常）")
    else:
        log("  ❌ Embedding std ≈ 0（可能全零或退化）")

    STATUS.mark("topology_encoder", encoder_ok)
    STATUS.mark("end_to_end_pipeline", encoder_ok and pi_nonzero and not h0_all_zero)

    return {
        "all_stats":          all_stats,
        "persistence_images": pi_arr,
        "embeddings":         emb_arr,
        "diagrams":           all_diagrams,
        "homology_dims":      homology_dims,
    }


# =============================================================================
# Step 5：保存验证结果
# =============================================================================

def step5_save_results(results: dict, samples: list) -> None:
    section("Step 5: 保存验证结果")

    # ── JSON ──
    json_path = OUTPUT_DIR / "real_topology_statistics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results["all_stats"], f, ensure_ascii=False, indent=2)
    log(f"  ✅ 拓扑统计已保存: {json_path}")

    # ── NPY: Embeddings ──
    emb_path = OUTPUT_DIR / "real_topology_embeddings.npy"
    np.save(emb_path, results["embeddings"])
    log(f"  ✅ Topology Embeddings 已保存: {emb_path}")

    # ── NPY: Persistence Images ──
    pi_path = OUTPUT_DIR / "real_persistence_images.npy"
    np.save(pi_path, results["persistence_images"])
    log(f"  ✅ Persistence Images 已保存: {pi_path}")


# =============================================================================
# Step 6：可视化
# =============================================================================

def step6_visualize(results: dict, samples: list) -> None:
    section("Step 6: Persistence Image Visualization")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        # 使用英文标题，避免中文字体 warning
    except ImportError:
        log("  ⚠ matplotlib 未安装，跳过可视化")
        return

    pi_arr = results["persistence_images"]  # (B, n_dims, H, W)
    homology_dims = results["homology_dims"]
    batch_size = pi_arr.shape[0]
    n_dims = len(homology_dims)

    fig, axes = plt.subplots(
        batch_size, n_dims,
        figsize=(n_dims * 4, batch_size * 3.5),
        squeeze=False,
    )

    for b in range(batch_size):
        sample = samples[b] if b < len(samples) else {"filename": f"sample_{b}", "primary_label": "?"}
        label_str = sample["primary_label"]
        fname = Path(sample["filename"]).stem[:20]

        for dim_idx, dim in enumerate(homology_dims):
            ax = axes[b][dim_idx]
            img = pi_arr[b, dim_idx]
            vmax = img.max() if img.max() > 1e-8 else 1.0
            im = ax.imshow(img, cmap="viridis", origin="lower", vmin=0, vmax=vmax)
            ax.set_title(
                f"Sample {b+1} [{label_str}]\nH{dim} Persistence Image",
                fontsize=9,
            )
            ax.set_xlabel("Birth axis", fontsize=8)
            ax.set_ylabel("Persistence axis", fontsize=8)
            ax.tick_params(labelsize=7)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        "V3 Real BirdCLEF2024 Data - Persistence Images",
        fontsize=13,
    )
    fig.tight_layout()

    save_path = OUTPUT_DIR / "real_persistence_images.png"
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log(f"  ✅ Persistence Image 可视化已保存: {save_path}")

    # ── 额外：绘制 Persistence Diagram（H0 + H1 散点图） ──
    fig2, axes2 = plt.subplots(
        batch_size, 2,
        figsize=(10, batch_size * 3),
        squeeze=False,
    )

    for b, (diagram_dict, sample) in enumerate(zip(results["diagrams"], samples)):
        label_str = sample["primary_label"]

        for dim_idx, dim in enumerate([0, 1]):
            ax = axes2[b][dim_idx]
            diag = diagram_dict.get(dim, np.zeros((0, 2)))

            if len(diag) > 0:
                births = diag[:, 0]
                deaths = diag[:, 1].copy()
                finite_mask = np.isfinite(deaths)

                if finite_mask.any():
                    max_finite = deaths[finite_mask].max()
                else:
                    max_finite = births.max() + 1.0
                deaths[~finite_mask] = max_finite * 1.1

                persistences = deaths - births
                sc = ax.scatter(
                    births, deaths,
                    c=persistences, cmap="Reds" if dim == 0 else "Blues",
                    s=15, alpha=0.7,
                )
                plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04, label="Persistence")

                diag_lim = max(deaths.max(), births.max()) * 1.05
                ax.plot([0, diag_lim], [0, diag_lim], "k--", lw=0.8, alpha=0.4)
            else:
                ax.text(0.5, 0.5, f"H{dim} empty",
                        ha="center", va="center",
                        transform=ax.transAxes, color="red")

            n_bars = len(diag)
            ax.set_title(
                f"Sample {b+1} [{label_str}] H{dim}\n({n_bars} bars)",
                fontsize=9,
            )
            ax.set_xlabel("Birth", fontsize=8)
            ax.set_ylabel("Death", fontsize=8)
            ax.tick_params(labelsize=7)

    fig2.suptitle("V3 Real BirdCLEF2024 - Persistence Diagrams", fontsize=13)
    fig2.tight_layout()

    pd_save_path = OUTPUT_DIR / "real_persistence_diagrams.png"
    fig2.savefig(pd_save_path, dpi=150, bbox_inches="tight")
    plt.close(fig2)
    log(f"  ✅ Persistence Diagram 可视化已保存: {pd_save_path}")


# =============================================================================
# 主流程
# =============================================================================

def main() -> None:
    log("MambaBird V3-RealData: BirdCLEF2024 真实音频拓扑特征提取验证")
    log(f"项目根目录 : {PROJECT_ROOT}")
    log(f"输出目录   : {OUTPUT_DIR}")
    log(f"随机种子   : {RANDOM_SEED}")
    log(f"样本数量   : {N_SAMPLES}")

    # ── 数据路径 ──
    metadata_csv = PROJECT_ROOT / "data_raw" / "birdclef2024" / "train_metadata.csv"
    audio_root   = PROJECT_ROOT / "data_raw" / "birdclef2024" / "train_audio"

    log(f"\nMetadata CSV : {metadata_csv}")
    log(f"Audio Root   : {audio_root}")
    log(f"Metadata 存在: {metadata_csv.exists()}")
    log(f"Audio Root 存在: {audio_root.exists()}")

    # ── Step 1: 选取样本 ──
    samples = step1_select_samples(
        metadata_csv=metadata_csv,
        audio_root=audio_root,
        n_samples=N_SAMPLES,
        seed=RANDOM_SEED,
    )

    if not samples:
        log("\n❌ 无法获取有效样本，终止验证。")
        log("   请确认 data_raw/birdclef2024/ 目录下存在 train_metadata.csv 和 train_audio/")
        STATUS.print_summary()
        return

    # ── Step 2: 读取音频 + LogMel ──
    try:
        logmel_batch = step2_load_logmel(
            samples=samples,
            sample_rate=32000,
            clip_duration=5.0,
        )
    except Exception as exc:
        log(f"\n❌ LogMel 提取失败: {exc}")
        traceback.print_exc()
        STATUS.mark("logmel_extraction", False, str(exc))
        STATUS.print_summary()
        return

    # ── Step 3: 检查 LogMel ──
    logmel_ok = step3_check_logmel(logmel_batch)

    # 修复 -Inf（真实音频静音段导致的 AmplitudeToDB 输出）
    logmel_batch = fix_logmel_infs(logmel_batch)

    if not logmel_ok:
        # 修复后再次检查
        section("Step 3b: 修复后再次确认")
        arr_check = logmel_batch.numpy()
        log(f"  修复后 NaN: {np.isnan(arr_check).any()}")
        log(f"  修复后 Inf: {np.isinf(arr_check).any()}")
        log(f"  修复后 std: {np.std(arr_check):.4f}")

    # ── Step 4: 拓扑流水线 ──
    try:
        results = step4_run_topology_pipeline(
            logmel_batch=logmel_batch,
            samples=samples,
        )
    except Exception as exc:
        log(f"\n❌ 拓扑流水线失败: {exc}")
        traceback.print_exc()
        STATUS.mark("end_to_end_pipeline", False, str(exc))
        STATUS.print_summary()
        return

    # ── Step 5: 保存结果 ──
    step5_save_results(results, samples)

    # ── Step 6: 可视化 ──
    step6_visualize(results, samples)

    # ── 最终报告 ──
    STATUS.print_summary()

    # ── 输出文件清单 ──
    section("输出文件清单")
    output_files = [
        OUTPUT_DIR / "real_topology_statistics.json",
        OUTPUT_DIR / "real_topology_embeddings.npy",
        OUTPUT_DIR / "real_persistence_images.npy",
        OUTPUT_DIR / "real_persistence_images.png",
        OUTPUT_DIR / "real_persistence_diagrams.png",
    ]
    for f in output_files:
        exists = f.exists()
        size = f"{f.stat().st_size / 1024:.1f} KB" if exists else "—"
        log(f"  {'✅' if exists else '⚠ '} {f.relative_to(PROJECT_ROOT)}  ({size})")


if __name__ == "__main__":
    main()