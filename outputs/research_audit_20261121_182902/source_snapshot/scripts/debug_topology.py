# -*- coding: utf-8 -*-
"""
scripts/debug_topology.py

V3-Debug 阶段：拓扑统计全部为0的完整调试脚本。

目标：
    逐层打印真实数据，准确定位"为什么Ripser得到的拓扑统计全部为0"。

调试流程：
    Step 1: 检查LogMel原始数据
    Step 2: 检查点云构造
    Step 3: 直接调用Ripser（绕过所有封装）
    Step 4: 直接计算persistence（正确处理infinity）
    Step 5: 检查过滤阈值
    Step 6: 绕过PersistenceImage，直接保存diagram
    Step 7: 标准合成数据验证（随机点云/圆环/双圆环）
    Step 8: Lower-star filtration对比
    Step 9: 输出最终诊断报告

运行命令：
    python scripts/debug_topology.py

输出文件（保存在 debug_output/ 目录下）：
    debug_h0.npy
    debug_h1.npy
    debug_persistence_diagram.png
    debug_report.txt
"""

import sys
import warnings
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch

# ── 输出目录 ──
DEBUG_OUTPUT_DIR = PROJECT_ROOT / "debug_output"
DEBUG_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── 日志缓冲区（同时输出终端 + 写入report）──
_report_lines = []


def log(msg: str = "") -> None:
    """同时打印到终端并缓存到报告缓冲区。"""
    print(msg)
    _report_lines.append(msg)


def section(title: str) -> None:
    sep = "=" * 70
    log(f"\n{sep}")
    log(f"  {title}")
    log(sep)


def subsection(title: str) -> None:
    log(f"\n{'─' * 60}")
    log(f"  {title}")
    log(f"{'─' * 60}")


def save_report() -> None:
    report_path = DEBUG_OUTPUT_DIR / "debug_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(_report_lines))
    print(f"\n[报告已保存] {report_path}")


# =============================================================================
# Step 0: 环境检查
# =============================================================================

def check_environment() -> dict:
    section("Step 0: 环境与依赖检查")
    env = {}

    # Python
    import platform
    log(f"Python 版本    : {sys.version}")
    log(f"操作系统       : {platform.system()} {platform.release()}")

    # NumPy
    log(f"NumPy 版本     : {np.__version__}")

    # PyTorch
    log(f"PyTorch 版本   : {torch.__version__}")
    log(f"CUDA 可用      : {torch.cuda.is_available()}")

    # Ripser
    try:
        import ripser
        log(f"ripser 版本    : {ripser.__version__ if hasattr(ripser, '__version__') else '已安装（版本未知）'}")
        env["ripser_available"] = True
    except ImportError:
        log("❌ ripser 未安装！请执行: pip install ripser")
        env["ripser_available"] = False

    # scikit-learn
    try:
        import sklearn
        log(f"scikit-learn   : {sklearn.__version__}")
        env["sklearn_available"] = True
    except ImportError:
        log("⚠ scikit-learn 未安装，点云归一化将跳过")
        env["sklearn_available"] = False

    # matplotlib
    try:
        import matplotlib
        log(f"matplotlib     : {matplotlib.__version__}")
        env["matplotlib_available"] = True
    except ImportError:
        log("⚠ matplotlib 未安装，可视化将跳过")
        env["matplotlib_available"] = False

    return env


# =============================================================================
# Step 1: 检查 LogMel 原始数据
# =============================================================================

def step1_check_logmel(logmel: np.ndarray) -> None:
    section("Step 1: 检查 LogMel 原始数据")

    log(f"shape           : {logmel.shape}")
    log(f"dtype           : {logmel.dtype}")
    log(f"ndim            : {logmel.ndim}")
    log(f"min             : {np.min(logmel):.6f}")
    log(f"max             : {np.max(logmel):.6f}")
    log(f"mean            : {np.mean(logmel):.6f}")
    log(f"std             : {np.std(logmel):.6f}")
    log(f"NaN 数量        : {np.sum(np.isnan(logmel))}")
    log(f"Inf 数量        : {np.sum(np.isinf(logmel))}")
    log(f"-Inf 数量       : {np.sum(np.isneginf(logmel))}")

    has_nan = np.any(np.isnan(logmel))
    has_inf = np.any(np.isinf(logmel))

    if has_nan:
        log("❌ [警告] LogMel 中存在 NaN！这会导致 Ripser 计算错误。")
    if has_inf:
        log("❌ [警告] LogMel 中存在 Inf！这会导致 Ripser 计算错误。")
    if not has_nan and not has_inf:
        log("✅ LogMel 数值健康（无 NaN / Inf）")

    # 检查是否为常数矩阵（std≈0会导致点云退化为单点）
    if np.std(logmel) < 1e-6:
        log("❌ [严重] LogMel std 接近 0，矩阵几乎为常数，点云退化为单点，拓扑全部为0是必然结果！")
    else:
        log(f"✅ LogMel std = {np.std(logmel):.4f}（非常数，点云有结构）")

    # 打印前5行前5列（检查数值量级）
    log("\n前5行 × 前5列 示例值：")
    if logmel.ndim == 2:
        n_mels, T = logmel.shape
        preview = logmel[:min(5, n_mels), :min(5, T)]
        log(str(np.round(preview, 3)))


# =============================================================================
# Step 2: 检查点云构造
# =============================================================================

def step2_check_point_cloud(
    logmel: np.ndarray,
    max_points: int = 150,
    normalize: bool = True,
) -> np.ndarray:
    section("Step 2: 检查点云构造")

    log(f"输入 logmel 形状 : {logmel.shape}  (n_mels, T)")

    # 转置：(n_mels, T) → (T, n_mels)
    point_cloud_raw = logmel.T
    log(f"转置后形状       : {point_cloud_raw.shape}  (T, n_mels)")

    n_time_frames = point_cloud_raw.shape[0]
    if n_time_frames > max_points:
        indices = np.linspace(0, n_time_frames - 1, max_points, dtype=int)
        point_cloud_sampled = point_cloud_raw[indices]
        log(f"降采样后形状     : {point_cloud_sampled.shape}  ({max_points} 个时间帧)")
    else:
        point_cloud_sampled = point_cloud_raw
        log(f"点数未超过上限，保持形状: {point_cloud_sampled.shape}")

    log(f"\n最终送入 Ripser 的点云形状: {point_cloud_sampled.shape}")
    log(f"  → 格式确认: (n_points={point_cloud_sampled.shape[0]}, n_features={point_cloud_sampled.shape[1]})")

    log(f"\n点云数值统计（归一化前）：")
    log(f"  min   : {np.min(point_cloud_sampled):.6f}")
    log(f"  max   : {np.max(point_cloud_sampled):.6f}")
    log(f"  mean  : {np.mean(point_cloud_sampled):.6f}")
    log(f"  std   : {np.std(point_cloud_sampled):.6f}")
    log(f"  NaN   : {np.isnan(point_cloud_sampled).any()}")
    log(f"  Inf   : {np.isinf(point_cloud_sampled).any()}")

    if normalize:
        try:
            from sklearn.preprocessing import StandardScaler
            scaler = StandardScaler()
            point_cloud_normalized = scaler.fit_transform(point_cloud_sampled)
            log(f"\n点云数值统计（StandardScaler 归一化后）：")
            log(f"  min   : {np.min(point_cloud_normalized):.6f}")
            log(f"  max   : {np.max(point_cloud_normalized):.6f}")
            log(f"  mean  : {np.mean(point_cloud_normalized):.6f}")
            log(f"  std   : {np.std(point_cloud_normalized):.6f}")
            log(f"  NaN   : {np.isnan(point_cloud_normalized).any()}")
            log(f"  Inf   : {np.isinf(point_cloud_normalized).any()}")

            if np.isnan(point_cloud_normalized).any():
                log("❌ [严重] 归一化后出现 NaN！原始特征中存在常数列（std=0列），")
                log("   StandardScaler 会产生 0/0=NaN。这是 Ripser 返回空图的根本原因之一！")
                log("\n  各列标准差（前20列）：")
                col_stds = np.std(point_cloud_sampled, axis=0)
                log(f"  {np.round(col_stds[:20], 4)}")
                log(f"  std=0 的列数量: {np.sum(col_stds < 1e-6)}")
                log(f"  总列数: {len(col_stds)}")

            return point_cloud_normalized
        except ImportError:
            log("⚠ sklearn 未安装，返回未归一化点云")
            return point_cloud_sampled
    else:
        return point_cloud_sampled


# =============================================================================
# Step 3: 直接调用 Ripser（绕过所有封装）
# =============================================================================

def step3_direct_ripser(point_cloud: np.ndarray) -> dict:
    section("Step 3: 直接调用 Ripser（不经过任何项目封装）")

    try:
        from ripser import ripser
    except ImportError:
        log("❌ ripser 未安装，跳过此步骤")
        return {}

    log(f"输入点云形状: {point_cloud.shape}")
    log(f"maxdim=1 （计算H0和H1）")

    # ── 关键：先清理NaN/Inf，避免静默失败 ──
    if np.isnan(point_cloud).any() or np.isinf(point_cloud).any():
        log("⚠ 点云含NaN/Inf，尝试用列均值填充后再调用Ripser...")
        col_means = np.nanmean(point_cloud, axis=0)
        col_means = np.where(np.isfinite(col_means), col_means, 0.0)
        nan_mask = ~np.isfinite(point_cloud)
        point_cloud = point_cloud.copy()
        for j in range(point_cloud.shape[1]):
            col_nan = nan_mask[:, j]
            if col_nan.any():
                point_cloud[col_nan, j] = col_means[j]
        log(f"填充后 NaN数量: {np.isnan(point_cloud).any()}")

    try:
        log("\n正在调用 ripser()...")
        result = ripser(point_cloud, maxdim=1)

        log(f"\nresult.keys() = {list(result.keys())}")

        diagrams = result["dgms"]
        log(f"diagrams 类型  : {type(diagrams)}")
        log(f"diagrams 长度  : {len(diagrams)}（H0, H1 各一个数组）")

        for dim, diag in enumerate(diagrams):
            log(f"\n─── H{dim} diagram ───")
            log(f"  shape  : {diag.shape}")
            log(f"  dtype  : {diag.dtype}")
            log(f"  前10行 :")
            if len(diag) > 0:
                for i, row in enumerate(diag[:10]):
                    birth, death = row
                    death_str = f"{death:.6f}" if np.isfinite(death) else "∞"
                    log(f"    [{i}] birth={birth:.6f}, death={death_str}")
            else:
                log("    ⚠ 该维度 diagram 为空（0行）")

        return result

    except Exception as exc:
        log(f"❌ Ripser 调用失败: {exc}")
        traceback.print_exc()
        return {}


# =============================================================================
# Step 4: 直接计算 persistence（正确处理 infinity）
# =============================================================================

def step4_compute_persistence(ripser_result: dict) -> None:
    section("Step 4: 直接计算 Persistence（正确处理 infinity）")

    if not ripser_result or "dgms" not in ripser_result:
        log("❌ ripser_result 为空，跳过此步骤")
        return

    diagrams = ripser_result["dgms"]

    for dim, diag in enumerate(diagrams):
        log(f"\n─── H{dim} Persistence 分析 ───")

        if len(diag) == 0:
            log(f"  H{dim} diagram 为空（0 bars），该维度无拓扑特征。")
            continue

        births = diag[:, 0]
        deaths = diag[:, 1]

        # 区分有限和无限 bars
        infinite_mask = ~np.isfinite(deaths)
        finite_mask = np.isfinite(deaths)

        log(f"  原始 bar 总数   : {len(diag)}")
        log(f"  有限 death 条数  : {np.sum(finite_mask)}")
        log(f"  无限 death 条数  : {np.sum(infinite_mask)}")
        log(f"  ⚠ 注意: infinite death 的 bars 是真实的拓扑特征！不应被删除！")

        if np.sum(finite_mask) > 0:
            finite_persistences = deaths[finite_mask] - births[finite_mask]
            log(f"\n  有限 bars 的 persistence:")
            log(f"    最大值    : {np.max(finite_persistences):.6f}")
            log(f"    平均值    : {np.mean(finite_persistences):.6f}")
            log(f"    总和      : {np.sum(finite_persistences):.6f}")
            log(f"    最小值    : {np.min(finite_persistences):.6f}")
            log(f"    > 0 的数量 : {np.sum(finite_persistences > 0)}")
        else:
            log("  ⚠ 无有限 death 的 bars（H0的最长bar通常death=∞，这是正常的！）")

        if np.sum(infinite_mask) > 0:
            log(f"\n  无限 death 的 bars（birth 值）:")
            inf_births = births[infinite_mask]
            log(f"    birth 最小值: {np.min(inf_births):.6f}")
            log(f"    birth 最大值: {np.max(inf_births):.6f}")
            if dim == 0:
                log(f"  ℹ H0 中恰好有1个 death=∞ 的 bar 代表'整个空间的连通分量'，这是正常的！")

        # ── 关键问题检查 ──
        if len(diag) > 0 and np.sum(finite_mask) == 0 and dim == 1:
            log(f"\n  ❌ [异常] H1 所有 bar 的 death 均为有限值，")
            log(f"     但全部被过滤掉了（persistence=0 或数量=0）。")
            log(f"     请检查: Step 5 的过滤阈值 / Step 2 的点云是否退化。")


# =============================================================================
# Step 5: 检查过滤阈值
# =============================================================================

def step5_check_thresholds() -> None:
    section("Step 5: 检查项目代码中的过滤阈值")

    # 搜索 mambabird/topology/ 下所有 .py 文件
    topology_dir = PROJECT_ROOT / "mambabird" / "topology"
    threshold_keywords = [
        "threshold", "min_persistence", "persistence_threshold",
        "epsilon", "noise_threshold", "valid_mask", "filter",
        "valid", "> 0", "> diagram", "zero",
    ]

    found_any = False
    if topology_dir.exists():
        for py_file in topology_dir.rglob("*.py"):
            try:
                content = py_file.read_text(encoding="utf-8")
                lines = content.split("\n")
                hits = []
                for i, line in enumerate(lines, 1):
                    line_lower = line.lower()
                    for kw in threshold_keywords:
                        if kw in line_lower:
                            hits.append((i, line.rstrip()))
                            break
                if hits:
                    log(f"\n文件: {py_file.relative_to(PROJECT_ROOT)}")
                    for lineno, text in hits:
                        log(f"  行{lineno:4d}: {text}")
                    found_any = True
            except Exception:
                pass

    if not found_any:
        log("未在 mambabird/topology/ 中发现明显的过滤阈值代码。")

    log("\n──── 当前 persistent_homology.py 中的关键过滤逻辑分析 ────")
    log("根据当前代码（_clip_infinite_death_values + valid_mask）：")
    log("  - valid_mask = diagram[:, 1] > diagram[:, 0]")
    log("  → 仅过滤 death <= birth 的退化 bar（合理）")
    log("  - 无 min_persistence 阈值过滤")
    log("  → 理论上不会因为阈值问题导致结果全0")
    log("\n  ❓ 如果Step3已确认 Ripser 返回了非空diagram，")
    log("     但Step1打印的统计全为0，说明问题在统计函数而非Ripser本身。")


# =============================================================================
# Step 6: 绕过 PersistenceImage，直接保存 diagram
# =============================================================================

def step6_save_raw_diagrams(
    ripser_result: dict,
    env: dict,
) -> None:
    section("Step 6: 绕过 PersistenceImage，直接保存原始 diagram")

    if not ripser_result or "dgms" not in ripser_result:
        log("❌ ripser_result 为空，跳过此步骤")
        return

    diagrams = ripser_result["dgms"]

    # 保存 H0
    h0_diagram = diagrams[0] if len(diagrams) > 0 else np.zeros((0, 2))
    h0_path = DEBUG_OUTPUT_DIR / "debug_h0.npy"
    np.save(h0_path, h0_diagram)
    log(f"✅ H0 diagram 已保存: {h0_path}  (shape={h0_diagram.shape})")

    # 保存 H1
    h1_diagram = diagrams[1] if len(diagrams) > 1 else np.zeros((0, 2))
    h1_path = DEBUG_OUTPUT_DIR / "debug_h1.npy"
    np.save(h1_path, h1_diagram)
    log(f"✅ H1 diagram 已保存: {h1_path}  (shape={h1_diagram.shape})")

    log(f"\nH0 内容（前10行）:")
    log(str(h0_diagram[:10]))
    log(f"\nH1 内容（前10行）:")
    log(str(h1_diagram[:10]))

    # ── 绘制持续图 ──
    if not env.get("matplotlib_available", False):
        log("⚠ matplotlib 不可用，跳过可视化")
        return

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # H0
        ax0 = axes[0]
        if len(h0_diagram) > 0:
            births_h0 = h0_diagram[:, 0]
            deaths_h0 = h0_diagram[:, 1].copy()
            # 将无穷大替换为有限值以便绘图
            finite_mask = np.isfinite(deaths_h0)
            if finite_mask.any():
                max_finite = deaths_h0[finite_mask].max()
            else:
                max_finite = births_h0.max() + 1.0
            deaths_h0[~finite_mask] = max_finite * 1.1

            persistences_h0 = deaths_h0 - births_h0
            sc0 = ax0.scatter(births_h0, deaths_h0, c=persistences_h0, cmap="Reds", s=20, alpha=0.7)
            plt.colorbar(sc0, ax=ax0, label="Persistence")
            # 参考对角线
            diag_max = max(deaths_h0.max(), births_h0.max()) * 1.05
            ax0.plot([0, diag_max], [0, diag_max], "k--", linewidth=0.8, alpha=0.5)
        ax0.set_title(f"H0 Persistence Diagram\n({len(h0_diagram)} bars)")
        ax0.set_xlabel("Birth")
        ax0.set_ylabel("Death")

        # H1
        ax1 = axes[1]
        if len(h1_diagram) > 0:
            births_h1 = h1_diagram[:, 0]
            deaths_h1 = h1_diagram[:, 1].copy()
            finite_mask1 = np.isfinite(deaths_h1)
            if finite_mask1.any():
                max_finite1 = deaths_h1[finite_mask1].max()
            else:
                max_finite1 = births_h1.max() + 1.0
            deaths_h1[~finite_mask1] = max_finite1 * 1.1

            persistences_h1 = deaths_h1 - births_h1
            sc1 = ax1.scatter(births_h1, deaths_h1, c=persistences_h1, cmap="Blues", s=20, alpha=0.7)
            plt.colorbar(sc1, ax=ax1, label="Persistence")
            diag_max1 = max(deaths_h1.max(), births_h1.max()) * 1.05
            ax1.plot([0, diag_max1], [0, diag_max1], "k--", linewidth=0.8, alpha=0.5)
            ax1.set_title(f"H1 Persistence Diagram\n({len(h1_diagram)} bars)")
        else:
            ax1.text(0.5, 0.5, "H1 diagram 为空\n(0 bars)", ha="center", va="center",
                     transform=ax1.transAxes, fontsize=14, color="red")
            ax1.set_title("H1 Persistence Diagram (空)")
        ax1.set_xlabel("Birth")
        ax1.set_ylabel("Death")

        fig.suptitle("V3-Debug: Ripser 原始 Persistence Diagram（合成LogMel）", fontsize=13)
        fig.tight_layout()

        save_path = DEBUG_OUTPUT_DIR / "debug_persistence_diagram.png"
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        log(f"✅ 持续图已保存: {save_path}")

    except Exception as exc:
        log(f"⚠ 可视化失败: {exc}")
        traceback.print_exc()


# =============================================================================
# Step 7: 标准合成数据验证
# =============================================================================

def step7_synthetic_validation(env: dict) -> dict:
    section("Step 7: 标准合成数据验证（与项目代码完全无关）")

    if not env.get("ripser_available", False):
        log("❌ ripser 不可用，跳过此步骤")
        return {}

    from ripser import ripser

    synthetic_results = {}

    # ── A: 随机2D点云 ──
    subsection("A. 随机二维点云（n=100, d=2）")
    np.random.seed(42)
    X_random = np.random.randn(100, 2)
    log(f"X_random shape: {X_random.shape}")

    result_a = ripser(X_random, maxdim=1)
    dgms_a = result_a["dgms"]
    h0_a, h1_a = dgms_a[0], dgms_a[1]
    log(f"H0: {len(h0_a)} bars  |  H1: {len(h1_a)} bars")

    if len(h0_a) > 0:
        h0_finite = h0_a[np.isfinite(h0_a[:, 1])]
        if len(h0_finite) > 0:
            log(f"H0 最大有限 persistence: {(h0_finite[:,1] - h0_finite[:,0]).max():.4f}")
    if len(h1_a) > 0:
        log(f"H1 最大 persistence: {(h1_a[:,1] - h1_a[:,0]).max():.4f}")
        log("✅ 随机点云产生了 H1 特征（正常）")
    else:
        log("H1 为空（随机点云可能不产生明显环，视随机种子而定，不一定异常）")
    synthetic_results["random"] = result_a

    # ── B: 单圆环 ──
    subsection("B. 单圆环（n=100, 期望 H1 有且仅有1个长 bar）")
    theta = np.linspace(0, 2 * np.pi, 100, endpoint=False)
    X_circle = np.column_stack([np.cos(theta), np.sin(theta)])
    # 添加少量噪声防止点完全均匀分布
    X_circle += np.random.randn(*X_circle.shape) * 0.05
    log(f"X_circle shape: {X_circle.shape}")

    result_b = ripser(X_circle, maxdim=1)
    dgms_b = result_b["dgms"]
    h0_b, h1_b = dgms_b[0], dgms_b[1]
    log(f"H0: {len(h0_b)} bars  |  H1: {len(h1_b)} bars")

    if len(h1_b) > 0:
        h1_pers = h1_b[:, 1] - h1_b[:, 0]
        log(f"H1 persistence 列表: {np.round(h1_pers, 4)}")
        log(f"H1 最大 persistence : {h1_pers.max():.4f}")
        log("✅ 圆环产生了 H1 特征！（Ripser 本身工作正常）")
    else:
        log("❌ 圆环数据的 H1 为空！这说明 Ripser 本身有问题（安装/调用/版本）。")
        log("   请检查: ripser 安装是否正常、import是否正确。")
    synthetic_results["circle"] = result_b

    # ── C: 双圆环（期望 H1 有2个长 bar） ──
    subsection("C. 双圆环（两个带噪声圆环，期望 H1 有2个长 bar）")
    theta2 = np.linspace(0, 2 * np.pi, 80, endpoint=False)
    circle1 = np.column_stack([np.cos(theta2), np.sin(theta2)])
    circle2 = np.column_stack([np.cos(theta2) + 3.0, np.sin(theta2)])
    X_two_circles = np.vstack([circle1, circle2])
    X_two_circles += np.random.randn(*X_two_circles.shape) * 0.05
    log(f"X_two_circles shape: {X_two_circles.shape}")

    result_c = ripser(X_two_circles, maxdim=1)
    dgms_c = result_c["dgms"]
    h0_c, h1_c = dgms_c[0], dgms_c[1]
    log(f"H0: {len(h0_c)} bars  |  H1: {len(h1_c)} bars")

    if len(h0_c) > 0:
        h0_pers = h0_c[np.isfinite(h0_c[:, 1]), 1] - h0_c[np.isfinite(h0_c[:, 1]), 0]
        if len(h0_pers) > 0:
            log(f"H0 最长有限 bar persistence: {h0_pers.max():.4f}（代表两圆环之间的间距）")

    if len(h1_c) > 0:
        h1_pers_c = h1_c[:, 1] - h1_c[:, 0]
        log(f"H1 persistence 列表: {np.round(np.sort(h1_pers_c)[::-1][:5], 4)}")
        log(f"H1 最大2个 persistence: {np.sort(h1_pers_c)[::-1][:2]}")
        if len(h1_c) >= 2:
            log("✅ 双圆环产生了≥2个 H1 特征（Ripser 行为完全正常）")
        else:
            log("⚠ 双圆环只产生了1个 H1 特征（可能两圆环距离太近或噪声太大）")
    else:
        log("❌ 双圆环 H1 也为空！Ripser 本身存在严重问题。")
    synthetic_results["two_circles"] = result_c

    # ── 综合判断 ──
    subsection("Step 7 综合判断：Ripser 本身是否工作正常？")
    circle_h1_ok = len(dgms_b[1]) > 0 and (dgms_b[1][:, 1] - dgms_b[1][:, 0]).max() > 0.5
    if circle_h1_ok:
        log("✅ 圆环测试通过。Ripser 本身工作完全正常。")
        log("   → 问题出在 LogMel 点云构造或降维逻辑，而非 Ripser 本身。")
    else:
        log("❌ 圆环测试失败！Ripser 本身无法正常计算持续同调。")
        log("   → 请检查: ripser 版本兼容性 / import 是否被项目内的同名文件遮蔽。")

    return synthetic_results


# =============================================================================
# Step 8: Lower-star filtration 对比
# =============================================================================

def step8_lower_star_filtration(logmel: np.ndarray, env: dict) -> None:
    section("Step 8: Lower-Star Filtration 对比（直接对频谱图2D矩阵）")

    if not env.get("ripser_available", False):
        log("❌ ripser 不可用，跳过此步骤")
        return

    try:
        from ripser import lower_star_img
        log("✅ ripser.lower_star_img 可用")
    except ImportError:
        log("⚠ 当前 ripser 版本不含 lower_star_img，跳过此步骤")
        log("  安装含该功能的版本: pip install ripser>=0.6.0")
        return

    log(f"\n输入 LogMel 形状: {logmel.shape}  (n_mels, T)")
    log("方法：直接对2D矩阵做 lower_star filtration（计算 H0）")
    log("无需 PCA，无需转置为点云")

    try:
        # lower_star_img 期望 (height, width) 的2D矩阵
        result_ls = lower_star_img(logmel)
        log(f"\nLower-Star H0 diagram shape: {result_ls.shape}")
        log(f"前10行:")
        log(str(result_ls[:10]))

        if len(result_ls) > 0:
            finite_mask = np.isfinite(result_ls[:, 1])
            if finite_mask.any():
                ls_pers = result_ls[finite_mask, 1] - result_ls[finite_mask, 0]
                log(f"\nLower-Star H0 统计:")
                log(f"  有限 bar 数量   : {finite_mask.sum()}")
                log(f"  无限 bar 数量   : {(~finite_mask).sum()}")
                log(f"  最大 persistence: {ls_pers.max():.4f}")
                log(f"  平均 persistence: {ls_pers.mean():.4f}")
                log("✅ Lower-Star 成功产生非零拓扑统计！")
                log("  → 说明 LogMel 数据本身有拓扑结构，")
                log("    问题在于 Point Cloud Rips 方法对此数据的参数设置。")
            else:
                log("⚠ Lower-Star 所有 bar 的 death 均为 ∞（只有1个连通分量）")
        else:
            log("❌ Lower-Star 也返回空图，LogMel 数据可能存在问题。")

    except Exception as exc:
        log(f"❌ Lower-Star 计算失败: {exc}")
        traceback.print_exc()

    # ── Rips vs Lower-Star 对比总结 ──
    subsection("Rips（点云方法）vs Lower-Star（图像方法）对比")
    log("  Point Cloud Rips:   将频谱图时间帧视为高维点，计算 H0+H1")
    log("  Lower-Star Image:   直接在频谱图网格上做滤波，仅计算 H0")
    log("  维度说明：")
    log(f"    Rips 点云维度: n_mels={logmel.shape[0]} 维（过高！Ripser在高维效果差）")
    log(f"    Lower-Star 维度: 2D 图像（固定2维，Lower-Star 最擅长）")
    log("\n  ❗ 核心发现：若 Rips 失败但 Lower-Star 成功，")
    log("     说明 n_mels=128 维点云过高，Ripser 在高维稀疏点上无法捕捉结构。")
    log("     解决方案：在送入 Ripser 前，先用 PCA 降到 10~20 维。")
    log("     （注意：PCA 本身不是问题，但必须用 n_components 合适的值，")
    log("      且降维后需重新检查点云数值是否健康）")


# =============================================================================
# Step 9: 最终诊断报告
# =============================================================================

def step9_final_diagnosis(
    logmel: np.ndarray,
    point_cloud: np.ndarray,
    ripser_result: dict,
    synthetic_results: dict,
    env: dict,
) -> None:
    section("Step 9: 最终诊断报告")

    issues = []
    recommendations = []

    # ── 检查 A: LogMel 数据问题 ──
    has_nan = np.isnan(logmel).any()
    has_inf = np.isinf(logmel).any()
    logmel_std = np.std(logmel)

    if has_nan or has_inf:
        issues.append("A. [LogMel数据问题] LogMel 中存在 NaN 或 Inf")
        recommendations.append("→ 修复前端：检查 AmplitudeToDB 的 top_db 参数，避免产生 -Inf")
    if logmel_std < 1e-6:
        issues.append("A. [LogMel数据问题] LogMel std ≈ 0，矩阵为常数")
        recommendations.append("→ 检查 LogMel 前端是否正确初始化，数据是否为全零波形")

    # ── 检查 B: 点云构造问题 ──
    if np.isnan(point_cloud).any():
        issues.append("B. [点云构造问题] 归一化后出现 NaN（原始特征存在常数列，std=0列 / 0 = NaN）")
        recommendations.append("→ 在 StandardScaler 前先去除 std=0 的列，或改用 MinMaxScaler")
        recommendations.append("→ 或者完全跳过标准化，直接归一化到 [0,1] 范围")

    # ── 检查 C/D: Ripser 调用 ──
    ripser_ok = False
    if ripser_result and "dgms" in ripser_result:
        h1 = ripser_result["dgms"][1] if len(ripser_result["dgms"]) > 1 else np.zeros((0, 2))
        if len(h1) > 0:
            ripser_ok = True

    circle_ok = False
    if "circle" in synthetic_results:
        h1_circle = synthetic_results["circle"]["dgms"][1]
        if len(h1_circle) > 0 and (h1_circle[:, 1] - h1_circle[:, 0]).max() > 0.5:
            circle_ok = True

    if not circle_ok:
        issues.append("D. [Ripser调用问题] 标准圆环数据也无法产生非零H1，Ripser 本身存在问题")
        recommendations.append("→ 重新安装: pip uninstall ripser && pip install ripser==0.6.4")
        recommendations.append("→ 检查是否有同名文件 ripser.py 遮蔽了官方库")
    else:
        log("✅ 排除D：Ripser 本身工作正常（圆环测试通过）")

    # ── 检查 E: diagram 解析问题 ──
    if ripser_result and "dgms" in ripser_result:
        h0_raw = ripser_result["dgms"][0]
        if len(h0_raw) > 0:
            log("✅ 排除E：Ripser 返回了非空 H0 diagram，diagram 解析正常")
        else:
            issues.append("E. [Persistence Diagram解析问题] H0 diagram 也为空，点云可能全部退化")

    # ── 检查 F: 统计代码 ──
    # 如果Ripser有非空结果但项目统计显示0，那就是F
    if ripser_ok and env.get("project_stats_zero", False):
        issues.append("F. [统计代码问题] Ripser 有非空输出但 get_persistence_statistics 返回0")
        recommendations.append("→ 检查 persistent_homology.py 中的 valid_mask 过滤逻辑")
        recommendations.append("→ 检查 get_persistence_statistics 函数是否错误丢弃了infinite bars")

    # ── 最核心发现（高维问题）──
    n_features = point_cloud.shape[1] if point_cloud.ndim == 2 else -1
    if n_features > 20:
        issues.append(
            f"C. [点云构造问题] 点云维度过高（n_features={n_features}），"
            f"VR复形在高维稀疏点云上几乎无法捕捉到有意义的拓扑结构。"
            f"这很可能是全0的根本原因！"
        )
        recommendations.append(
            f"→ 在送入 Ripser 前，先用 PCA 将点云从 {n_features} 维降到 10~20 维"
        )
        recommendations.append(
            "→ 推荐: from sklearn.decomposition import PCA; "
            "X = PCA(n_components=15).fit_transform(point_cloud)"
        )

    # ── 打印最终报告 ──
    log("\n" + "█" * 70)
    log("  最终诊断结论")
    log("█" * 70)

    if not issues:
        log("\n✅ 未发现明确问题。请对照 Step 3 的原始 diagram 手动核查。")
    else:
        log(f"\n发现 {len(issues)} 个问题：\n")
        for i, issue in enumerate(issues, 1):
            log(f"  [{i}] {issue}")

        log("\n推荐修复方案：\n")
        for rec in recommendations:
            log(f"  {rec}")

    log("\n" + "─" * 70)
    log("  各步骤状态摘要")
    log("─" * 70)
    log(f"  LogMel 数值健康  : {'✅ 是' if not has_nan and not has_inf and logmel_std > 1e-6 else '❌ 否'}")
    log(f"  点云归一化健康   : {'✅ 是' if not np.isnan(point_cloud).any() else '❌ 否（含NaN）'}")
    log(f"  Ripser 安装正常  : {'✅ 是' if env.get('ripser_available') else '❌ 否'}")
    log(f"  圆环测试通过     : {'✅ 是' if circle_ok else '❌ 否'}")
    log(f"  点云维度         : {n_features}  {'⚠ 过高（建议降至10-20维）' if n_features > 20 else '✅ 合理'}")
    log(f"  Ripser有非零H0   : {'✅ 是' if ripser_result and len(ripser_result.get('dgms', [[]])[0]) > 0 else '❌ 否'}")

    log("\n  V4 开发解锁条件：")
    log("  → 合成圆环 H1 persistence > 0.5（已测试）")
    log("  → 合成 LogMel 点云（PCA降维后）H0/H1 统计非零")
    log("  → 真实 BirdCLEF LogMel 样本 H0/H1 统计非零")
    log("  满足以上3条后，方可进入V4（拓扑损失接入训练循环）")


# =============================================================================
# 主流程
# =============================================================================

def make_synthetic_logmel_for_debug(n_mels: int = 128, n_time_frames: int = 313) -> np.ndarray:
    """
    生成合成 LogMel 频谱图（模拟真实数据分布）。
    对数梅尔频谱图的典型值域约为 [-80, 0] dB，带有周期性结构。
    """
    np.random.seed(42)
    base = np.random.randn(n_mels, n_time_frames) * 10 - 40  # 模拟 dB 量级

    # 叠加几个模拟谐波（让拓扑有意义）
    for center in [20, 64, 100]:
        for t_start in range(0, n_time_frames, 50):
            base[center-5:center+5, t_start:t_start+20] += 20.0

    return base.astype(np.float32)


def main() -> None:
    log("MambaBird V3-Debug: 拓扑统计全为0的完整调试流程")
    log(f"项目根目录: {PROJECT_ROOT}")
    log(f"调试输出目录: {DEBUG_OUTPUT_DIR}")

    # ── Step 0: 环境检查 ──
    env = check_environment()

    if not env.get("ripser_available", False):
        log("\n❌ ripser 未安装，无法继续调试。请先执行: pip install ripser")
        save_report()
        return

    # ── 生成/加载 LogMel 数据 ──
    section("数据准备：生成合成 LogMel 频谱图")
    logmel = make_synthetic_logmel_for_debug(n_mels=128, n_time_frames=313)
    log(f"使用合成 LogMel: shape={logmel.shape}, dtype={logmel.dtype}")

    # ── Step 1 ──
    step1_check_logmel(logmel)

    # ── Step 2 ──
    point_cloud = step2_check_point_cloud(logmel, max_points=150, normalize=True)

    # ── Step 3 ──
    ripser_result = step3_direct_ripser(point_cloud)

    # ── Step 4 ──
    step4_compute_persistence(ripser_result)

    # ── Step 5 ──
    step5_check_thresholds()

    # ── Step 6 ──
    step6_save_raw_diagrams(ripser_result, env)

    # ── Step 7 ──
    synthetic_results = step7_synthetic_validation(env)

    # ── Step 8 ──
    step8_lower_star_filtration(logmel, env)

    # ── Step 9 ──
    step9_final_diagnosis(logmel, point_cloud, ripser_result, synthetic_results, env)

    # ── 保存报告 ──
    save_report()

    section("调试完成")
    log(f"所有调试产物已保存至: {DEBUG_OUTPUT_DIR}")
    log("  debug_h0.npy                  ← H0 原始 persistence diagram")
    log("  debug_h1.npy                  ← H1 原始 persistence diagram")
    log("  debug_persistence_diagram.png ← 持续图可视化")
    log("  debug_report.txt              ← 完整调试报告文本")


if __name__ == "__main__":
    main()