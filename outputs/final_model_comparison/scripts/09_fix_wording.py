# -*- coding: utf-8 -*-
"""按审阅意见修正三处表述（仅文档，不改数据与结论数值）。"""
import hashlib
from pathlib import Path

R = Path(r"D:\Projects\MambaBird")
ARC = R / "outputs/final_model_comparison/final_archive"
OUT = R / "outputs/final_model_comparison"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    # ---- 1. 验证集结论措辞 ----
    p = ARC / "final_experiment_summary.md"
    t = p.read_text(encoding="utf-8")
    old = ("**谨慎结论**：随机裁剪在**验证集**上表现出正向收益（三种子一致），\n"
           "但**独立测试集**上的增益较小（+0.38 pp，CI 跨 0），**尚不能证明稳定的泛化性能提升**。")
    new = ("**结论表述（修订版）**：\n\n"
           "三个随机种子**均观察到验证集性能正向变化**，平均 Macro-F1 提升 2.82 个百分点。\n"
           "但由于**种子数量有限（n=3）**，配对检验**未达到传统 0.05 显著性水平**（p=0.066），\n"
           "因此该结果应视为**具有一致正向趋势的实验观察**，而**非统计显著性结论**。\n\n"
           "在**独立测试集**上，该增益缩小至 +0.38 pp（95%CI [−1.32, +2.92]，跨 0），\n"
           "**尚不能证明稳定的泛化性能提升**。")
    assert old in t, "未找到验证集结论段"
    t = t.replace(old, new, 1)
    p.write_text(t, encoding="utf-8")

    # ---- 2. Perch-MLP 解释边界 ----
    q = ARC / "final_experiment_summary.md"
    t = q.read_text(encoding="utf-8")
    anchor = "## 3. 成本对照"
    add = """## 2.3 关于 Perch-MLP 的 76.97% 如何解读（重要）

**不能**把 Perch-MLP 的验证集 Macro-F1(182) 76.97% 解释为"其架构/分类头优于 FA2 32 个百分点"。

| 原因 | 说明 |
|---|---|
| 表征来源不同 | Perch-MLP 的输入是 **Google Perch 2.0 冻结编码器**输出的 1536 维嵌入；本项目只训练了一个 883k 参数的 MLP 头 |
| 预训练同源风险 | Perch 2.0 预训练语料与 BirdCLEF 在 **Xeno-Canto 平台**上存在来源重叠，存在**潜在预训练数据重叠风险**（尚未确认具体录音） |
| 对比不公平 | FA2 是**无外部预训练**的端到端模型；两者"见过数据"的程度不同，验证集数字不可直接比较 |
| 可比较的是什么 | 在本项目内部：FA2 vs M0（同训练条件）、HeadCrop vs RandomCrop（同数据同协议）、Fusion vs Perch-MLP（同嵌入） |

> 正确表述：Perch-MLP 是一个**有价值的迁移学习对照**，展示了"强预训练表征 + 轻量头"的性能上限；
> 它**不能**用来证明本项目的 MLP 头或任何自研组件优于 FA2 架构。

"""
    t = t.replace(anchor, add + anchor, 1)
    q.write_text(t, encoding="utf-8")

    # ---- 3. 推理成本：不同硬件，不可比较倍数 ----
    i = OUT / "inference_comparison.csv"
    import pandas as pd
    df = pd.read_csv(i)
    df["hardware_class"] = df["device"].apply(
        lambda s: "GPU" if "GPU" in s and "CPU" not in s.split("+")[0] else "GPU+CPU 混合")
    df["comparable_across_models"] = "no（硬件/预处理不同，仅可看数量级）"
    df.to_csv(i, index=False, encoding="utf-8-sig")

    r = ARC / "final_experiment_summary.md"
    t = r.read_text(encoding="utf-8")
    t = t.replace(
        "## 3. 成本对照",
        """## 3. 成本对照（**不同运行环境，不可直接比较快慢倍数**）

> 下表数值来自**不同硬件与不同预处理路径**：FA2 为 GPU 单窗口前向；Perch 系为 **CPU 上的 ONNX 编码器** + 轻量头；
> Fusion 为分项相加（非端到端实测）。因此**只能比较数量级与部署形态**，
> **不得**据表声称"FA2 比 Perch-MLP 快 20 倍"或类似结论。""", 1)
    r.write_text(t, encoding="utf-8")

    # ---- 同步修正对比报告与推荐文档中的相关表述 ----
    c = OUT / "model_comparison_report.md"
    t = c.read_text(encoding="utf-8")
    t = t.replace("### 5.1 FA2 与 Perch-MLP 谁的识别性能更好？",
                  "### 5.1 FA2 与 Perch-MLP 谁的识别性能更好？（含解释边界）")
    t = t.replace("- 因此**不能得出“Perch 在测试集上更好”**的结论；验证集的巨大差距与 Perch 预训练同源强相关（见第 6 节）。",
                  "- 因此**不能得出“Perch 在测试集上更好”**的结论；验证集的巨大差距**不能**解释为架构优势——"
                  "Perch-MLP 使用的是第三方冻结编码器，且预训练语料与 BirdCLEF 存在 Xeno-Canto 来源重叠风险（见第 6 节）。")
    t = t.replace("> **不同硬件/不同预处理，延迟不可直接横比**，只能看数量级。",
                  "> **不同硬件/不同预处理，延迟不可直接横比，更不得换算成“快 N 倍”**："
                  "FA2 为 GPU，Perch 编码器为 CPU(ONNX)，Fusion 为分项相加。")
    c.write_text(t, encoding="utf-8")

    files = sorted(x for x in ARC.rglob("*") if x.is_file() and x.name != "SHA256SUMS.txt")
    (ARC / "SHA256SUMS.txt").write_text(
        "\n".join(f"{sha(x)}  {x.relative_to(ARC).as_posix()}" for x in files) + "\n", encoding="utf-8")
    print(f"三处表述已修正；SHA256SUMS={len(files)}")


if __name__ == "__main__":
    main()
