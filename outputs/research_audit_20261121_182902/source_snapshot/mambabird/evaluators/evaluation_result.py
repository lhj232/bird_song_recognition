# -*- coding: utf-8 -*-
"""
mambabird/evaluators/evaluation_result.py

评估结果数据结构模块。
使用统一的数据类封装一次评估产出的全部指标，
避免评估模块返回松散的字典，提升代码可读性与类型安全性，
并提供便捷的序列化方法，便于写入 metrics.json 或打印报告。
"""

from dataclasses import asdict, dataclass, field
from typing import Dict, List

import numpy as np


@dataclass
class EvaluationResult:
    """
    封装一次完整评估的全部结果。

    属性：
        accuracy: 总体准确率（标量）。
        precision_macro / recall_macro / f1_macro:
            宏平均指标（各类别等权重，对类别不均衡的数据集更敏感）。
        precision_weighted / recall_weighted / f1_weighted:
            按各类别样本数加权平均的指标（更贴近整体样本分布）。
        precision_micro / recall_micro / f1_micro:
            微平均指标（等价于在多分类下与accuracy一致，便于核对计算正确性）。
        per_class_precision / per_class_recall / per_class_f1:
            每个类别各自的指标，键为类别索引，值为对应分数。
        confusion_matrix: 混淆矩阵，形状为 (num_classes, num_classes) 的numpy数组，
                          行表示真实类别，列表示预测类别。
        label_names: 类别索引对应的标签名称列表（按索引顺序排列），用于可视化时的坐标轴标注。
        num_samples: 本次评估涉及的总样本数。
    """

    accuracy: float = 0.0

    precision_macro: float = 0.0
    recall_macro: float = 0.0
    f1_macro: float = 0.0

    precision_weighted: float = 0.0
    recall_weighted: float = 0.0
    f1_weighted: float = 0.0

    precision_micro: float = 0.0
    recall_micro: float = 0.0
    f1_micro: float = 0.0

    per_class_precision: Dict[int, float] = field(default_factory=dict)
    per_class_recall: Dict[int, float] = field(default_factory=dict)
    per_class_f1: Dict[int, float] = field(default_factory=dict)

    confusion_matrix: np.ndarray = field(default_factory=lambda: np.array([]))
    label_names: List[str] = field(default_factory=list)
    num_samples: int = 0

    def to_summary_dict(self) -> Dict[str, float]:
        """
        返回不含混淆矩阵与逐类别明细的"概览版"指标字典，
        适合直接写入 metrics.json 或 TensorBoard 标量记录。
        """
        return {
            "accuracy": self.accuracy,
            "precision_macro": self.precision_macro,
            "recall_macro": self.recall_macro,
            "f1_macro": self.f1_macro,
            "precision_weighted": self.precision_weighted,
            "recall_weighted": self.recall_weighted,
            "f1_weighted": self.f1_weighted,
            "precision_micro": self.precision_micro,
            "recall_micro": self.recall_micro,
            "f1_micro": self.f1_micro,
            "num_samples": self.num_samples,
        }

    def to_full_dict(self) -> Dict:
        """
        返回包含逐类别指标与混淆矩阵（转为list以便JSON序列化）的完整字典。
        """
        full_dict = self.to_summary_dict()
        full_dict["per_class_precision"] = self.per_class_precision
        full_dict["per_class_recall"] = self.per_class_recall
        full_dict["per_class_f1"] = self.per_class_f1
        full_dict["confusion_matrix"] = self.confusion_matrix.tolist()
        full_dict["label_names"] = self.label_names
        return full_dict

    def print_report(self, top_k_worst_classes: int = 5) -> None:
        """
        以易读格式打印评估报告到终端，包括总体指标与表现最差的若干类别，
        便于快速定位模型在哪些鸟类物种上识别效果不佳。

        参数：
            top_k_worst_classes: 打印F1分数最低的前K个类别，默认5个。
        """
        separator = "=" * 60
        print("\n" + separator)
        print(" 多分类鸟声识别评估报告")
        print(separator)
        print(f"  样本总数         : {self.num_samples}")
        print(f"  Accuracy         : {self.accuracy:.4f}")
        print(f"  Precision(macro) : {self.precision_macro:.4f}")
        print(f"  Recall(macro)    : {self.recall_macro:.4f}")
        print(f"  F1(macro)        : {self.f1_macro:.4f}")
        print(f"  Precision(weighted): {self.precision_weighted:.4f}")
        print(f"  Recall(weighted)   : {self.recall_weighted:.4f}")
        print(f"  F1(weighted)       : {self.f1_weighted:.4f}")
        print(separator)

        if self.per_class_f1:
            sorted_classes = sorted(self.per_class_f1.items(), key=lambda kv: kv[1])
            print(f"  F1分数最低的 {top_k_worst_classes} 个类别：")
            for class_idx, f1_value in sorted_classes[:top_k_worst_classes]:
                class_name = (
                    self.label_names[class_idx]
                    if self.label_names and class_idx < len(self.label_names)
                    else str(class_idx)
                )
                print(f"    - {class_name}: F1={f1_value:.4f}")
        print(separator + "\n")