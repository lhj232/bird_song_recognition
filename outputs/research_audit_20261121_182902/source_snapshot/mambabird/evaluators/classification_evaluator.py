# -*- coding: utf-8 -*-
"""
mambabird/evaluators/classification_evaluator.py

多分类评估器核心实现模块。
计算 Accuracy / Precision / Recall / F1（micro/macro/weighted/per-class）
以及 Confusion Matrix，是支撑BirdCLEF多分类鸟声识别评估的核心组件。

设计说明：
    本评估器不依赖任何具体模型实现，仅接收 (y_true, y_pred) 标签序列即可工作，
    因此既可用于"标准CNN分类评估"，也可直接复用于未来"Mamba多模型对比实验"
    及"蒸馏/剪枝/量化前后精度对比"，无需为每种场景重复实现指标计算逻辑。
"""

from typing import Iterable, List, Optional, Sequence

import numpy as np
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.metrics import accuracy_score

from mambabird.evaluators.base_evaluator import BaseEvaluator
from mambabird.evaluators.evaluation_result import EvaluationResult


class ClassificationEvaluator(BaseEvaluator):
    """
    多分类鸟声识别评估器。
    """

    def __init__(self, num_classes: Optional[int] = None) -> None:
        """
        参数：
            num_classes: 类别总数。若指定，混淆矩阵将固定为
                         (num_classes, num_classes) 的形状，即使某些类别
                         在本次评估样本中未出现，也会在矩阵中保留对应行列
                         （值为0），保证多次实验之间矩阵形状一致、可直接对比。
                         若为None，则根据 y_true/y_pred 中出现的标签自动推断。
        """
        self.num_classes = num_classes

    def evaluate(
        self,
        y_true: Sequence[int],
        y_pred: Sequence[int],
        label_names: Optional[Iterable[str]] = None,
    ) -> EvaluationResult:
        """
        执行多分类评估。

        参数：
            y_true: 真实标签索引序列，长度为样本数。
            y_pred: 预测标签索引序列，长度需与 y_true 一致。
            label_names: 可选，类别索引到标签名称的列表（按索引顺序排列），
                         用于评估报告中按物种名称展示结果。

        返回：
            包含全部指标的 EvaluationResult 实例。
        """
        y_true_arr = np.asarray(y_true)
        y_pred_arr = np.asarray(y_pred)

        if y_true_arr.shape[0] != y_pred_arr.shape[0]:
            raise ValueError(
                f"y_true 与 y_pred 长度不一致: "
                f"{y_true_arr.shape[0]} vs {y_pred_arr.shape[0]}"
            )

        # 确定参与评估的全部类别标签，保证混淆矩阵与逐类别指标的索引对齐
        if self.num_classes is not None:
            class_labels = list(range(self.num_classes))
        else:
            class_labels = sorted(set(y_true_arr.tolist()) | set(y_pred_arr.tolist()))

        # ---------------- Accuracy ----------------
        accuracy = accuracy_score(y_true_arr, y_pred_arr)

        # ---------------- Precision / Recall / F1（宏平均） ----------------
        precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
            y_true_arr, y_pred_arr, labels=class_labels, average="macro", zero_division=0
        )

        # ---------------- Precision / Recall / F1（加权平均） ----------------
        precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
            y_true_arr, y_pred_arr, labels=class_labels, average="weighted", zero_division=0
        )

        # ---------------- Precision / Recall / F1（微平均） ----------------
        precision_micro, recall_micro, f1_micro, _ = precision_recall_fscore_support(
            y_true_arr, y_pred_arr, labels=class_labels, average="micro", zero_division=0
        )

        # ---------------- 逐类别 Precision / Recall / F1 ----------------
        per_class_precision_arr, per_class_recall_arr, per_class_f1_arr, _ = (
            precision_recall_fscore_support(
                y_true_arr, y_pred_arr, labels=class_labels, average=None, zero_division=0
            )
        )

        per_class_precision = {
            class_idx: float(score)
            for class_idx, score in zip(class_labels, per_class_precision_arr)
        }
        per_class_recall = {
            class_idx: float(score)
            for class_idx, score in zip(class_labels, per_class_recall_arr)
        }
        per_class_f1 = {
            class_idx: float(score)
            for class_idx, score in zip(class_labels, per_class_f1_arr)
        }

        # ---------------- Confusion Matrix ----------------
        cm = confusion_matrix(y_true_arr, y_pred_arr, labels=class_labels)

        # ---------------- 标签名称对齐 ----------------
        resolved_label_names: List[str] = (
            list(label_names) if label_names is not None else [str(c) for c in class_labels]
        )

        result = EvaluationResult(
            accuracy=float(accuracy),
            precision_macro=float(precision_macro),
            recall_macro=float(recall_macro),
            f1_macro=float(f1_macro),
            precision_weighted=float(precision_weighted),
            recall_weighted=float(recall_weighted),
            f1_weighted=float(f1_weighted),
            precision_micro=float(precision_micro),
            recall_micro=float(recall_micro),
            f1_micro=float(f1_micro),
            per_class_precision=per_class_precision,
            per_class_recall=per_class_recall,
            per_class_f1=per_class_f1,
            confusion_matrix=cm,
            label_names=resolved_label_names,
            num_samples=int(y_true_arr.shape[0]),
        )

        return result