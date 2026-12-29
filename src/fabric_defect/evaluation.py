"""二分类指标计算。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .constants import LABELS, POSITIVE_LABEL


def binary_classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    y_score: Sequence[float] | None = None,
) -> dict[str, Any]:
    """计算指标，正类固定为 defect；仅当两个类别都存在时计算 ROC-AUC。"""

    true_array = np.asarray(y_true)
    pred_array = np.asarray(y_pred)
    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(true_array, pred_array)),
        "precision": float(
            precision_score(true_array, pred_array, pos_label=POSITIVE_LABEL, zero_division=0)
        ),
        "recall": float(
            recall_score(true_array, pred_array, pos_label=POSITIVE_LABEL, zero_division=0)
        ),
        "f1": float(f1_score(true_array, pred_array, pos_label=POSITIVE_LABEL, zero_division=0)),
        "roc_auc": None,
        "confusion_matrix": {
            "labels": list(LABELS),
            "matrix": confusion_matrix(true_array, pred_array, labels=list(LABELS)).tolist(),
        },
    }
    if y_score is not None and set(true_array.tolist()) == set(LABELS):
        binary_true = (true_array == POSITIVE_LABEL).astype(int)
        metrics["roc_auc"] = float(roc_auc_score(binary_true, np.asarray(y_score, dtype=float)))
    return metrics
