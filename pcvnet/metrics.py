"""Evaluation metrics used throughout the PCV-Net experiments."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def binary_metrics(
    y: np.ndarray, scores: np.ndarray, threshold: float
) -> dict[str, float | int]:
    """Return macro-F1, FPR, recall, AUROC, AP, FPR95 and confusion counts."""
    y = np.asarray(y, dtype=bool)
    scores = np.asarray(scores, dtype=float)
    prediction = scores > threshold
    tp = int((prediction & y).sum())
    fp = int((prediction & ~y).sum())
    fn = int(y.sum()) - tp
    tn = len(y) - tp - fp - fn
    fpr, tpr, _ = roc_curve(y, scores)
    return {
        "auc": float(roc_auc_score(y, scores)),
        "ap": float(average_precision_score(y, scores)),
        "fpr95": float(fpr[tpr >= 0.95][0]),
        "f1": tp / max(1, 2 * tp + fp + fn)
        + tn / max(1, 2 * tn + fp + fn),
        "recall": tp / (tp + fn),
        "fpr": fp / (fp + tn),
        "acc": (tp + tn) / len(y),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "threshold": float(threshold),
    }
