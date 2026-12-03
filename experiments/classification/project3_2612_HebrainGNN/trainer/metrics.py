"""分类指标：accuracy / F1 / sensitivity / AUC（可选 sklearn）。"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

METRIC_KEYS = ("loss", "accuracy", "f1", "sensitivity", "auc")

try:
    from sklearn.metrics import (  # type: ignore
        accuracy_score,
        f1_score,
        recall_score,
        roc_auc_score,
    )

    _HAS_SKLEARN = True
except ImportError:
    _HAS_SKLEARN = False


def _accuracy(y: np.ndarray, pred: np.ndarray) -> float:
    return float((y == pred).mean()) if len(y) else float("nan")


def _f1_binary(y: np.ndarray, pred: np.ndarray) -> float:
    tp = ((pred == 1) & (y == 1)).sum()
    fp = ((pred == 1) & (y == 0)).sum()
    fn = ((pred == 0) & (y == 1)).sum()
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    return float(2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0


def _sensitivity_binary(y: np.ndarray, pred: np.ndarray) -> float:
    tp = ((pred == 1) & (y == 1)).sum()
    fn = ((pred == 0) & (y == 1)).sum()
    return float(tp / (tp + fn)) if (tp + fn) else 0.0


def _auc_binary(y: np.ndarray, prob: np.ndarray) -> float:
    pos = prob[y == 1]
    neg = prob[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = 0.0
    for p in pos:
        ranks += float((neg < p).sum() + 0.5 * (neg == p).sum())
    return float(ranks / (len(pos) * len(neg)))


def compute_classification_metrics(
    logits: torch.Tensor,
    y: torch.Tensor,
    *,
    criterion: nn.Module | None = None,
) -> dict[str, float]:
    y_np = y.detach().cpu().numpy()
    pred = logits.argmax(dim=-1).detach().cpu().numpy()
    if logits.size(-1) >= 2:
        prob = torch.softmax(logits, dim=-1)[:, 1].detach().cpu().numpy()
    else:
        prob = torch.sigmoid(logits.squeeze(-1)).detach().cpu().numpy()

    if _HAS_SKLEARN and logits.size(-1) == 2:
        out = {
            "accuracy": float(accuracy_score(y_np, pred)),
            "f1": float(f1_score(y_np, pred, average="binary", zero_division=0)),
            "sensitivity": float(recall_score(y_np, pred, average="binary", zero_division=0)),
        }
        try:
            out["auc"] = float(roc_auc_score(y_np, prob)) if len(np.unique(y_np)) > 1 else float("nan")
        except ValueError:
            out["auc"] = float("nan")
    else:
        out = {
            "accuracy": _accuracy(y_np, pred),
            "f1": _f1_binary(y_np, pred),
            "sensitivity": _sensitivity_binary(y_np, pred),
            "auc": _auc_binary(y_np, prob),
        }

    if criterion is not None:
        out["loss"] = float(criterion(logits, y).item())
    return out
