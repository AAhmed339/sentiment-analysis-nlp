"""Evaluation helpers shared by the LSTM and the TF-IDF baseline."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .text import tokenize

LENGTH_BUCKETS = ((0, 10), (11, 20), (21, 30), (31, 10_000))


def bootstrap_ci(y_true, y_pred, n: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap confidence interval for accuracy."""
    rng = np.random.default_rng(seed)
    correct = (np.asarray(y_true) == np.asarray(y_pred)).astype(float)
    idx = rng.integers(0, len(correct), size=(n, len(correct)))
    scores = correct[idx].mean(axis=1)
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def classification_report(y_true, prob_pos, texts=None, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true)
    prob_pos = np.asarray(prob_pos, dtype=float)
    y_pred = (prob_pos >= threshold).astype(int)
    lo, hi = bootstrap_ci(y_true, y_pred)
    report = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "accuracy_95ci": [lo, hi],
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, prob_pos)) if len(set(y_true)) > 1 else None,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }
    if texts is not None:
        lengths = np.array([len(tokenize(t)) for t in texts])
        has_neg = np.array(["not" in tokenize(t) or " no " in f" {t.lower()} " for t in texts])
        by_len = {}
        for lo_b, hi_b in LENGTH_BUCKETS:
            mask = (lengths >= lo_b) & (lengths <= hi_b)
            if mask.any():
                label = f"{lo_b}-{hi_b}" if hi_b < 10_000 else f"{lo_b}+"
                by_len[label] = {"n": int(mask.sum()), "accuracy": float((y_pred[mask] == y_true[mask]).mean())}
        report["accuracy_by_length"] = by_len
        report["negation"] = {
            "n": int(has_neg.sum()),
            "accuracy_with_negation": float((y_pred[has_neg] == y_true[has_neg]).mean()) if has_neg.any() else None,
            "accuracy_without_negation": float((y_pred[~has_neg] == y_true[~has_neg]).mean()),
        }
    return report
