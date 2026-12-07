"""Agreement metrics between LLM labels and human-derived labels."""

from __future__ import annotations

import numpy as np
import pandas as pd

from talklens.config import LABELS


def confusion(y_true, y_pred, labels=LABELS, sample_weight=None) -> pd.DataFrame:
    """Rows = human label, columns = LLM label."""
    idx = {lab: i for i, lab in enumerate(labels)}
    m = np.zeros((len(labels), len(labels)))
    w = np.ones(len(y_true)) if sample_weight is None else np.asarray(sample_weight, float)
    for t, p, wi in zip(y_true, y_pred, w):
        m[idx[t], idx[p]] += wi
    return pd.DataFrame(m, index=pd.Index(labels, name="human"), columns=pd.Index(labels, name="llm"))


def per_label(y_true, y_pred, labels=LABELS, sample_weight=None) -> pd.DataFrame:
    cm = confusion(y_true, y_pred, labels, sample_weight).to_numpy()
    tp = np.diag(cm)
    pred_tot = cm.sum(axis=0)
    true_tot = cm.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        precision = np.where(pred_tot > 0, tp / pred_tot, 0.0)
        recall = np.where(true_tot > 0, tp / true_tot, 0.0)
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)
    return pd.DataFrame({
        "label": labels,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": true_tot,
        "predicted": pred_tot,
    })


def cohen_kappa(y_true, y_pred, labels=LABELS, sample_weight=None) -> float:
    """Unweighted Cohen's kappa: (p_o - p_e) / (1 - p_e)."""
    cm = confusion(y_true, y_pred, labels, sample_weight).to_numpy()
    n = cm.sum()
    if n == 0:
        return float("nan")
    p_o = np.trace(cm) / n
    p_e = (cm.sum(axis=0) * cm.sum(axis=1)).sum() / n**2
    return float((p_o - p_e) / (1 - p_e)) if p_e < 1 else float("nan")


def accuracy(y_true, y_pred, sample_weight=None) -> float:
    t, p = np.asarray(y_true), np.asarray(y_pred)
    w = np.ones(len(t)) if sample_weight is None else np.asarray(sample_weight, float)
    return float((w * (t == p)).sum() / w.sum())


def macro_f1(y_true, y_pred, labels=LABELS, sample_weight=None) -> float:
    return float(per_label(y_true, y_pred, labels, sample_weight)["f1"].mean())


def summary(y_true, y_pred, labels=LABELS, sample_weight=None) -> dict:
    return {
        "n": int(len(y_true)),
        "accuracy": accuracy(y_true, y_pred, sample_weight),
        "macro_f1": macro_f1(y_true, y_pred, labels, sample_weight),
        "cohen_kappa": cohen_kappa(y_true, y_pred, labels, sample_weight),
    }
