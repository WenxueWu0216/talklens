"""Confidence-based routing of uncertain labels to human review."""

from __future__ import annotations

import numpy as np
import pandas as pd


def coverage_accuracy_curve(confidence, correct) -> pd.DataFrame:
    """Accuracy of the auto-labelled set as the confidence threshold rises.

    Items with confidence >= threshold are kept automatically; the rest go to
    human review. One row per distinct threshold, from full coverage downward.
    """
    conf = np.asarray(confidence, float)
    corr = np.asarray(correct, bool)
    order = np.argsort(-conf, kind="stable")
    conf_sorted, corr_sorted = conf[order], corr[order]
    cum_correct = np.cumsum(corr_sorted)
    n = len(conf)
    rows = []
    # Keep the last index of each tied confidence block so ties are kept together.
    for k in range(n):
        if k + 1 < n and conf_sorted[k + 1] == conf_sorted[k]:
            continue
        kept = k + 1
        rows.append({
            "threshold": conf_sorted[k],
            "coverage": kept / n,
            "n_auto": kept,
            "n_review": n - kept,
            "accuracy": cum_correct[k] / kept,
        })
    return pd.DataFrame(rows[::-1]).reset_index(drop=True)


def operating_point(curve: pd.DataFrame, target_accuracy: float) -> dict | None:
    """Highest-coverage threshold whose auto-labelled accuracy meets the target."""
    ok = curve[curve["accuracy"] >= target_accuracy]
    if ok.empty:
        return None
    best = ok.sort_values(["coverage", "threshold"], ascending=[False, True]).iloc[0]
    return best.to_dict()


def route(confidence, threshold: float) -> np.ndarray:
    """'auto' or 'human_review' per item."""
    conf = np.asarray(confidence, float)
    return np.where(conf >= threshold, "auto", "human_review")


def calibration_table(confidence, correct, n_bins: int = 10) -> tuple[pd.DataFrame, float]:
    """Reliability table and expected calibration error (ECE)."""
    conf = np.asarray(confidence, float)
    corr = np.asarray(correct, float)
    edges = np.linspace(0, 1, n_bins + 1)
    bins = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    rows, ece = [], 0.0
    for b in range(n_bins):
        mask = bins == b
        if not mask.any():
            continue
        gap = abs(conf[mask].mean() - corr[mask].mean())
        ece += mask.mean() * gap
        rows.append({"bin_low": edges[b], "bin_high": edges[b + 1], "n": int(mask.sum()),
                     "mean_confidence": conf[mask].mean(), "accuracy": corr[mask].mean()})
    return pd.DataFrame(rows), float(ece)
