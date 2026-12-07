"""Paired significance testing for comparing two labelers on the same items."""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy import stats


def mcnemar(correct_a, correct_b, exact: bool | None = None) -> dict:
    """McNemar's test on paired correctness.

    b = items A got right and B got wrong, c = the reverse. With fewer than 25
    discordant pairs the exact binomial test is used unless `exact` says otherwise;
    otherwise the chi-square statistic with continuity correction.
    """
    a = np.asarray(correct_a, bool)
    bb = np.asarray(correct_b, bool)
    b = int((a & ~bb).sum())
    c = int((~a & bb).sum())
    n = b + c
    if exact is None:
        exact = n < 25
    if n == 0:
        return {"b": b, "c": c, "statistic": 0.0, "p_value": 1.0, "method": "no discordant pairs"}
    if exact:
        p = stats.binomtest(min(b, c), n, 0.5, alternative="two-sided").pvalue
        return {"b": b, "c": c, "statistic": float(min(b, c)), "p_value": float(min(p, 1.0)), "method": "exact binomial"}
    chi2 = (abs(b - c) - 1) ** 2 / n
    return {"b": b, "c": c, "statistic": float(chi2), "p_value": float(stats.chi2.sf(chi2, 1)),
            "method": "chi-square with continuity correction"}


def bootstrap_ci(metric: Callable[[np.ndarray], float], n_items: int, n_boot: int = 2000, alpha: float = 0.05,
                 seed: int = 0) -> tuple[float, float, np.ndarray]:
    """Percentile CI for metric(indices) under resampling of items with replacement."""
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    for i in range(n_boot):
        vals[i] = metric(rng.integers(0, n_items, n_items))
    vals = vals[~np.isnan(vals)]
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi), vals


def paired_bootstrap(y_true, pred_a, pred_b, metric_fn: Callable, n_boot: int = 2000, alpha: float = 0.05,
                     seed: int = 0, sample_weight=None) -> dict:
    """Difference metric(B) - metric(A) with a paired percentile bootstrap CI.

    Each resample draws the same items for both systems, which keeps the pairing.
    """
    y = np.asarray(y_true)
    a = np.asarray(pred_a)
    b = np.asarray(pred_b)
    w = None if sample_weight is None else np.asarray(sample_weight, float)

    def score(pred, idx):
        if w is None:
            return metric_fn(y[idx], pred[idx])
        return metric_fn(y[idx], pred[idx], sample_weight=w[idx])

    full = np.arange(len(y))
    m_a, m_b = score(a, full), score(b, full)
    lo, hi, vals = bootstrap_ci(lambda idx: score(b, idx) - score(a, idx), len(y), n_boot, alpha, seed)
    return {
        "metric_a": float(m_a),
        "metric_b": float(m_b),
        "diff": float(m_b - m_a),
        "ci_low": lo,
        "ci_high": hi,
        "p_boot_two_sided": float(min(1.0, 2 * min((vals <= 0).mean(), (vals >= 0).mean()))),
        "n_boot": n_boot,
    }
