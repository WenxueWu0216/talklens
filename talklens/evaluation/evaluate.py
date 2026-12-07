"""Score one prompt version's labels against the human-derived labels."""

from __future__ import annotations

import numpy as np
import pandas as pd

from talklens.config import LABELS
from talklens.evaluation import metrics, routing
from talklens.experiments.stats import bootstrap_ci


def _ci(fn, n, n_boot, seed):
    lo, hi, _ = bootstrap_ci(fn, n, n_boot=n_boot, seed=seed)
    return [lo, hi]


def evaluate_version(df: pd.DataFrame, n_boot: int = 2000, seed: int = 0,
                     target_accuracies=(0.8, 0.85, 0.9)) -> dict:
    """`df` has columns label (human), pred, confidence, weight, corpus."""
    y = df["label"].to_numpy()
    p = df["pred"].to_numpy()
    w = df["weight"].to_numpy(float)
    n = len(df)

    overall = metrics.summary(y, p)
    overall["ci"] = {
        "accuracy": _ci(lambda i: metrics.accuracy(y[i], p[i]), n, n_boot, seed),
        "macro_f1": _ci(lambda i: metrics.macro_f1(y[i], p[i]), n, n_boot, seed),
        "cohen_kappa": _ci(lambda i: metrics.cohen_kappa(y[i], p[i]), n, n_boot, seed),
    }
    weighted = metrics.summary(y, p, sample_weight=w)
    weighted["ci"] = {
        "accuracy": _ci(lambda i: metrics.accuracy(y[i], p[i], w[i]), n, n_boot, seed),
        "cohen_kappa": _ci(lambda i: metrics.cohen_kappa(y[i], p[i], sample_weight=w[i]), n, n_boot, seed),
    }

    per_label = metrics.per_label(y, p)
    boots = {lab: {"precision": [], "recall": [], "f1": []} for lab in LABELS}
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        pl = metrics.per_label(y[idx], p[idx]).set_index("label")
        for lab in LABELS:
            for m in ("precision", "recall", "f1"):
                boots[lab][m].append(pl.loc[lab, m])
    for m in ("precision", "recall", "f1"):
        per_label[f"{m}_ci_low"] = [np.quantile(boots[lab][m], 0.025) for lab in LABELS]
        per_label[f"{m}_ci_high"] = [np.quantile(boots[lab][m], 0.975) for lab in LABELS]
    per_label_weighted = metrics.per_label(y, p, sample_weight=w)

    by_corpus = {}
    for corpus, g in df.groupby("corpus"):
        s = metrics.summary(g["label"].to_numpy(), g["pred"].to_numpy())
        s["per_label"] = metrics.per_label(g["label"], g["pred"]).round(4).to_dict("records")
        by_corpus[corpus] = s

    correct = (y == p)
    curve = routing.coverage_accuracy_curve(df["confidence"], correct)
    calib, ece = routing.calibration_table(df["confidence"], correct)
    ops = {str(t): routing.operating_point(curve, t) for t in target_accuracies}

    return {
        "overall": overall,
        "population_weighted": weighted,
        "per_label": per_label,
        "per_label_weighted": per_label_weighted,
        "confusion": metrics.confusion(y, p),
        "by_corpus": by_corpus,
        "coverage_curve": curve,
        "operating_points": ops,
        "calibration": calib,
        "ece": ece,
        "parse_failures": int((~df["parse_ok"]).sum()) if "parse_ok" in df else 0,
    }
