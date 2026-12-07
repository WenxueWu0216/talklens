"""Paired comparison of two prompt versions on the same utterances."""

from __future__ import annotations

import pandas as pd

from talklens.evaluation import metrics
from talklens.experiments.stats import mcnemar, paired_bootstrap


def compare(merged: pd.DataFrame, a: str, b: str, n_boot: int = 2000, seed: int = 0) -> dict:
    """`merged` has label, weight and pred_<a>/pred_<b> columns for the same items."""
    y = merged["label"].to_numpy()
    pa = merged[f"pred_{a}"].to_numpy()
    pb = merged[f"pred_{b}"].to_numpy()
    w = merged["weight"].to_numpy(float)
    out = {
        "a": a,
        "b": b,
        "n_items": int(len(merged)),
        "mcnemar": mcnemar(pa == y, pb == y),
        "accuracy": paired_bootstrap(y, pa, pb, metrics.accuracy, n_boot=n_boot, seed=seed),
        "macro_f1": paired_bootstrap(y, pa, pb, metrics.macro_f1, n_boot=n_boot, seed=seed),
        "cohen_kappa": paired_bootstrap(y, pa, pb, metrics.cohen_kappa, n_boot=n_boot, seed=seed),
        "accuracy_population_weighted": paired_bootstrap(y, pa, pb, metrics.accuracy, n_boot=n_boot, seed=seed,
                                                         sample_weight=w),
    }
    per_label = []
    for label in sorted(set(y)):
        mask = y == label
        per_label.append({
            "label": label,
            "n": int(mask.sum()),
            "recall_a": float((pa[mask] == label).mean()),
            "recall_b": float((pb[mask] == label).mean()),
            "mcnemar_p": mcnemar(pa[mask] == y[mask], pb[mask] == y[mask])["p_value"],
        })
    out["per_label_recall"] = per_label
    return out
