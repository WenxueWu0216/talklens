"""Stratified evaluation sample with short preceding-context windows."""

from __future__ import annotations

import numpy as np
import pandas as pd

# Per corpus. Rare labels are over-sampled so each gets enough support for
# per-label precision/recall; `weight` lets metrics be re-weighted back to the
# natural label distribution.
DEFAULT_ALLOCATION = {"NONE": 400, "AGREE": 250, "DISAGREE": 175, "DECISION": 175}


def eval_pool(utts: pd.DataFrame) -> pd.DataFrame:
    """Utterances from meetings annotated for both agreement and decisions."""
    mask = utts["has_agreement_annotation"] & utts["has_decision_annotation"] & (utts["text"].str.len() > 0)
    return utts[mask]


def stratified_sample(utts: pd.DataFrame, allocation: dict[str, int] = DEFAULT_ALLOCATION,
                      seed: int = 13) -> pd.DataFrame:
    pool = eval_pool(utts)
    rng = np.random.default_rng(seed)
    parts = []
    for (corpus, label), grp in pool.groupby(["corpus", "label"], sort=True):
        n = min(allocation.get(label, 0), len(grp))
        if n == 0:
            continue
        idx = rng.choice(len(grp), size=n, replace=False)
        part = grp.iloc[np.sort(idx)].copy()
        part["stratum_population"] = len(grp)
        part["weight"] = len(grp) / n
        parts.append(part)
    sample = pd.concat(parts)
    # Shuffle so that each LLM batch mixes corpora, meetings and labels.
    sample = sample.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    sample.insert(0, "item_id", [f"u{i:04d}" for i in range(len(sample))])
    return sample


def add_context(sample: pd.DataFrame, utts: pd.DataFrame, n_prev: int = 3, max_chars: int = 240) -> pd.DataFrame:
    """Attach the `n_prev` preceding utterances (any speaker) from the same meeting."""
    ordered = utts.sort_values(["corpus", "meeting", "start", "end"]).reset_index(drop=True)
    pos = {da: i for i, da in enumerate(ordered["da_id"])}
    meetings = ordered["meeting"].to_numpy()
    speakers = ordered["speaker"].to_numpy()
    texts = ordered["text"].to_numpy()

    def clip(t: str) -> str:
        return t if len(t) <= max_chars else t[: max_chars - 3] + "..."

    contexts = []
    for da, meeting in zip(sample["da_id"], sample["meeting"]):
        i = pos[da]
        lines = []
        for j in range(max(0, i - n_prev), i):
            if meetings[j] == meeting:
                lines.append(f"[{speakers[j]}] {clip(texts[j])}")
        contexts.append("\n".join(lines))
    out = sample.copy()
    out["context"] = contexts
    out["target"] = [f"[{s}] {clip(t)}" for s, t in zip(out["speaker"], out["text"])]
    return out
