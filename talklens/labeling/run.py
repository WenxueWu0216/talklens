"""Label the evaluation sample with each prompt version."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from talklens.labeling.llm import LabelResult


def _chunks(rows: list[dict], size: int) -> list[list[dict]]:
    return [rows[i : i + size] for i in range(0, len(rows), size)]


def label_sample(sample: pd.DataFrame, labeler, prompt_version: str, batch_size: int = 25,
                 workers: int = 4) -> pd.DataFrame:
    """Return item_id, pred, confidence, parse_ok for every row of `sample`.

    Items the model skipped or garbled are retried once in small batches; any
    still missing are recorded as NONE with confidence 0 and parse_ok=False.
    """
    rows = sample[["item_id", "context", "target"]].to_dict("records")
    results: dict[str, LabelResult] = {}

    def run(batches):
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for res in pool.map(lambda b: labeler.label_batch(prompt_version, b), batches):
                results.update(res)

    run(_chunks(rows, batch_size))
    missing = [r for r in rows if r["item_id"] not in results]
    if missing:
        run(_chunks(missing, 5))
    out = []
    for r in rows:
        res = results.get(r["item_id"])
        if res is None:
            out.append((r["item_id"], "NONE", 0.0, False))
        else:
            out.append((r["item_id"], res.label, res.confidence, True))
    return pd.DataFrame(out, columns=["item_id", "pred", "confidence", "parse_ok"])
