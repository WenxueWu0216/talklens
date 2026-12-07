"""Build the processed utterance and word tables from the raw corpora."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from talklens.config import AMI_DIR, ICSI_DIR, PROCESSED_DIR
from talklens.data import ami, icsi


def build(ami_dir: Path = AMI_DIR, icsi_dir: Path = ICSI_DIR, out_dir: Path = PROCESSED_DIR) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    parts_u, parts_w = [], []
    for name, loader, path in (("AMI", ami.load, ami_dir), ("ICSI", icsi.load, icsi_dir)):
        if not path.exists():
            print(f"{name}: {path} not found, skipping (run `python -m talklens download`)")
            continue
        u, w = loader(path)
        print(f"{name}: {u.meeting.nunique()} meetings, {len(u):,} dialogue acts, {len(w):,} timed words")
        parts_u.append(u)
        parts_w.append(w)
    if not parts_u:
        raise SystemExit("No corpora found.")
    utts = pd.concat(parts_u, ignore_index=True).sort_values(["corpus", "meeting", "start", "end"])
    utts = utts.reset_index(drop=True)
    words = pd.concat(parts_w, ignore_index=True)
    utts.to_parquet(out_dir / "utterances.parquet", index=False)
    words.to_parquet(out_dir / "words.parquet", index=False)
    return utts


def load_utterances(processed_dir: Path = PROCESSED_DIR) -> pd.DataFrame:
    return pd.read_parquet(processed_dir / "utterances.parquet")


def load_words(processed_dir: Path = PROCESSED_DIR) -> pd.DataFrame:
    return pd.read_parquet(processed_dir / "words.parquet")
