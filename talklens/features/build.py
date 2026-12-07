"""Run the timing features over every meeting and save tidy tables."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from talklens.config import PROCESSED_DIR, RESULTS_DIR
from talklens.features import timing


def build(words: pd.DataFrame, utterances: pd.DataFrame | None = None, out_dir: Path = RESULTS_DIR / "features",
          params: timing.TimingParams = timing.DEFAULT) -> dict[str, pd.DataFrame]:
    out_dir.mkdir(parents=True, exist_ok=True)
    roles = {}
    if utterances is not None and "role" in utterances:
        r = utterances[utterances["role"].fillna("") != ""]
        roles = r.drop_duplicates(["corpus", "meeting", "speaker"]).set_index(["corpus", "meeting", "speaker"])["role"].to_dict()

    spk_rows, mtg_rows, int_rows, trans_rows, fto_rows = [], [], [], [], []
    for (corpus, meeting), w in words.groupby(["corpus", "meeting"], sort=True):
        spurts = timing.talk_spurts(w, params)
        if spurts.empty:
            continue
        duration = float(spurts["end"].max() - spurts["start"].min())
        stats = timing.speaking_stats(spurts)
        ints = timing.interruptions(spurts, params)
        trn = timing.turns(spurts)

        made = ints.groupby("interrupter").size()
        made_ok = ints[ints["successful"].astype(bool)].groupby("interrupter").size()
        received = ints.groupby("interrupted").size()
        stats["corpus"], stats["meeting"] = corpus, meeting
        stats["role"] = [roles.get((corpus, meeting, s), "") for s in stats["speaker"]]
        stats["n_turns"] = stats["speaker"].map(trn.groupby("speaker").size()).fillna(0).astype(int)
        stats["interruptions_made"] = stats["speaker"].map(made).fillna(0).astype(int)
        stats["successful_interruptions_made"] = stats["speaker"].map(made_ok).fillna(0).astype(int)
        stats["interrupted_by_others"] = stats["speaker"].map(received).fillna(0).astype(int)
        stats["interruptions_made_per_hour"] = stats["interruptions_made"] / (duration / 3600)
        spk_rows.append(stats)

        m = {"corpus": corpus, "meeting": meeting, "duration_s": duration, "n_speakers": len(stats)}
        m.update(timing.overlap_summary(spurts))
        m.update(timing.turn_taking_stats(trn, duration))
        m["n_interruptions"] = len(ints)
        m["n_successful_interruptions"] = int(ints["successful"].sum()) if len(ints) else 0
        m["interruptions_per_hour"] = len(ints) / (duration / 3600)
        m["participation_gini"] = timing.gini(stats["speaking_time_s"])
        mtg_rows.append(m)

        if len(ints):
            ints = ints.assign(corpus=corpus, meeting=meeting)
            int_rows.append(ints)
        if len(trn) > 1:
            fto = trn["start"].to_numpy()[1:] - trn["end"].to_numpy()[:-1]
            fto_rows.append(pd.DataFrame({"corpus": corpus, "meeting": meeting, "fto_s": fto.round(3)}))
        tm = timing.transition_matrix(trn).stack().rename("count").reset_index()
        trans_rows.append(tm.assign(corpus=corpus, meeting=meeting))

    tables = {
        "speakers": pd.concat(spk_rows, ignore_index=True),
        "meetings": pd.DataFrame(mtg_rows),
        "interruptions": pd.concat(int_rows, ignore_index=True) if int_rows else pd.DataFrame(),
        "transitions": pd.concat(trans_rows, ignore_index=True),
        "floor_transfer_offsets": pd.concat(fto_rows, ignore_index=True),
    }
    for name, df in tables.items():
        df.to_csv(out_dir / f"{name}.csv", index=False)
    return tables


def summarize(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    m = tables["meetings"]
    agg = m.groupby("corpus").agg(
        meetings=("meeting", "count"),
        hours=("duration_s", lambda x: x.sum() / 3600),
        overlap_pct_of_speech=("overlap_pct_of_speech", "median"),
        interruptions_per_hour=("interruptions_per_hour", "median"),
        pct_successful=("n_successful_interruptions", "sum"),
        turns_per_min=("turns_per_min", "median"),
        median_fto_s=("median_fto_s", "median"),
        participation_gini=("participation_gini", "median"),
    )
    agg["pct_successful"] = agg["pct_successful"] / m.groupby("corpus")["n_interruptions"].sum()
    return agg.reset_index()


def load_words(processed_dir: Path = PROCESSED_DIR) -> pd.DataFrame:
    return pd.read_parquet(processed_dir / "words.parquet")
