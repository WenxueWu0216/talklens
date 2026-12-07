"""Rule-based conversation measures computed from word timestamps only.

Pipeline: words -> talk spurts (per speaker, merging pauses shorter than
`max_pause`) -> speaking time, overlap, interruptions and turns.

Definitions
-----------
Talk spurt      Maximal run of one speaker's words with internal pauses < max_pause.
Backchannel     A spurt shorter than `bc_max_dur` seconds with at most `bc_max_words`
                words ("yeah", "mm-hmm"). Backchannels count as speech but do not
                take the floor and never count as interruptions.
Overlap         Time during which two or more speakers are talking.
Interruption    Speaker B starts a non-backchannel spurt while speaker A is mid-spurt
                (at least `min_into` seconds after A started and at least
                `min_into` seconds before A ends). It is *successful* if A stops
                before B does (B takes the floor), otherwise *unsuccessful*.
Turn            Consecutive non-backchannel spurts by the same speaker, not broken
                by another speaker's non-backchannel spurt.
Floor transfer  Gap between the end of one turn and the start of the next
offset (FTO)    speaker's turn; negative values mean the next turn started in overlap.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TimingParams:
    max_pause: float = 0.5
    bc_max_dur: float = 1.0
    bc_max_words: int = 2
    min_into: float = 0.2


DEFAULT = TimingParams()


def talk_spurts(words: pd.DataFrame, params: TimingParams = DEFAULT) -> pd.DataFrame:
    """Merge one meeting's words into talk spurts.

    `words` needs columns speaker, start, end (and optionally word).
    """
    cols = ["speaker", "start", "end", "n_words", "duration", "is_backchannel"]
    if words.empty:
        return pd.DataFrame(columns=cols)
    rows = []
    for speaker, grp in words.sort_values(["speaker", "start", "end"]).groupby("speaker", sort=False):
        starts = grp["start"].to_numpy(float)
        ends = grp["end"].to_numpy(float)
        cur_s, cur_e, n = starts[0], ends[0], 1
        for s, e in zip(starts[1:], ends[1:]):
            if s - cur_e < params.max_pause:
                cur_e = max(cur_e, e)
                n += 1
            else:
                rows.append((speaker, cur_s, cur_e, n))
                cur_s, cur_e, n = s, e, 1
        rows.append((speaker, cur_s, cur_e, n))
    out = pd.DataFrame(rows, columns=cols[:4])
    out["duration"] = out["end"] - out["start"]
    out["is_backchannel"] = (out["duration"] < params.bc_max_dur) & (out["n_words"] <= params.bc_max_words)
    return out.sort_values(["start", "end"]).reset_index(drop=True)


def _active_count_segments(spurts: pd.DataFrame) -> list[tuple[float, float, frozenset]]:
    """Split the timeline into segments with a constant set of active speakers."""
    events = []
    for sp, s, e in spurts[["speaker", "start", "end"]].itertuples(index=False):
        if e > s:
            events.append((s, 1, sp))
            events.append((e, -1, sp))
    events.sort(key=lambda x: (x[0], x[1]))
    active: dict[str, int] = {}
    segs = []
    prev_t = None
    for t, kind, sp in events:
        if prev_t is not None and t > prev_t and active:
            segs.append((prev_t, t, frozenset(active)))
        if kind == 1:
            active[sp] = active.get(sp, 0) + 1
        else:
            active[sp] -= 1
            if active[sp] == 0:
                del active[sp]
        prev_t = t
    return segs


def speaking_stats(spurts: pd.DataFrame) -> pd.DataFrame:
    """Per-speaker speaking time, share, overlap and backchannel counts for one meeting."""
    segs = _active_count_segments(spurts)
    speakers = sorted(spurts["speaker"].unique())
    talk = dict.fromkeys(speakers, 0.0)
    overlapped = dict.fromkeys(speakers, 0.0)
    for s, e, active in segs:
        for sp in active:
            talk[sp] += e - s
            if len(active) > 1:
                overlapped[sp] += e - s
    total = sum(talk.values())
    rows = []
    for sp in speakers:
        mine = spurts[spurts["speaker"] == sp]
        rows.append({
            "speaker": sp,
            "speaking_time_s": talk[sp],
            "speaking_share": talk[sp] / total if total else np.nan,
            "overlap_time_s": overlapped[sp],
            "overlap_pct_of_own_speech": overlapped[sp] / talk[sp] if talk[sp] else np.nan,
            "n_spurts": len(mine),
            "n_backchannels": int(mine["is_backchannel"].sum()),
            "n_words": int(mine["n_words"].sum()),
        })
    return pd.DataFrame(rows)


def overlap_summary(spurts: pd.DataFrame) -> dict:
    segs = _active_count_segments(spurts)
    speech = sum(e - s for s, e, _ in segs)
    overlap = sum(e - s for s, e, a in segs if len(a) > 1)
    return {
        "speech_time_s": speech,
        "overlap_time_s": overlap,
        "overlap_pct_of_speech": overlap / speech if speech else np.nan,
    }


def interruptions(spurts: pd.DataFrame, params: TimingParams = DEFAULT) -> pd.DataFrame:
    """Detect interruptions; one row per (interrupter spurt, interrupted spurt)."""
    cols = ["time", "interrupter", "interrupted", "successful", "overlap_s"]
    sp = spurts.reset_index(drop=True)
    starts = sp["start"].to_numpy(float)
    ends = sp["end"].to_numpy(float)
    speakers = sp["speaker"].to_numpy()
    is_bc = sp["is_backchannel"].to_numpy(bool)
    order = np.argsort(starts)
    rows = []
    for j in order:
        if is_bc[j]:
            continue
        b_start, b_end = starts[j], ends[j]
        # Candidate spurts already underway when B starts.
        cand = np.where(
            (starts < b_start - params.min_into)
            & (ends > b_start + params.min_into)
            & (speakers != speakers[j])
            & (~is_bc)
        )[0]
        for i in cand:
            rows.append((
                b_start,
                speakers[j],
                speakers[i],
                bool(ends[i] < b_end),
                min(ends[i], b_end) - b_start,
            ))
    out = pd.DataFrame(rows, columns=cols)
    out["successful"] = out["successful"].astype(bool)
    return out


def turns(spurts: pd.DataFrame) -> pd.DataFrame:
    """Collapse non-backchannel spurts into speaker turns, ordered by start."""
    main = spurts[~spurts["is_backchannel"]].sort_values(["start", "end"])
    rows: list[list] = []
    for sp, s, e in main[["speaker", "start", "end"]].itertuples(index=False):
        if rows and rows[-1][0] == sp:
            rows[-1][2] = max(rows[-1][2], e)
        else:
            rows.append([sp, s, e])
    out = pd.DataFrame(rows, columns=["speaker", "start", "end"])
    out["duration"] = out["end"] - out["start"]
    return out


def turn_taking_stats(turn_df: pd.DataFrame, meeting_duration: float) -> dict:
    if len(turn_df) == 0:
        return {"n_turns": 0}
    fto = (turn_df["start"].to_numpy()[1:] - turn_df["end"].to_numpy()[:-1]) if len(turn_df) > 1 else np.array([])
    return {
        "n_turns": len(turn_df),
        "turns_per_min": len(turn_df) / (meeting_duration / 60) if meeting_duration else np.nan,
        "mean_turn_s": float(turn_df["duration"].mean()),
        "median_turn_s": float(turn_df["duration"].median()),
        "median_fto_s": float(np.median(fto)) if fto.size else np.nan,
        "pct_transitions_overlapped": float((fto < 0).mean()) if fto.size else np.nan,
        "pct_transitions_gap_over_1s": float((fto > 1.0).mean()) if fto.size else np.nan,
    }


def transition_matrix(turn_df: pd.DataFrame) -> pd.DataFrame:
    """Counts of who takes the floor after whom."""
    prev = turn_df["speaker"].to_numpy()[:-1]
    nxt = turn_df["speaker"].to_numpy()[1:]
    return pd.crosstab(pd.Series(prev, name="from"), pd.Series(nxt, name="to"))


def gini(values) -> float:
    """Gini coefficient of participation (0 = perfectly equal)."""
    x = np.sort(np.asarray(values, float))
    if x.size == 0 or x.sum() == 0:
        return np.nan
    n = x.size
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))
