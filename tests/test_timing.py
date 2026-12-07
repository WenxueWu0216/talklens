import numpy as np
import pandas as pd
import pytest

from talklens.features import timing


def words(rows):
    return pd.DataFrame(rows, columns=["speaker", "start", "end", "word"])


def spurts(rows):
    df = pd.DataFrame(rows, columns=["speaker", "start", "end", "n_words"])
    df["duration"] = df["end"] - df["start"]
    df["is_backchannel"] = (df["duration"] < 1.0) & (df["n_words"] <= 2)
    return df


def test_spurts_merge_short_pauses_only():
    w = words([
        ("A", 0.0, 0.5, "so"), ("A", 0.6, 1.0, "we"),  # 0.1s pause -> same spurt
        ("A", 2.0, 2.5, "then"),  # 1.0s pause -> new spurt
        ("B", 0.2, 0.4, "yeah"),
    ])
    sp = timing.talk_spurts(w)
    a = sp[sp.speaker == "A"].reset_index(drop=True)
    assert list(zip(a.start, a.end, a.n_words)) == [(0.0, 1.0, 2), (2.0, 2.5, 1)]
    b = sp[sp.speaker == "B"].iloc[0]
    assert bool(b.is_backchannel)


def test_speaking_time_and_overlap():
    sp = spurts([("A", 0, 10, 20), ("B", 8, 12, 8), ("C", 20, 21, 1)])
    stats = timing.speaking_stats(sp).set_index("speaker")
    assert stats.loc["A", "speaking_time_s"] == 10
    assert stats.loc["B", "speaking_time_s"] == 4
    assert stats.loc["A", "overlap_time_s"] == 2
    assert stats.loc["B", "overlap_pct_of_own_speech"] == pytest.approx(0.5)
    assert stats["speaking_share"].sum() == pytest.approx(1.0)
    summary = timing.overlap_summary(sp)
    # Union of speech is 0-12 and 20-21 = 13s, with 2s overlapped.
    assert summary["speech_time_s"] == 13
    assert summary["overlap_time_s"] == 2


def test_overlap_counts_same_speaker_once():
    sp = spurts([("A", 0, 5, 10), ("A", 4, 6, 3)])  # self-overlap is not overlap
    assert timing.overlap_summary(sp)["overlap_time_s"] == 0


def test_interruption_successful_and_unsuccessful():
    sp = spurts([
        ("A", 0, 10, 20),
        ("B", 5, 15, 15),  # starts mid-A, A stops first -> successful
        ("C", 12, 13, 3),  # starts mid-B, B keeps going -> unsuccessful
    ])
    ints = timing.interruptions(sp)
    assert len(ints) == 2
    first = ints.iloc[0]
    assert (first.interrupter, first.interrupted, bool(first.successful)) == ("B", "A", True)
    assert first.overlap_s == 5
    second = ints.iloc[1]
    assert (second.interrupter, second.interrupted, bool(second.successful)) == ("C", "B", False)


def test_backchannels_and_turn_end_overlaps_are_not_interruptions():
    sp = spurts([
        ("A", 0, 10, 20),
        ("B", 3, 3.4, 1),  # backchannel
        ("C", 9.9, 14, 8),  # starts 0.1s before A ends: a smooth handover
    ])
    assert timing.interruptions(sp).empty


def test_turns_and_transitions():
    sp = spurts([
        ("A", 0, 2, 5), ("B", 1.0, 1.3, 1),  # B backchannel does not break A's turn
        ("A", 2.5, 4, 4),
        ("B", 4.5, 6, 4),
        ("A", 5.5, 8, 6),
    ])
    t = timing.turns(sp)
    assert list(t.speaker) == ["A", "B", "A"]
    assert (t.iloc[0].start, t.iloc[0].end) == (0, 4)
    stats = timing.turn_taking_stats(t, meeting_duration=60)
    assert stats["n_turns"] == 3
    assert stats["turns_per_min"] == 3
    # FTOs: 4.5-4 = 0.5, 5.5-6 = -0.5
    assert stats["median_fto_s"] == pytest.approx(0.0)
    assert stats["pct_transitions_overlapped"] == 0.5
    tm = timing.transition_matrix(t)
    assert tm.loc["A", "B"] == 1 and tm.loc["B", "A"] == 1


def test_gini():
    assert timing.gini([1, 1, 1, 1]) == pytest.approx(0)
    assert timing.gini([0, 0, 0, 4]) == pytest.approx(0.75)
    assert np.isnan(timing.gini([]))
