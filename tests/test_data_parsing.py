import pytest

from talklens.data import ami, icsi, nxt


def test_parse_href_range_and_single():
    h = nxt.parse_href("ES2002a.A.words.xml#id(ES2002a.A.words0)..id(ES2002a.A.words12)")
    assert (h.file, h.start, h.end) == ("ES2002a.A.words.xml", "ES2002a.A.words0", "ES2002a.A.words12")
    h = nxt.parse_href("ap-types.xml#id(apt_1)")
    assert h.start == h.end == "apt_1"
    with pytest.raises(ValueError):
        nxt.parse_href("not-an-href")


def test_ami_loader_text_times_and_labels(ami_dir):
    utts, words = ami.load(ami_dir)
    by_id = utts.set_index("da_id")
    agree = by_id.loc["ES9999a.B.dialog-act.x.1"]
    assert agree.text == "Yeah, good idea."
    assert (agree.start, agree.end) == (2.2, 3.4)
    assert agree.label == "AGREE" and agree.role == "ID"
    assert by_id.loc["ES9999a.B.dialog-act.x.2"].label == "DISAGREE"
    # Linked to a sentence in <decisions>, so DECISION even though it has no AP.
    assert by_id.loc["ES9999a.A.dialog-act.x.2"].label == "DECISION"
    # Linked only to the <abstract> section.
    assert by_id.loc["ES9999a.A.dialog-act.x.1"].label == "NONE"
    # Punctuation is not counted as a timed word.
    assert len(words) == 9 + 6


def test_icsi_loader_uses_mrda_tags(icsi_dir):
    utts, _ = icsi.load(icsi_dir)
    labels = dict(zip(utts.da_id, utts.label))
    assert labels["Bxx001.B.dialogueact1"] == "DISAGREE"
    assert labels["Bxx001.B.dialogueact2"] == "AGREE"
    assert labels["Bxx001.A.dialogueact1"] == "DECISION"
    assert set(utts.speaker) == {"me001", "fe002"}
    assert utts.set_index("da_id").loc["Bxx001.B.dialogueact1"].text == "no, Friday"
