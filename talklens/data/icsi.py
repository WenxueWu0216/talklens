"""Load the ICSI Meeting Corpus NXT release with MRDA dialogue-act tags."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

from talklens.data import nxt
from talklens.data.labels import icsi_label


def _decision_das(icsi_dir: Path, meeting: str) -> set[str] | None:
    base = icsi_dir / "Contributions" / "Summarization"
    abss = base / "abstractive" / f"{meeting}.abssumm.xml"
    link = base / "extractive" / f"{meeting}.summlink.xml"
    if not (abss.exists() and link.exists()):
        return None
    decision_sents = nxt.decision_sentence_ids(abss)
    return {da for da, sent in nxt.summlink_targets(link) if sent in decision_sents}


def meetings(icsi_dir: Path) -> list[str]:
    return sorted({p.name.split(".")[0] for p in (icsi_dir / "Words").glob("*.words.xml")})


def load(icsi_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    utt_rows, word_rows = [], []
    for meeting in meetings(icsi_dir):
        decision_das = _decision_das(icsi_dir, meeting)
        for words_file in sorted((icsi_dir / "Words").glob(f"{meeting}.*.words.xml")):
            channel = words_file.name.split(".")[1]
            stream = nxt.read_words(words_file)
            da_file = icsi_dir / "DialogueActs" / f"{meeting}.{channel}.dialogue-acts.xml"
            if not da_file.exists():
                continue
            participant = None
            for da in ET.parse(da_file).getroot():
                participant = participant or da.get("participant")
                idx = range(0)
                for child in da:
                    if child.tag == nxt.NITE + "child":
                        h = nxt.parse_href(child.get("href"))
                        idx = stream.span(h.start, h.end)
                text = nxt.join_tokens(stream, idx)
                start = nxt._to_float(da.get("starttime"))
                end = nxt._to_float(da.get("endtime"))
                if start is None or end is None:
                    start, end = nxt.span_times(stream, idx)
                if not text or start is None:
                    continue
                da_id = da.get(nxt.NITE_ID)
                in_dec = bool(decision_das and da_id in decision_das)
                da_type = da.get("type") or ""
                utt_rows.append({
                    "corpus": "ICSI",
                    "meeting": meeting,
                    "da_id": da_id,
                    "speaker": da.get("participant") or channel,
                    "role": "",
                    "start": start,
                    "end": end,
                    "text": text,
                    "da_tag": da_type,
                    "ap_types": "",
                    "in_decision_summary": in_dec,
                    "has_agreement_annotation": True,
                    "has_decision_annotation": decision_das is not None,
                    "label": icsi_label(da_type, in_dec),
                })
            speaker = participant or channel
            for s, e, w in nxt.timed_words(stream):
                word_rows.append(("ICSI", meeting, speaker, s, e, w))

    utts = pd.DataFrame(utt_rows)
    words = pd.DataFrame(word_rows, columns=["corpus", "meeting", "speaker", "start", "end", "word"])
    return utts, words
