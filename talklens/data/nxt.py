"""Small helpers for reading NITE XML Toolkit (NXT) files used by AMI and ICSI."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

NITE = "{http://nite.sourceforge.net/}"
NITE_ID = NITE + "id"

# ICSI token classes that are punctuation or clitics glued to the previous word.
ICSI_ATTACHED_CLASSES = {"CM", ".", "QUOTE", "LQUOTE", "RQUOTE", "HYPH", "SYM", "APOSS"}

_HREF_RE = re.compile(r"^(?P<file>[^#]*)#id\((?P<start>[^)]+)\)(?:\.\.id\((?P<end>[^)]+)\))?$")


@dataclass(frozen=True)
class Href:
    file: str
    start: str
    end: str


def parse_href(href: str) -> Href:
    """Parse 'file.xml#id(a)..id(b)' or 'file.xml#id(a)'."""
    m = _HREF_RE.match(href.strip())
    if not m:
        raise ValueError(f"Unrecognised NXT href: {href!r}")
    start = m.group("start")
    return Href(m.group("file"), start, m.group("end") or start)


def _to_float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


@dataclass
class WordStream:
    """All timed elements of one words file, in document order."""

    ids: list[str]
    tags: list[str]
    texts: list[str]
    starts: list[float | None]
    ends: list[float | None]
    punc: list[bool]
    index: dict[str, int]

    def span(self, start_id: str, end_id: str) -> range:
        return range(self.index[start_id], self.index[end_id] + 1)


def read_words(path: Path) -> WordStream:
    ids, tags, texts, starts, ends, punc = [], [], [], [], [], []
    root = ET.parse(path).getroot()
    for el in root:
        tag = el.tag.split("}")[-1]
        ids.append(el.get(NITE_ID))
        tags.append(tag)
        texts.append((el.text or "").strip() if tag == "w" else "")
        starts.append(_to_float(el.get("starttime")))
        ends.append(_to_float(el.get("endtime")))
        # AMI marks punctuation with punc="true"; ICSI uses a token class in c=.
        is_punc = el.get("punc") == "true" or el.get("c") in ICSI_ATTACHED_CLASSES
        punc.append(is_punc)
    return WordStream(ids, tags, texts, starts, ends, punc, {i: n for n, i in enumerate(ids)})


def join_tokens(stream: WordStream, idx: range) -> str:
    out: list[str] = []
    for i in idx:
        if stream.tags[i] != "w" or not stream.texts[i]:
            continue
        tok = stream.texts[i]
        if stream.punc[i] and out:
            out[-1] += tok
        else:
            out.append(tok)
    return " ".join(out)


def span_times(stream: WordStream, idx: range) -> tuple[float | None, float | None]:
    s = [stream.starts[i] for i in idx if stream.tags[i] == "w" and stream.starts[i] is not None]
    e = [stream.ends[i] for i in idx if stream.tags[i] == "w" and stream.ends[i] is not None]
    return (min(s) if s else None, max(e) if e else None)


def timed_words(stream: WordStream) -> list[tuple[float, float, str]]:
    """Non-punctuation words with valid timings."""
    out = []
    for tag, text, s, e, p in zip(stream.tags, stream.texts, stream.starts, stream.ends, stream.punc):
        if tag == "w" and not p and s is not None and e is not None and e >= s and text:
            out.append((s, e, text))
    return out


def decision_sentence_ids(abssumm_path: Path) -> set[str]:
    """IDs of abstractive-summary sentences that sit in the <decisions> section."""
    root = ET.parse(abssumm_path).getroot()
    ids: set[str] = set()
    for section in root.iter():
        if section.tag.split("}")[-1] == "decisions":
            for sent in section:
                sid = sent.get(NITE_ID)
                if sid:
                    ids.add(sid)
    return ids


def summlink_targets(summlink_path: Path) -> list[tuple[str, str]]:
    """(dialogue-act id, abstractive sentence id) pairs from a summlink file."""
    pairs = []
    root = ET.parse(summlink_path).getroot()
    for link in root:
        ext = abs_ = None
        for ptr in link:
            role = ptr.get("role")
            if role == "extractive":
                ext = parse_href(ptr.get("href")).start
            elif role == "abstractive":
                abs_ = parse_href(ptr.get("href")).start
        if ext and abs_:
            pairs.append((ext, abs_))
    return pairs
