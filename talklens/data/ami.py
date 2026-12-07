"""Load AMI Meeting Corpus annotations (manual release 1.6.2, NXT format)."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import pandas as pd

from talklens.data import nxt
from talklens.data.labels import ami_label


def _ontology_names(path: Path) -> dict[str, str]:
    root = ET.parse(path).getroot()
    return {el.get(nxt.NITE_ID): el.get("name") for el in root.iter() if el.get(nxt.NITE_ID)}


def _speaker_roles(ami_dir: Path) -> dict[tuple[str, str], str]:
    path = ami_dir / "corpusResources" / "meetings.xml"
    roles: dict[tuple[str, str], str] = {}
    if not path.exists():
        return roles
    for meeting in ET.parse(path).getroot():
        obs = meeting.get("observation")
        for spk in meeting:
            if spk.get("nxt_agent"):
                roles[(obs, spk.get("nxt_agent"))] = spk.get("role") or ""
    return roles


def _adjacency_targets(path: Path, ap_names: dict[str, str]) -> dict[str, set[str]]:
    """Map each response dialogue act to the relation types it carries."""
    targets: dict[str, set[str]] = defaultdict(set)
    for pair in ET.parse(path).getroot():
        rel = target = None
        for ptr in pair:
            role = ptr.get("role")
            if role == "type":
                rel = ap_names.get(nxt.parse_href(ptr.get("href")).start)
            elif role == "target":
                target = nxt.parse_href(ptr.get("href")).start
        if rel and target:
            targets[target].add(rel)
    return targets


def _decision_das(ami_dir: Path, meeting: str) -> set[str] | None:
    abss = ami_dir / "abstractive" / f"{meeting}.abssumm.xml"
    link = ami_dir / "extractive" / f"{meeting}.summlink.xml"
    if not (abss.exists() and link.exists()):
        return None
    decision_sents = nxt.decision_sentence_ids(abss)
    return {da for da, sent in nxt.summlink_targets(link) if sent in decision_sents}


def meetings(ami_dir: Path) -> list[str]:
    names = {p.name.split(".")[0] for p in (ami_dir / "words").glob("*.words.xml")}
    return sorted(names)


def load(ami_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (utterances, words) tables for every AMI meeting with dialogue acts."""
    onto = ami_dir / "ontologies"
    da_names = _ontology_names(onto / "da-types.xml")
    ap_names = _ontology_names(onto / "ap-types.xml")
    roles = _speaker_roles(ami_dir)

    utt_rows, word_rows = [], []
    for meeting in meetings(ami_dir):
        da_files = sorted((ami_dir / "dialogueActs").glob(f"{meeting}.*.dialog-act.xml"))
        ap_file = ami_dir / "dialogueActs" / f"{meeting}.adjacency-pairs.xml"
        ap_targets = _adjacency_targets(ap_file, ap_names) if ap_file.exists() else {}
        decision_das = _decision_das(ami_dir, meeting)

        for words_file in sorted((ami_dir / "words").glob(f"{meeting}.*.words.xml")):
            speaker = words_file.name.split(".")[1]
            stream = nxt.read_words(words_file)
            for s, e, w in nxt.timed_words(stream):
                word_rows.append(("AMI", meeting, speaker, s, e, w))

            da_file = ami_dir / "dialogueActs" / f"{meeting}.{speaker}.dialog-act.xml"
            if da_file not in da_files:
                continue
            for dact in ET.parse(da_file).getroot():
                da_id = dact.get(nxt.NITE_ID)
                da_type, idx = "", range(0)
                for child in dact:
                    if child.get("role") == "da-aspect":
                        da_type = da_names.get(nxt.parse_href(child.get("href")).start, "")
                    elif child.tag == nxt.NITE + "child":
                        h = nxt.parse_href(child.get("href"))
                        idx = stream.span(h.start, h.end)
                text = nxt.join_tokens(stream, idx)
                start, end = nxt.span_times(stream, idx)
                if not text or start is None:
                    continue
                aps = ap_targets.get(da_id, set())
                in_dec = bool(decision_das and da_id in decision_das)
                utt_rows.append({
                    "corpus": "AMI",
                    "meeting": meeting,
                    "da_id": da_id,
                    "speaker": speaker,
                    "role": roles.get((meeting, speaker), ""),
                    "start": start,
                    "end": end,
                    "text": text,
                    "da_tag": da_type,
                    "ap_types": ",".join(sorted(aps)),
                    "in_decision_summary": in_dec,
                    "has_agreement_annotation": ap_file.exists(),
                    "has_decision_annotation": decision_das is not None,
                    "label": ami_label(aps, in_dec),
                })

    utts = pd.DataFrame(utt_rows)
    words = pd.DataFrame(word_rows, columns=["corpus", "meeting", "speaker", "start", "end", "word"])
    return utts, words


_SCENARIO = re.compile(r"^(ES|IS|TS)\d{4}[a-d]$")


def is_scenario_meeting(meeting: str) -> bool:
    return bool(_SCENARIO.match(meeting))
