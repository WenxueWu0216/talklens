"""Tiny synthetic AMI- and ICSI-style corpora written to a temp dir."""

from __future__ import annotations

from pathlib import Path

import pytest

NS = 'xmlns:nite="http://nite.sourceforge.net/"'
HDR = '<?xml version="1.0" encoding="ISO-8859-1" standalone="yes"?>\n'


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(HDR + text, encoding="latin-1")


def _ami_words(meeting: str, spk: str, words: list[tuple[str, float, float]]) -> str:
    rows = []
    for i, (w, s, e) in enumerate(words):
        punc = ' punc="true"' if w in {",", ".", "?"} else ""
        rows.append(f'<w nite:id="{meeting}.{spk}.words{i}" starttime="{s}" endtime="{e}"{punc}>{w}</w>')
    return f'<nite:root nite:id="{meeting}.{spk}.words" {NS}>' + "".join(rows) + "</nite:root>"


@pytest.fixture
def ami_dir(tmp_path: Path) -> Path:
    root = tmp_path / "ami"
    m = "ES9999a"
    _write(root / "ontologies" / "da-types.xml", f'''<da-type nite:id="cmrda" name="da-type" {NS}>
      <da-type nite:id="ami_da_4" name="inf"/><da-type nite:id="ami_da_6" name="sug"/>
      <da-type nite:id="ami_da_9" name="ass"/></da-type>''')
    _write(root / "ontologies" / "ap-types.xml", f'''<ap-type nite:id="apt_0" name="root" {NS}>
      <ap-type nite:id="apt_1" name="POS"/><ap-type nite:id="apt_2" name="NEG"/>
      <ap-type nite:id="apt_5" name="ELA"/></ap-type>''')
    _write(root / "corpusResources" / "meetings.xml", f'''<nite:root nite:id="m" {NS}>
      <meeting nite:id="m1" observation="{m}"><speaker nite:id="s1" nxt_agent="A" role="PM"/>
      <speaker nite:id="s2" nxt_agent="B" role="ID"/></meeting></nite:root>''')
    # A: "We should use rubber ." (0-2s), "So we'll go with rubber ." (6-8s)
    a_words = [("We", 0.0, 0.4), ("should", 0.4, 0.8), ("use", 0.8, 1.2), ("rubber", 1.2, 2.0), (".", 2.0, 2.0),
               ("So", 6.0, 6.3), ("we'll", 6.3, 6.8), ("go", 6.8, 7.0), ("with", 7.0, 7.4), ("rubber", 7.4, 8.0),
               (".", 8.0, 8.0)]
    # B: "Yeah , good idea ." (2.2-3.4s), "No , too expensive ." (4-5.5s)
    b_words = [("Yeah", 2.2, 2.5), (",", 2.5, 2.5), ("good", 2.6, 3.0), ("idea", 3.0, 3.4), (".", 3.4, 3.4),
               ("No", 4.0, 4.3), (",", 4.3, 4.3), ("too", 4.4, 4.8), ("expensive", 4.8, 5.5), (".", 5.5, 5.5)]
    _write(root / "words" / f"{m}.A.words.xml", _ami_words(m, "A", a_words))
    _write(root / "words" / f"{m}.B.words.xml", _ami_words(m, "B", b_words))

    def dact(spk, n, da, a, b):
        return (f'<dact nite:id="{m}.{spk}.dialog-act.x.{n}">'
                f'<nite:pointer role="da-aspect" href="da-types.xml#id({da})"/>'
                f'<nite:child href="{m}.{spk}.words.xml#id({m}.{spk}.words{a})..id({m}.{spk}.words{b})"/></dact>')

    _write(root / "dialogueActs" / f"{m}.A.dialog-act.xml",
           f'<nite:root nite:id="x" {NS}>' + dact("A", 1, "ami_da_6", 0, 4) + dact("A", 2, "ami_da_4", 5, 10) + "</nite:root>")
    _write(root / "dialogueActs" / f"{m}.B.dialog-act.xml",
           f'<nite:root nite:id="x" {NS}>' + dact("B", 1, "ami_da_9", 0, 4) + dact("B", 2, "ami_da_9", 5, 9) + "</nite:root>")

    def ap(n, typ, src, tgt):
        return (f'<adjacency-pair nite:id="ap.{n}"><nite:pointer role="type" href="ap-types.xml#id({typ})"/>'
                f'<nite:pointer role="source" href="{src[0]}#id({src[1]})"/>'
                f'<nite:pointer role="target" href="{tgt[0]}#id({tgt[1]})"/></adjacency-pair>')

    a1 = (f"{m}.A.dialog-act.xml", f"{m}.A.dialog-act.x.1")
    b1 = (f"{m}.B.dialog-act.xml", f"{m}.B.dialog-act.x.1")
    b2 = (f"{m}.B.dialog-act.xml", f"{m}.B.dialog-act.x.2")
    _write(root / "dialogueActs" / f"{m}.adjacency-pairs.xml",
           f'<nite:root nite:id="x" {NS}>' + ap(1, "apt_1", a1, b1) + ap(2, "apt_2", a1, b2) + "</nite:root>")
    _write(root / "abstractive" / f"{m}.abssumm.xml", f'''<nite:root {NS}>
      <abstract nite:id="ab.1"><sentence nite:id="s.1">They discussed materials.</sentence></abstract>
      <decisions nite:id="dec.1"><sentence nite:id="s.2">The case will be rubber.</sentence></decisions>
      </nite:root>''')
    _write(root / "extractive" / f"{m}.summlink.xml", f'''<nite:root nite:id="x" {NS}>
      <summlink nite:id="l1"><nite:pointer role="extractive" href="{m}.A.dialog-act.xml#id({m}.A.dialog-act.x.2)"/>
      <nite:pointer role="abstractive" href="{m}.abssumm.xml#id(s.2)"/></summlink>
      <summlink nite:id="l2"><nite:pointer role="extractive" href="{m}.A.dialog-act.xml#id({m}.A.dialog-act.x.1)"/>
      <nite:pointer role="abstractive" href="{m}.abssumm.xml#id(s.1)"/></summlink></nite:root>''')
    return root


@pytest.fixture
def icsi_dir(tmp_path: Path) -> Path:
    root = tmp_path / "icsi"
    m = "Bxx001"

    def words(ch, toks):
        rows = []
        for i, (w, s, e, c) in enumerate(toks):
            rows.append(f'<w nite:id="{m}.{ch}.w.{i}" starttime="{s}" endtime="{e}" c="{c}">{w}</w>')
        return f'<nite:root nite:id="{m}.{ch}.words" {NS}>' + "".join(rows) + "</nite:root>"

    _write(root / "Words" / f"{m}.A.words.xml", words("A", [
        ("we", 0.0, 0.3, "W"), ("ship", 0.3, 0.8, "W"), ("Tuesday", 0.8, 1.5, "W"), (".", 1.5, 1.5, "."),
    ]))
    _write(root / "Words" / f"{m}.B.words.xml", words("B", [
        ("no", 1.2, 1.5, "W"), (",", 1.5, 1.5, "CM"), ("Friday", 1.6, 2.2, "W"),
        ("yeah", 3.0, 3.3, "W"),
    ]))

    def da(ch, n, typ, a, b, s, e, part):
        return (f'<dialogueact nite:id="{m}.{ch}.dialogueact{n}" starttime="{s}" endtime="{e}" type="{typ}" '
                f'participant="{part}"><nite:child href="{m}.{ch}.words.xml#id({m}.{ch}.w.{a})..id({m}.{ch}.w.{b})"/>'
                f'</dialogueact>')

    _write(root / "DialogueActs" / f"{m}.A.dialogue-acts.xml",
           f'<nite:root nite:id="x" {NS}>' + da("A", 1, "s", 0, 3, 0.0, 1.5, "me001") + "</nite:root>")
    _write(root / "DialogueActs" / f"{m}.B.dialogue-acts.xml",
           f'<nite:root nite:id="x" {NS}>' + da("B", 1, "s^ar|s", 0, 2, 1.2, 2.2, "fe002")
           + da("B", 2, "s^aa", 3, 3, 3.0, 3.3, "fe002") + "</nite:root>")
    summ = root / "Contributions" / "Summarization"
    _write(summ / "abstractive" / f"{m}.abssumm.xml", f'''<nite:root {NS}><decisions nite:id="d">
      <sentence nite:id="{m}.s.1">Ship Tuesday.</sentence></decisions></nite:root>''')
    _write(summ / "extractive" / f"{m}.summlink.xml", f'''<nite:root nite:id="x" {NS}>
      <summlink nite:id="l1"><nite:pointer role="extractive" href="{m}.A.dialogue-acts.xml#id({m}.A.dialogueact1)"/>
      <nite:pointer role="abstractive" href="{m}.abssumm.xml#id({m}.s.1)"/></summlink></nite:root>''')
    return root
