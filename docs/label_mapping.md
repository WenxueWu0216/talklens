# How human annotations become TalkLens labels

TalkLens gives each utterance (one dialogue act) exactly one label: `AGREE`, `DISAGREE`, `DECISION` or `NONE`.
Neither corpus was annotated with this label set, so the "human" labels are derived from the annotation each
corpus does have. The mapping is implemented in [`talklens/data/labels.py`](../talklens/data/labels.py) and tested in
[`tests/test_label_mapping.py`](../tests/test_label_mapping.py).

## Sources

| Corpus | Release | Licence | What we use |
|---|---|---|---|
| AMI Meeting Corpus | manual annotations v1.6.2 | CC BY 4.0 | word timings, dialogue acts, adjacency pairs, abstractive/extractive summary links, speaker roles |
| ICSI Meeting Corpus | `ICSI_plus_NXT` v1.0 (Edinburgh NXT release) | CC BY 4.0 | word timings, MRDA dialogue-act tags, abstractive/extractive summary links |

Both are downloaded from `groups.inf.ed.ac.uk` by `scripts/download_data.sh`. No LDC material is used. The ICSI
NXT release carries the full MRDA tag set (the same annotation as the ICSI MRDA corpus), so a separate MRDA download
was not needed.

## AGREE / DISAGREE

**ICSI (MRDA tags).** A dialogue-act label such as `s^aa|s^rt` is split on `^`, `|`, `:` and `.` into atomic tags.

| MRDA tag | Meaning | TalkLens |
|---|---|---|
| `aa` | accept | AGREE |
| `aap` | partial accept | AGREE |
| `ar` | reject | DISAGREE |
| `arp` | partial reject | DISAGREE |
| `b`, `bk`, `ba`, `bh` | backchannel, acknowledge, assessment/appreciation, rhetorical backchannel | NONE |
| `ny`, `nn`, `na`, `ng`, `no` | answers to questions | NONE |
| `am` | maybe | NONE |

MRDA separates *accepting a proposal* (`aa`) from *signalling that you heard* (`b`, `bk`), so only `aa`/`aap` count as
agreement. Answers to yes/no questions are not agreement with an opinion and map to NONE.

**AMI (adjacency pairs).** AMI dialogue-act types (inform, assess, suggest, ...) have no agree/disagree category, but
AMI's adjacency-pair layer links a first part to a response and types the relation. The label goes to the response
(the pair's `target`; in 98% of pairs it starts after the `source`).

| AMI adjacency-pair type | Gloss | TalkLens |
|---|---|---|
| `POS` | support / positive assessment | AGREE |
| `PART` | partial agreement / support | AGREE |
| `NEG` | objection / negative assessment | DISAGREE |
| `UNC` | uncertain | NONE |
| `ELA` | elaboration | NONE |

## DECISION

Neither corpus tags decisions at the dialogue-act level. Both have abstractive summaries with a `<decisions>`
section, and annotators linked extractive-summary dialogue acts to the abstractive sentences they support
(`summlink` files). A dialogue act linked to a sentence in the `<decisions>` section is labelled DECISION. This
follows the "decision-related dialogue act" definition used in decision-detection work on AMI
(Hsueh & Moore, 2007).

Meetings without these summary links (2 AMI, 16 ICSI meetings) cannot have DECISION labels and are excluded from the
evaluation pool.

## Precedence

When more than one label applies, the rarer and more specific label wins:
`DECISION > DISAGREE > AGREE > NONE`. The LLM prompt (v2) uses the same order.

## Known weaknesses of the mapping

These are properties of the reference labels, not of the LLM, and they cap the agreement any labeler can reach:

* **AMI `POS` is broad.** It covers any supportive or positive response, including an answer like "No." that agrees
  with a negative statement and assessments that only loosely respond to the previous speaker. AGREE is 20% of AMI
  dialogue acts but only 4% of ICSI ones.
* **DECISION is about relevance, not form.** Summary links mark utterances that *support* a decision sentence: the
  reasoning, the option being discussed, the facts that led to it. Many are plain informative statements
  ("it should be cheap if we avoid electrical connections"), not decision statements.
* **Accept vs. backchannel in MRDA is subtle.** A bare "yeah" can be `aa` (accept) or `b`/`bk` depending on prosody
  and on what it answers, which text plus three lines of context cannot always recover.
* **One label per utterance.** An utterance that both agrees and states the decision gets DECISION only.

## Evaluation pool and sample

Pool = dialogue acts in meetings that have both the agreement layer and decision links: 137 AMI and 59 ICSI meetings.

| Label | AMI pool | ICSI pool | Sampled per corpus |
|---|---|---|---|
| NONE | 82,241 | 78,947 | 400 |
| AGREE | 22,438 | 4,665 | 250 |
| DISAGREE | 2,309 | 899 | 175 |
| DECISION | 1,360 | 1,040 | 175 |

Rare labels are over-sampled so each has enough items for per-label precision and recall. Every sampled item
carries a weight (stratum population / stratum sample size), and `results/evaluation/summary.json` also reports
metrics re-weighted to the natural label distribution.
