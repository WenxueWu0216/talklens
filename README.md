# TalkLens

TalkLens measures how people talk and decide together in meetings, and checks how far you can trust an LLM's
"read" of a conversation.

It has two halves:

1. **Rule-based conversation measures from timestamps (no LLM).** Speaking time per speaker, overlapping speech,
   interruptions (and whether they succeed), turn-taking and floor-transfer timing, computed from word-level
   timings in the AMI and ICSI meeting corpora.
2. **An evaluated LLM labeler for semantic acts.** Claude Haiku labels utterances as `AGREE`, `DISAGREE`,
   `DECISION` or `NONE`. The labels are compared with labels derived from the corpora's human dialogue-act
   annotation (per-label precision/recall/F1, confusion matrix, Cohen's kappa). The model also gives a confidence
   score: low-confidence items are routed to human review, and a coverage vs accuracy curve shows the trade-off.
   Two prompt versions (zero-shot vs definitions + few-shot) are compared on the same utterances with McNemar's
   test and paired bootstrap confidence intervals.

The write-up of the findings is in [REPORT.md](REPORT.md).

## Data

Only freely licensed corpora are used, both from the University of Edinburgh under **CC BY 4.0**:

| Corpus | What it has | Used for |
|---|---|---|
| [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/) (manual annotations v1.6.2) | 171 meetings with word timings; dialogue acts, adjacency pairs (support/objection), decision-linked summaries, speaker roles | timing features, AGREE/DISAGREE/DECISION reference labels |
| [ICSI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/icsi/) (`ICSI_plus_NXT` v1.0) | 75 meetings with word timings; MRDA dialogue-act tags incl. accept/reject; decision-linked summaries | timing features, AGREE/DISAGREE/DECISION reference labels |

The ICSI NXT release carries the full MRDA tag set, so no LDC material is needed. Raw corpora are not committed;
`scripts/download_data.sh` fetches them (~80 MB of annotations, no audio). How the human tags map to TalkLens
labels, and the known weaknesses of that mapping, are in [docs/label_mapping.md](docs/label_mapping.md).

## Layout

```
talklens/
  data/          download, NXT parsers for AMI and ICSI, tag -> label mapping
  features/      talk spurts, speaking time, overlap, interruptions, turns (timestamps only)
  labeling/      stratified sampling, prompts, cached Anthropic labeler, offline mock
  evaluation/    precision/recall/F1, confusion matrix, Cohen's kappa, human-review routing
  experiments/   McNemar test, paired bootstrap, prompt comparison
  dashboards/    Plotly dashboards
tests/           pytest suite with small synthetic NXT fixtures (no network, no API key)
results/         committed outputs of the real run (tables, JSON, dashboards)
cache/           every LLM response, keyed by a hash of the request, so reruns cost nothing
```

## How to run

```bash
pip install -e ".[dev]"
```

```bash
scripts/download_data.sh
```

```bash
python -m talklens prepare      # parse corpora -> data/processed/*.parquet
python -m talklens features     # timing measures -> results/features/
python -m talklens sample       # 2,000-utterance stratified sample -> results/eval_sample.csv
```

The labeling step needs an Anthropic API key (copy `.env.example`, or export it in your shell; never commit it):

```bash
export ANTHROPIC_API_KEY=...
```

```bash
python -m talklens label        # both prompt versions; responses cached in cache/llm_responses.jsonl
python -m talklens evaluate     # metrics, routing curve, McNemar, bootstrap -> results/evaluation/
python -m talklens dashboards   # results/dashboards/*.html
python scripts/print_results.py # headline numbers as Markdown
```

Cached requests are never sent again, so re-running `label` after a complete run costs nothing.

**Offline mode.** Add `--offline` to any step to use a deterministic keyword-based mock instead of the API. It
writes to `results_mock/` and never touches the cache. Tests and CI use it, so they need no key and cost nothing.
Mock numbers are meaningless and are not reported anywhere.

```bash
pytest -q
```

Dashboard screenshots are rendered with headless Chromium:
`node scripts/screenshot_dashboards.js results/dashboards docs/img <path to plotly.min.js>`.

## Key results

### Conversation measures (timestamps only, all meetings)

| | AMI | ICSI |
|---|---|---|
| Meetings / hours | 171 / 96.6 h | 75 / 70.4 h |
| Speakers per meeting (median) | 4 | 6 |
| Speech in overlap (median per meeting) | 11.8% | 6.1% |
| Interruptions per hour (median) | 223 | 104 |
| Interruptions where the interrupter takes the floor | 61.6% | 70.4% |
| Speaker changes that start in overlap | 50.8% | 37.7% |
| Median gap between turns | -0.02 s | +0.34 s |
| Participation inequality, Gini of speaking time (median) | 0.20 | 0.42 |

In the 138 AMI role-play meetings the project manager holds a median 34% of the speech (equal share is 25%), is
the top speaker in 62% of meetings, and is interrupted more often than any other role (68 vs about 45 times per
hour).

### LLM labels vs human annotation

**Not run yet.** The labeling run needs `ANTHROPIC_API_KEY`, and the key wasn't available when these results were
produced. The code, sample (`results/eval_sample.csv`, 2,000 utterances) and evaluation are ready; running
`label`, `evaluate` and `dashboards` fills this section. No numbers are shown here until that real run exists.

## Dashboards

Interactive HTML in [`results/dashboards/`](results/dashboards/) (download and open locally; plotly.js loads from
its CDN).

**Participation by speaker**

![participation dashboard](docs/img/participation.png)

**Interruption and turn-taking patterns**

![interruptions dashboard](docs/img/interruptions.png)

## Limitations

* **The reference labels are derived, not native.** Neither corpus was annotated for "agreement / disagreement /
  decision" as defined here. AGREE/DISAGREE come from MRDA accept/reject tags (ICSI) and adjacency-pair
  support/objection types (AMI); DECISION comes from links to the "decisions" section of human summaries. These
  are noisy proxies (see [docs/label_mapping.md](docs/label_mapping.md)), so even a perfect reader of the
  conversation would not reach full agreement with them.
* **One label per utterance**, with precedence DECISION > DISAGREE > AGREE > NONE.
* **Stratified sample.** Rare labels are over-sampled (1,000 utterances per corpus: 400 NONE, 250 AGREE,
  175 DISAGREE, 175 DECISION). Headline per-label metrics are on this sample; re-weighted versions are in
  `results/evaluation/summary.json`.
* **Short context.** The model sees three preceding utterances and the transcript text only: no audio, prosody or
  meeting-level context.
* **Timing measures depend on thresholds** (0.5 s pause to merge words into a spurt, backchannel = under 1 s and at
  most 2 words, 0.2 s margin for interruptions). Absolute interruption counts in particular move with these
  choices; comparisons between speakers, roles and corpora are more robust than the raw rates.
* **Confidence is self-reported** by the model, not a calibrated probability; see the calibration plot.

## Licence

Code: MIT. Corpus annotations: CC BY 4.0, © the AMI and ICSI corpus authors; the committed evaluation sample
(`results/eval_sample.csv`) contains short transcript excerpts used under that licence.
