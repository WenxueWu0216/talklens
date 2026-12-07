# TalkLens report

*How people talk and decide together in meetings, and how far an LLM's read of the conversation can be trusted.*

## Data

* **AMI**: 171 meetings, 96.6 hours. Most are four-person design-team role plays (project manager, industrial
  designer, UI designer, marketing expert); the rest are natural meetings.
* **ICSI**: 75 natural research-group meetings, 70.4 hours, 3 to 9 speakers (median 6).

Both are CC BY 4.0 from the University of Edinburgh. Everything below comes from the committed outputs in
`results/` and can be regenerated with the commands in the README.

## 1. Who talks, and how much

Speaking time comes from word timestamps: a speaker's words are merged into talk spurts across pauses shorter than
half a second.

* **Talk is unevenly shared, more so in the research meetings.** The median meeting Gini coefficient of speaking
  time is 0.20 in AMI and 0.42 in ICSI. In a typical meeting in either corpus the most talkative person accounts for
  about 39% of all speech. ICSI meetings are larger, and several attendees say very little.
* **The chair talks most.** In the 138 AMI role-play meetings the project manager has a median 34% of the speech
  against an equal share of 25%, and is the top speaker in 62% of meetings. The three other roles sit close
  together at 20-22%.
* **Overlap is common.** A median 11.8% of speech time in AMI meetings has two or more people talking at once,
  against 6.1% in ICSI.

## 2. Interruptions and turn-taking

An *interruption* here is a non-backchannel stretch of speech that starts while someone else is mid-sentence (at
least 0.2 s into their speech and 0.2 s before they stop). It is *successful* if the person interrupted stops first.
Short "yeah"/"mm-hmm" backchannels (under 1 s and at most two words) never count.

* **The design meetings are faster and more overlapping.** AMI has a median 223 interruptions per meeting hour,
  ICSI 104. In AMI half of all speaker changes (50.8%) begin before the previous speaker has finished, and the
  median gap between turns is -0.02 s, so the next person typically starts right as the last one stops. ICSI is
  more orderly: 37.7% of changes overlap, and the median gap is +0.34 s.
* **Most interruptions work.** The interrupter ends up holding the floor in 62% of AMI and 70% of ICSI
  interruptions.
* **The chair is interrupted most.** AMI project managers interrupt others a little more than other roles do
  (median 59 vs 47-52 per hour), and they are interrupted noticeably more (68 vs 43-46 per hour). That fits a
  facilitator who keeps talking while people jump in with ideas.

These rates depend on the thresholds above; the comparisons between roles and between corpora are more trustworthy
than the absolute counts.

## 3. Can an LLM read agreement, disagreement and decisions?

**Status: not run yet.** The Claude Haiku labeling run needs an Anthropic API key, which was not available when this
report was produced. The 2,000-utterance evaluation sample (`results/eval_sample.csv`) and the full evaluation
(per-label precision/recall/F1, confusion matrix, Cohen's kappa, human-review routing, McNemar and bootstrap
comparison of the two prompts) are implemented and tested. This section will be filled in from the real run; no
numbers are reported before then.

### Setup (fixed in advance)

* **Sample.** 1,000 utterances per corpus from meetings that have both agreement and decision annotation, stratified
  by human label: 400 NONE, 250 AGREE, 175 DISAGREE, 175 DECISION. Rare labels are over-sampled. Each item carries a
  weight so metrics can be re-weighted to the natural label mix, in which NONE is 76% of AMI and 92% of ICSI
  utterances.
* **Reference labels.** MRDA accept/reject tags (ICSI) and adjacency-pair support/objection (AMI) for
  AGREE/DISAGREE; links to the "decisions" section of the human-written summaries for DECISION. See
  `docs/label_mapping.md`.
* **Model.** `claude-haiku-5-5`, extended thinking off, schema-constrained JSON output, 25 utterances per request,
  each with its three preceding utterances as context. The model returns a label and a 0-1 confidence for each item.
* **Prompts.** v1 gives the label names only. v2 adds operational definitions aligned with the annotation schemes and
  seven hand-written examples that are not drawn from the corpora.

## Caveats

* The reference labels are proxies built from annotation made for other purposes. AMI's "positive assessment" pairs
  are broad, and decision links mark utterances that *support* a decision, not only ones that state it. Agreement
  between the LLM and these labels is therefore capped below 100% even for a perfect reader.
* Each utterance is judged from its text and three lines of context, with no audio or prosody.
* The timing measures are threshold-based. Different pause or backchannel cut-offs would move the absolute numbers.
