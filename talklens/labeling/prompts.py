"""Prompt versions compared in the paired experiment.

v1_zero_shot      Label names only.
v2_defs_fewshot   Operational definitions aligned with the human annotation
                  schemes, plus a handful of hand-written examples (written for
                  this project, not taken from the corpora, so the evaluation
                  sample cannot leak into the prompt).
Both share the same output schema so that only the instructions differ.
"""

from __future__ import annotations

from talklens.config import LABELS

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "label": {"type": "string", "enum": LABELS},
                    "confidence": {"type": "number"},
                },
                "required": ["id", "label", "confidence"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["items"],
    "additionalProperties": False,
}

_OUTPUT_RULES = """\
You will receive numbered items. Each item has a few preceding lines of context and one TARGET line, \
formatted as [speaker] text. Label only the TARGET line; the context is there to help you interpret it.
Return one entry per item with its id, a label from AGREE, DISAGREE, DECISION, NONE, and a confidence \
between 0 and 1: your estimated probability that the label is correct."""

V1 = f"""You label utterances from transcribed work meetings.

Labels: AGREE, DISAGREE, DECISION, NONE.

{_OUTPUT_RULES}"""

V2 = f"""You label utterances from transcribed work meetings (design teams and research groups). \
Transcripts are spoken language with disfluencies and fragments.

Label definitions (choose exactly one; if several apply use the first in this order: DECISION, \
DISAGREE, AGREE, NONE):
- DECISION: the target states, proposes for adoption, or confirms an outcome the group settles on \
(what will be built, chosen, dropped, scheduled or done), e.g. "so we'll go with the rubber case", \
"OK, the price stays at twenty-five euros". Utterances that carry the content of a settled choice \
count, even if phrased as a statement of fact about the plan.
- DISAGREE: the target rejects, objects to, or negatively evaluates a proposal, claim or opinion \
made by someone else, fully or partly ("no, that's too expensive", "I'm not sure that works", \
"well, not just expensive").
- AGREE: the target accepts, supports or positively evaluates a proposal, claim or opinion made by \
someone else, fully or partly ("yeah, good idea", "exactly", "right, that makes sense"). A bare \
"yeah"/"right"/"OK" counts as AGREE only when it responds to a proposal or opinion; when it just \
signals "I'm listening" or answers a factual question, use NONE.
- NONE: everything else: informing, asking, suggesting new ideas, backchannels, answers to factual \
questions, floor-holding, off-topic talk.

Examples:
Context: [A] I think the buttons should be bigger for older users.
TARGET: [B] Yeah, definitely, that would help a lot.  -> AGREE (0.9)

Context: [C] We could add a voice recognition module.
TARGET: [A] Hmm, but that would blow the budget.  -> DISAGREE (0.85)

Context: [B] So the options are yellow or grey. | [D] Yellow fits the company colours.
TARGET: [B] OK, so yellow it is then.  -> DECISION (0.85)

Context: [A] and the battery sits in the back,
TARGET: [B] mm-hmm.  -> NONE (0.85)

Context: [A] Did you send the file yesterday?
TARGET: [C] Yes, last night.  -> NONE (0.8)

Context: [D] We should meet again on Thursday to finish the prototype.
TARGET: [A] Thursday works, let's do that.  -> DECISION (0.7)

Context: [B] The current remotes are too complicated.
TARGET: [C] Right.  -> AGREE (0.6)

{_OUTPUT_RULES}"""

PROMPTS = {"v1_zero_shot": V1, "v2_defs_fewshot": V2}


def format_items(batch) -> str:
    """Render a batch (iterable of dict-like rows) into the user message."""
    blocks = []
    for row in batch:
        ctx = row["context"] or "(start of meeting)"
        ctx = "\n".join("  " + line for line in ctx.split("\n"))
        blocks.append(f"Item {row['item_id']}\nContext:\n{ctx}\nTARGET:\n  {row['target']}")
    return "\n\n".join(blocks)
