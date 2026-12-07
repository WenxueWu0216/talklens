"""Mapping from each corpus's human annotations to TalkLens labels.

TalkLens uses one label per utterance: AGREE, DISAGREE, DECISION or NONE.
When an utterance qualifies for more than one, the rarer and more specific label
wins: DECISION > DISAGREE > AGREE > NONE. See docs/label_mapping.md.
"""

from __future__ import annotations

import re

PRECEDENCE = ["DECISION", "DISAGREE", "AGREE"]

# ICSI MRDA tags (Dhillon et al., 2004). Only explicit accept/reject tags are used;
# backchannels (b), acknowledgements (bk), assessments (ba) and yes/no answers
# (ny/nn/na/ng) are not agreement in MRDA and map to NONE.
MRDA_AGREE = {"aa", "aap"}  # accept, partial accept
MRDA_DISAGREE = {"ar", "arp"}  # reject, partial reject

# AMI adjacency-pair relation types (ap-types.xml). The label goes to the second
# part (the response) of the pair.
AMI_AP_AGREE = {"POS", "PART"}  # support / positive assessment, partial agreement
AMI_AP_DISAGREE = {"NEG"}  # objection / negative assessment


def mrda_tags(da_type: str) -> set[str]:
    """Split an MRDA label such as 's^aa|s^rt' or 'fg|s^ar' into atomic tags."""
    if not da_type:
        return set()
    return {t for t in re.split(r"[\^|:.]", da_type) if t}


def resolve(flags: set[str]) -> str:
    for label in PRECEDENCE:
        if label in flags:
            return label
    return "NONE"


def icsi_label(da_type: str, in_decision_summary: bool) -> str:
    tags = mrda_tags(da_type)
    flags = set()
    if in_decision_summary:
        flags.add("DECISION")
    if tags & MRDA_DISAGREE:
        flags.add("DISAGREE")
    if tags & MRDA_AGREE:
        flags.add("AGREE")
    return resolve(flags)


def ami_label(ap_types_as_target: set[str], in_decision_summary: bool) -> str:
    flags = set()
    if in_decision_summary:
        flags.add("DECISION")
    if ap_types_as_target & AMI_AP_DISAGREE:
        flags.add("DISAGREE")
    if ap_types_as_target & AMI_AP_AGREE:
        flags.add("AGREE")
    return resolve(flags)
