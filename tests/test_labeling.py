import json

import pandas as pd

from talklens.labeling.llm import AnthropicLabeler, MockLabeler, ResponseCache, cost_usd, parse_items, request_key
from talklens.labeling.prompts import format_items
from talklens.labeling.run import label_sample
from talklens.labeling.sampling import add_context, stratified_sample


def _utts():
    rows = []
    for corpus in ("AMI", "ICSI"):
        for i in range(40):
            label = ["NONE", "NONE", "AGREE", "DISAGREE", "DECISION"][i % 5]
            rows.append({
                "corpus": corpus, "meeting": f"{corpus}-m{i // 20}", "da_id": f"{corpus}.{i}",
                "speaker": "AB"[i % 2], "start": float(i), "end": i + 0.5, "text": f"utterance {i}",
                "label": label, "has_agreement_annotation": True, "has_decision_annotation": i < 38,
            })
    return pd.DataFrame(rows)


def test_stratified_sample_sizes_and_weights():
    utts = _utts()
    s = stratified_sample(utts, {"NONE": 4, "AGREE": 3, "DISAGREE": 2, "DECISION": 50}, seed=1)
    counts = s.groupby(["corpus", "label"]).size()
    assert counts[("AMI", "NONE")] == 4 and counts[("ICSI", "DISAGREE")] == 2
    # Two meetings lack decision annotation, so the cap is the pool size.
    assert counts[("AMI", "DECISION")] == 7
    pop = utts[utts.has_decision_annotation].groupby(["corpus", "label"]).size()
    assert (s.groupby(["corpus", "label"]).weight.sum().round(6) == pop).all()
    assert s.item_id.is_unique
    # Deterministic for a fixed seed.
    assert s.equals(stratified_sample(utts, {"NONE": 4, "AGREE": 3, "DISAGREE": 2, "DECISION": 50}, seed=1))


def test_context_window_stays_within_meeting():
    utts = _utts()
    first = add_context(pd.DataFrame([{**utts.iloc[20].to_dict(), "item_id": "u0"}]), utts)
    assert first.context.iloc[0] == ""  # first utterance of meeting AMI-m1
    third = add_context(pd.DataFrame([{**utts.iloc[23].to_dict(), "item_id": "u0"}]), utts)
    assert third.context.iloc[0].split("\n") == ["[A] utterance 20", "[B] utterance 21", "[A] utterance 22"]
    assert third.target.iloc[0] == "[B] utterance 23"


def test_parse_items_handles_noise_and_unknown_ids():
    text = 'Here you go: {"items": [{"id": "u1", "label": "agree", "confidence": 1.4},' \
           ' {"id": "u9", "label": "NONE", "confidence": 0.5}, {"id": "u2", "label": "MAYBE", "confidence": 0.5}]}'
    out = parse_items(text, ["u1", "u2"])
    assert set(out) == {"u1"}
    assert out["u1"].label == "AGREE" and out["u1"].confidence == 1.0
    assert parse_items("not json", ["u1"]) == {}


def test_cost_and_key_are_deterministic():
    usage = {"input_tokens": 1_000_000, "output_tokens": 200_000, "cache_read_input_tokens": 0}
    assert cost_usd(usage, "claude-haiku-5-5") == 0.10 + 0.10
    assert request_key({"a": 1, "b": [1, 2]}) == request_key({"b": [1, 2], "a": 1})


def test_cached_response_is_reused_without_api_call(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    cache_path = tmp_path / "cache.jsonl"
    labeler = AnthropicLabeler(model="claude-haiku-5-5", cache_path=cache_path)
    batch = [{"item_id": "u1", "context": "[A] shall we use rubber?", "target": "[B] yes, good idea"}]
    key = request_key(labeler._params("v2_defs_fewshot", format_items(batch)))
    ResponseCache(cache_path).put({
        "key": key, "response_text": json.dumps({"items": [{"id": "u1", "label": "AGREE", "confidence": 0.8}]}),
        "usage": {}, "cost_usd": 0.0,
    })
    labeler = AnthropicLabeler(model="claude-haiku-5-5", cache_path=cache_path)
    out = labeler.label_batch("v2_defs_fewshot", batch)
    assert out["u1"].label == "AGREE"
    assert labeler.stats.cache_hits == 1 and labeler.stats.new_cost_usd == 0


def test_label_sample_with_mock_retries_and_fills_missing():
    sample = pd.DataFrame({
        "item_id": ["u1", "u2", "u3"],
        "context": ["", "[A] use rubber?", ""],
        "target": ["[A] let's go with rubber", "[B] yeah", "[B] the battery is here"],
    })
    out = label_sample(sample, MockLabeler(), "v2_defs_fewshot", batch_size=2, workers=1)
    assert list(out.pred) == ["DECISION", "AGREE", "NONE"]
    assert out.parse_ok.all() and out.confidence.between(0.5, 1).all()

    class Flaky(MockLabeler):
        def label_batch(self, version, batch):
            res = super().label_batch(version, batch)
            res.pop("u3", None)
            return res

    out = label_sample(sample, Flaky(), "v1_zero_shot", batch_size=3, workers=1)
    assert out.set_index("item_id").loc["u3"].tolist() == ["NONE", 0.0, False]
