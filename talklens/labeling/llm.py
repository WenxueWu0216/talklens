"""LLM labelers: a cached Anthropic client and a deterministic offline mock."""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from talklens.config import CACHE_DIR, DEFAULT_MODEL, LABELS, PRICING
from talklens.labeling.prompts import OUTPUT_SCHEMA, PROMPTS, format_items


@dataclass
class LabelResult:
    item_id: str
    label: str
    confidence: float
    ok: bool = True


class ResponseCache:
    """Append-only JSONL cache keyed by a hash of the full request."""

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        self._data: dict[str, dict] = {}
        if path.exists():
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        rec = json.loads(line)
                        self._data[rec["key"]] = rec

    def get(self, key: str) -> dict | None:
        return self._data.get(key)

    def put(self, record: dict) -> None:
        with self._lock:
            self._data[record["key"]] = record
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def records(self) -> list[dict]:
        return list(self._data.values())


def request_key(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def cost_usd(usage: dict, model: str) -> float:
    p = PRICING.get(model)
    if not p:
        return float("nan")
    return (
        usage.get("input_tokens", 0) * p["input"]
        + usage.get("output_tokens", 0) * p["output"]
        + usage.get("cache_creation_input_tokens", 0) * p["cache_write"]
        + usage.get("cache_read_input_tokens", 0) * p["cache_read"]
    ) / 1e6


def parse_items(text: str, expected_ids: list[str]) -> dict[str, LabelResult]:
    """Parse the model's JSON; tolerate stray text around the object."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            return {}
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError:
            return {}
    out = {}
    wanted = set(expected_ids)
    for item in data.get("items", []):
        iid, label = str(item.get("id", "")).strip(), str(item.get("label", "")).upper()
        iid = iid if iid in wanted else f"u{iid}" if f"u{iid}" in wanted else iid
        if iid in wanted and label in LABELS:
            try:
                conf = float(item.get("confidence", 0.0))
            except (TypeError, ValueError):
                conf = 0.0
            out[iid] = LabelResult(iid, label, min(max(conf, 0.0), 1.0))
    return out


@dataclass
class RunStats:
    requests: int = 0
    cache_hits: int = 0
    new_cost_usd: float = 0.0
    usage: dict = field(default_factory=lambda: {"input_tokens": 0, "output_tokens": 0,
                                                 "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0})


class AnthropicLabeler:
    """Batch labeler backed by the Messages API with structured JSON output."""

    def __init__(self, model: str = DEFAULT_MODEL, cache_path: Path | None = None, max_tokens: int = 4096):
        self.model = model
        self.max_tokens = max_tokens
        self.cache = ResponseCache(cache_path or CACHE_DIR / "llm_responses.jsonl")
        self.stats = RunStats()
        self._client = None
        self._stats_lock = threading.Lock()

    def _get_client(self):
        if self._client is None:
            if not os.environ.get("ANTHROPIC_API_KEY"):
                raise RuntimeError(
                    "ANTHROPIC_API_KEY is not set and this request is not cached. "
                    "Set the key, or run with --offline to use the mock labeler."
                )
            import anthropic

            # Pin the public endpoint so a stray ANTHROPIC_BASE_URL in the shell is not picked up.
            base_url = os.environ.get("TALKLENS_API_BASE_URL", "https://api.anthropic.com")
            self._client = anthropic.Anthropic(base_url=base_url, max_retries=6)
        return self._client

    def _params(self, prompt_version: str, user: str) -> dict:
        return {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": [{"type": "text", "text": PROMPTS[prompt_version], "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": user}],
            # A classification route: no extended thinking, low effort, schema-constrained JSON.
            "thinking": {"type": "disabled"},
            "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA}},
        }

    def label_batch(self, prompt_version: str, batch: list[dict]) -> dict[str, LabelResult]:
        user = format_items(batch)
        params = self._params(prompt_version, user)
        key = request_key(params)
        ids = [b["item_id"] for b in batch]
        rec = self.cache.get(key)
        with self._stats_lock:
            self.stats.requests += 1
        if rec is None:
            client = self._get_client()
            t0 = time.time()
            resp = client.messages.create(**params)
            text = "".join(b.text for b in resp.content if b.type == "text")
            usage = {k: int(getattr(resp.usage, k, 0) or 0) for k in RunStats().usage}
            rec = {
                "key": key,
                "model": resp.model,
                "prompt_version": prompt_version,
                "item_ids": ids,
                "stop_reason": resp.stop_reason,
                "response_text": text,
                "usage": usage,
                "cost_usd": cost_usd(usage, self.model),
                "latency_s": round(time.time() - t0, 2),
                "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            self.cache.put(rec)
            with self._stats_lock:
                self.stats.new_cost_usd += rec["cost_usd"]
                for k, v in usage.items():
                    self.stats.usage[k] += v
        else:
            with self._stats_lock:
                self.stats.cache_hits += 1
        return parse_items(rec["response_text"], ids)


# --- offline mock -----------------------------------------------------------------

_AGREE = re.compile(r"\b(yeah|yes|yep|right|exactly|agree|sure|true|good idea|okay|ok|definitely|absolutely)\b", re.I)
_DISAGREE = re.compile(r"\b(no|not|nah|don't|disagree|but|wouldn't|too expensive|doubt)\b", re.I)
_DECISION = re.compile(r"\b(let's|we'll|we will|decided|go with|we're going to|so we|final)\b", re.I)


class MockLabeler:
    """Deterministic keyword labeler with the same interface as AnthropicLabeler.

    Used by tests and CI so nothing calls the API. It is not a model of LLM
    behaviour; its numbers are meaningless and are never reported.
    """

    model = "mock"

    def __init__(self):
        self.stats = RunStats()

    @staticmethod
    def _conf(text: str, version: str) -> float:
        h = int(hashlib.md5(f"{version}:{text}".encode()).hexdigest()[:8], 16)
        return 0.5 + (h % 500) / 1000

    def label_batch(self, prompt_version: str, batch: list[dict]) -> dict[str, LabelResult]:
        self.stats.requests += 1
        out = {}
        for row in batch:
            text = row["target"].split("] ", 1)[-1]
            if prompt_version != "v1_zero_shot" and _DECISION.search(text):
                label = "DECISION"
            elif _DISAGREE.search(text) and len(text.split()) <= 12:
                label = "DISAGREE"
            elif _AGREE.search(text) and (prompt_version == "v1_zero_shot" or len(text.split()) <= 8):
                label = "AGREE"
            else:
                label = "NONE"
            out[row["item_id"]] = LabelResult(row["item_id"], label, self._conf(text, prompt_version))
        return out
