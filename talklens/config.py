"""Project-wide paths and constants."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("TALKLENS_DATA_DIR", ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
CACHE_DIR = ROOT / "cache"
RESULTS_DIR = ROOT / "results"
MOCK_RESULTS_DIR = ROOT / "results_mock"
DOCS_IMG_DIR = ROOT / "docs" / "img"

AMI_DIR = RAW_DIR / "ami"
ICSI_DIR = RAW_DIR / "icsi" / "ICSIplus"

LABELS = ["AGREE", "DISAGREE", "DECISION", "NONE"]

# Cheapest current Claude model; override with TALKLENS_MODEL.
DEFAULT_MODEL = os.environ.get("TALKLENS_MODEL", "claude-haiku-5-5")

# USD per million tokens (prompts <= 100K tokens). Used only for cost reporting.
PRICING = {
    "claude-haiku-5-5": {"input": 0.10, "output": 0.50, "cache_write": 0.125, "cache_read": 0.01},
    "claude-haiku-4-5": {"input": 1.00, "output": 5.00, "cache_write": 1.25, "cache_read": 0.10},
}
