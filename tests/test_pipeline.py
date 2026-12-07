"""Offline end-to-end run on the synthetic fixture corpora (no network, no API key)."""

import json

from talklens import pipeline
from talklens.dashboards.build import build_all
from talklens.data.build import build


def test_offline_pipeline_end_to_end(ami_dir, icsi_dir, tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    processed = tmp_path / "processed"
    out = tmp_path / "results"
    utts = build(ami_dir, icsi_dir, processed)
    assert set(utts.corpus) == {"AMI", "ICSI"}

    tables = pipeline.step_features(out, processed)
    assert {"speakers", "meetings", "interruptions"} <= set(tables)

    sample = pipeline.step_sample(out, processed, allocation={"NONE": 5, "AGREE": 5, "DISAGREE": 5, "DECISION": 5})
    assert len(sample) == len(utts)  # fixtures are smaller than the allocation

    cost = pipeline.step_label(out, offline=True, batch_size=2, workers=1)
    assert cost["model"] == "mock" and cost["new_cost_usd_this_run"] == 0

    summary = pipeline.step_evaluate(out, n_boot=50)
    assert set(summary["versions"]) == set(pipeline.VERSIONS)
    assert "mcnemar" in summary["comparison"]
    assert json.loads((out / "evaluation" / "summary.json").read_text())["n_items"] == len(sample)

    written = build_all(out)
    assert {p.name for p in written} == {"participation.html", "interruptions.html", "label_accuracy.html"}
