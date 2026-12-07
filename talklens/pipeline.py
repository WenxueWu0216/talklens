"""End-to-end pipeline steps, shared by the CLI and the tests."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from talklens.config import CACHE_DIR, DEFAULT_MODEL, MOCK_RESULTS_DIR, PROCESSED_DIR, RESULTS_DIR
from talklens.labeling.prompts import PROMPTS

VERSIONS = list(PROMPTS)  # [v1_zero_shot, v2_defs_fewshot]
PRIMARY = "v2_defs_fewshot"


def results_dir(offline: bool) -> Path:
    return MOCK_RESULTS_DIR if offline else RESULTS_DIR


def _json_default(o):
    if hasattr(o, "item"):
        return o.item()
    if isinstance(o, pd.DataFrame):
        return o.to_dict("records")
    raise TypeError(type(o))


def write_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_json_default))


def step_features(out: Path, processed: Path = PROCESSED_DIR) -> dict:
    from talklens.features.build import build, summarize

    utts = pd.read_parquet(processed / "utterances.parquet")
    words = pd.read_parquet(processed / "words.parquet")
    tables = build(words, utts, out_dir=out / "features")
    summ = summarize(tables)
    summ.to_csv(out / "features" / "corpus_summary.csv", index=False)
    return tables


def step_sample(out: Path, processed: Path = PROCESSED_DIR, allocation=None, seed: int = 13) -> pd.DataFrame:
    from talklens.labeling.sampling import DEFAULT_ALLOCATION, add_context, stratified_sample

    utts = pd.read_parquet(processed / "utterances.parquet")
    sample = stratified_sample(utts, allocation or DEFAULT_ALLOCATION, seed=seed)
    sample = add_context(sample, utts)
    cols = ["item_id", "corpus", "meeting", "da_id", "speaker", "da_tag", "ap_types", "in_decision_summary",
            "label", "stratum_population", "weight", "context", "target"]
    out.mkdir(parents=True, exist_ok=True)
    sample[cols].to_csv(out / "eval_sample.csv", index=False)
    pool = utts[utts.has_agreement_annotation & utts.has_decision_annotation]
    pop = pool.groupby(["corpus", "label"]).size().rename("population").reset_index()
    pop.to_csv(out / "eval_population.csv", index=False)
    return sample[cols]


def make_labeler(offline: bool, model: str = DEFAULT_MODEL):
    from talklens.labeling.llm import AnthropicLabeler, MockLabeler

    return MockLabeler() if offline else AnthropicLabeler(model=model, cache_path=CACHE_DIR / "llm_responses.jsonl")


def step_label(out: Path, offline: bool, model: str = DEFAULT_MODEL, batch_size: int = 25, workers: int = 4) -> dict:
    from talklens.labeling.run import label_sample

    sample = pd.read_csv(out / "eval_sample.csv", keep_default_na=False)
    labeler = make_labeler(offline, model)
    for version in VERSIONS:
        preds = label_sample(sample, labeler, version, batch_size=batch_size, workers=workers)
        (out / "labels").mkdir(parents=True, exist_ok=True)
        preds.to_csv(out / "labels" / f"{version}.csv", index=False)
        print(f"{version}: {len(preds)} items, {int((~preds.parse_ok).sum())} unparsed")
    stats = labeler.stats
    cost = {"model": labeler.model, "requests_this_run": stats.requests, "cache_hits_this_run": stats.cache_hits,
            "new_cost_usd_this_run": stats.new_cost_usd, "new_usage_this_run": stats.usage}
    if not offline:
        recs = labeler.cache.records()
        totals = {k: sum(r["usage"].get(k, 0) for r in recs) for k in stats.usage}
        cost.update({"cached_requests_total": len(recs), "usage_total": totals,
                     "total_cost_usd_all_cached_requests": sum(r.get("cost_usd", 0.0) for r in recs)})
    write_json(cost, out / "llm_cost.json")
    print(json.dumps(cost, indent=2))
    return cost


def load_merged(out: Path) -> pd.DataFrame:
    sample = pd.read_csv(out / "eval_sample.csv", keep_default_na=False)
    merged = sample.copy()
    for version in VERSIONS:
        preds = pd.read_csv(out / "labels" / f"{version}.csv")
        merged = merged.merge(
            preds.rename(columns={"pred": f"pred_{version}", "confidence": f"conf_{version}",
                                  "parse_ok": f"parse_ok_{version}"}),
            on="item_id", how="left")
    return merged


def step_evaluate(out: Path, n_boot: int = 2000) -> dict:
    from talklens.evaluation.evaluate import evaluate_version
    from talklens.experiments.prompt_comparison import compare

    merged = load_merged(out)
    summary = {"n_items": int(len(merged)), "versions": {}}
    for version in VERSIONS:
        df = merged.rename(columns={f"pred_{version}": "pred", f"conf_{version}": "confidence",
                                    f"parse_ok_{version}": "parse_ok"})
        res = evaluate_version(df, n_boot=n_boot)
        vdir = out / "evaluation" / version
        vdir.mkdir(parents=True, exist_ok=True)
        res["per_label"].to_csv(vdir / "per_label.csv", index=False)
        res["per_label_weighted"].to_csv(vdir / "per_label_population_weighted.csv", index=False)
        res["confusion"].to_csv(vdir / "confusion.csv")
        res["coverage_curve"].to_csv(vdir / "coverage_curve.csv", index=False)
        res["calibration"].to_csv(vdir / "calibration.csv", index=False)
        summary["versions"][version] = {
            "overall": res["overall"],
            "population_weighted": res["population_weighted"],
            "per_label": res["per_label"].round(4).to_dict("records"),
            "per_label_population_weighted": res["per_label_weighted"].round(4).to_dict("records"),
            "confusion": res["confusion"].astype(int).to_dict(),
            "by_corpus": res["by_corpus"],
            "operating_points": res["operating_points"],
            "ece": res["ece"],
            "parse_failures": res["parse_failures"],
        }
    comparison = compare(merged, VERSIONS[0], VERSIONS[1], n_boot=n_boot)
    summary["comparison"] = comparison
    write_json(summary, out / "evaluation" / "summary.json")
    write_json(comparison, out / "evaluation" / "prompt_comparison.json")
    return summary
