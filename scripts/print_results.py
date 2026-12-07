"""Print the headline numbers from a finished run as Markdown tables.

Usage: python scripts/print_results.py [results_dir]
"""

import json
import sys
from pathlib import Path

out = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
summary = json.loads((out / "evaluation" / "summary.json").read_text())
cost_path = out / "llm_cost.json"

print(f"Items: {summary['n_items']}\n")
print("| Prompt | Accuracy | Macro F1 | Cohen's kappa (95% CI) | Kappa re-weighted | Unparsed |")
print("|---|---|---|---|---|---|")
for v, d in summary["versions"].items():
    o, w = d["overall"], d["population_weighted"]
    lo, hi = o["ci"]["cohen_kappa"]
    print(f"| {v} | {o['accuracy']:.3f} | {o['macro_f1']:.3f} | {o['cohen_kappa']:.3f} ({lo:.3f}-{hi:.3f}) "
          f"| {w['cohen_kappa']:.3f} | {d['parse_failures']} |")

for v, d in summary["versions"].items():
    print(f"\n{v}\n\n| Label | Precision | Recall | F1 | n (human) |\n|---|---|---|---|---|")
    for r in d["per_label"]:
        print(f"| {r['label']} | {r['precision']:.3f} ({r['precision_ci_low']:.2f}-{r['precision_ci_high']:.2f}) "
              f"| {r['recall']:.3f} ({r['recall_ci_low']:.2f}-{r['recall_ci_high']:.2f}) | {r['f1']:.3f} "
              f"| {int(r['support'])} |")
    for t, op in d["operating_points"].items():
        if op:
            print(f"- accuracy >= {t}: threshold {op['threshold']:.2f}, coverage {op['coverage']:.1%}, "
                  f"{int(op['n_review'])} to human review")
        else:
            print(f"- accuracy >= {t}: not reachable at any threshold")
    print(f"- ECE {d['ece']:.3f}")

c = summary["comparison"]
m = c["mcnemar"]
print(f"\nMcNemar ({m['method']}): b={m['b']} c={m['c']} statistic={m['statistic']:.3f} p={m['p_value']:.4g}")
for k in ("accuracy", "macro_f1", "cohen_kappa", "accuracy_population_weighted"):
    r = c[k]
    print(f"{k}: {r['metric_a']:.3f} -> {r['metric_b']:.3f}, diff {r['diff']:+.3f} "
          f"(95% CI {r['ci_low']:+.3f} to {r['ci_high']:+.3f})")
if cost_path.exists():
    cost = json.loads(cost_path.read_text())
    print(f"\nCost: ${cost.get('total_cost_usd_all_cached_requests', cost['new_cost_usd_this_run']):.4f} "
          f"({cost.get('cached_requests_total', cost['requests_this_run'])} requests)")
