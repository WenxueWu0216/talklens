"""Command-line entry point: python -m talklens <step> [--offline]."""

from __future__ import annotations

import argparse

from talklens import pipeline
from talklens.config import DEFAULT_MODEL

STEPS = ["download", "prepare", "features", "sample", "label", "evaluate", "dashboards", "all"]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="talklens", description=__doc__)
    ap.add_argument("step", choices=STEPS)
    ap.add_argument("--offline", action="store_true",
                    help="use the deterministic mock labeler (no API calls); writes to results_mock/")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--batch-size", type=int, default=25)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args(argv)

    out = pipeline.results_dir(args.offline)
    steps = STEPS[:-1] if args.step == "all" else [args.step]
    for step in steps:
        print(f"== {step}")
        if step == "download":
            from talklens.data.download import download

            download()
        elif step == "prepare":
            from talklens.data.build import build

            build()
        elif step == "features":
            pipeline.step_features(out)
        elif step == "sample":
            pipeline.step_sample(out)
        elif step == "label":
            pipeline.step_label(out, args.offline, args.model, args.batch_size, args.workers)
        elif step == "evaluate":
            pipeline.step_evaluate(out, n_boot=args.n_boot)
        elif step == "dashboards":
            from talklens.dashboards.build import build_all

            build_all(out)


if __name__ == "__main__":
    main()
