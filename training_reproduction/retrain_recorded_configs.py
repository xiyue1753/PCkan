"""Retrain the recorded LLM-side configurations from scratch.

The search trajectories are read from the sibling ``reproduction_copy``
directory. No LLM API is called. Each recorded configuration is trained on
the same five evaluation seeds, 50% chronological prefix, 30 epochs, batch
size 2,048, and 60 optimizer updates used in the paper.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "code"
LLM_CODE = CODE / "llm_project"
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(LLM_CODE))

from config import PAPER_SEEDS  # noqa: E402
from coldstart_compare_50 import evaluate  # noqa: E402


SUITES = {
    "main_comparison": ROOT / "configs" / "main_comparison.json",
    "ablations": ROOT / "configs" / "ablations.json",
    "tpe_noaug": ROOT / "configs" / "tpe_noaug.json",
    "llm_variance": ROOT / "configs" / "llm_variance.json",
}

EVALUATION_SEEDS = PAPER_SEEDS[:5]
EPOCHS = 30


def parse_key(key: str) -> tuple[str, str, str]:
    parts = key.split("|")
    if len(parts) == 3:
        site, run, group = parts
        run = run.replace("seed", "")
        return site, run, group
    if len(parts) == 2:
        site, run = parts
        run = run.replace("run", "")
        return site, run, "a_llm_aug"
    raise ValueError(f"unexpected configuration key: {key}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--suite",
        choices=["all", *SUITES],
        default="all",
    )
    parser.add_argument(
        "--sites",
        nargs="+",
        default=["212", "213"],
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional cap on configurations, useful for a smoke test.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs" / "llm_retraining",
    )
    args = parser.parse_args()

    suites = list(SUITES) if args.suite == "all" else [args.suite]
    args.output.mkdir(parents=True, exist_ok=True)
    processed = 0
    for suite in suites:
        payload = json.loads(SUITES[suite].read_text(encoding="utf-8"))
        summary_rows = []
        per_seed_rows = []
        for key, config in payload.items():
            site, run, group = parse_key(key)
            if site not in args.sites:
                continue
            entry = evaluate(site, config, EVALUATION_SEEDS, epochs=EPOCHS)
            val_values = [v["val_mse"] for v in entry["per_seed"].values()]
            summary_rows.append(
                {
                    "suite": suite,
                    "site": site,
                    "run": run,
                    "group": group,
                    "median_val_mse": entry["median_val_mse"],
                    "mean_val_mse": float(np.mean(val_values)),
                    "std_val_mse": float(np.std(val_values, ddof=1)),
                    "epochs": EPOCHS,
                    "batch_size": 2048,
                    "updates": 60,
                    **config,
                }
            )
            for seed, row in entry["per_seed"].items():
                per_seed_rows.append(
                    {
                        "suite": suite,
                        "site": site,
                        "run": run,
                        "group": group,
                        "eval_seed": int(seed),
                        **row,
                    }
                )
            processed += 1
            if args.limit and processed >= args.limit:
                break
        pd.DataFrame(summary_rows).to_csv(
            args.output / f"{suite}_summary.csv",
            index=False,
        )
        pd.DataFrame(per_seed_rows).to_csv(
            args.output / f"{suite}_per_seed.csv",
            index=False,
        )
        if args.limit and processed >= args.limit:
            break


if __name__ == "__main__":
    main()
