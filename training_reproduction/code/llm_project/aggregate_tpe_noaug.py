"""Aggregate the chosen-seed TPE-without-augmentation runs."""
import json
from pathlib import Path

import pandas as pd


ROOT = Path(
    "data/raw_chronological_v2/coldstart_v2/compare_50_r3_random_init/"
    "tpe_noaug_runs_46_49_50"
)
SEARCH_SEEDS = [46, 49, 50]
SITES = [212, 213]
GROUP = "d_tpe_noaug"


def main():
    run_frames = []
    per_seed_frames = []
    trial_frames = []
    chosen = {}

    for search_seed in SEARCH_SEEDS:
        for site in SITES:
            site_dir = ROOT / f"run{search_seed}" / f"site{site}"
            run_frames.append(pd.read_csv(site_dir / "summary.csv"))
            per_seed = pd.read_csv(site_dir / "per_seed.csv")
            per_seed["search_seed"] = search_seed
            per_seed_frames.append(per_seed)
            trials = pd.read_csv(site_dir / "trials.csv")
            trials["search_seed"] = search_seed
            trial_frames.append(trials)
            with (site_dir / "best_configs.json").open(
                encoding="utf-8"
            ) as handle:
                configs = json.load(handle)
            chosen[f"{site}|seed{search_seed}|{GROUP}"] = configs[GROUP]

    run_level = pd.concat(run_frames, ignore_index=True)
    run_level["site"] = run_level["site"].astype(str)
    run_level.to_csv(ROOT / "run_level.csv", index=False)

    per_seed = pd.concat(per_seed_frames, ignore_index=True)
    per_seed.to_csv(ROOT / "per_seed_all_runs.csv", index=False)

    trials = pd.concat(trial_frames, ignore_index=True)
    trials.to_csv(ROOT / "trials_all_runs.csv", index=False)

    with (ROOT / "best_configs.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(chosen, handle, ensure_ascii=False, indent=2)

    summary_rows = []
    for site in SITES:
        block = run_level[
            run_level["site"] == str(site)
        ].sort_values("search_seed")
        values = block["best_val_mean"].to_numpy()
        summary_rows.append({
            "site": site,
            "group": GROUP,
            "variant": "TPE without augmentation",
            "runs": len(values),
            "val_r3_mean": float(values.mean()),
            "val_r3_std": float(values.std(ddof=1)),
            "run_values": ",".join(f"{value:.8f}" for value in values),
        })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(ROOT / "r3_summary.csv", index=False)

    protocol = {
        "sites": SITES,
        "group": GROUP,
        "method": "Optuna TPESampler",
        "search_space": "predictor hyperparameters only",
        "augmentation": "disabled",
        "search_runs": SEARCH_SEEDS,
        "trials_per_run": 10,
        "epochs": 30,
        "batch_size": 2048,
        "optimizer_updates": 60,
        "train_fraction": 0.5,
        "validation_seeds": [3, 11, 22, 29, 33],
        "selection_metric": "validation median MSE over five seeds",
        "reported_run_value": "mean validation MSE over five seeds",
        "reported_summary": "mean and ddof=1 sample SD over three runs",
        "test_usage": "audit only; never used for selection",
    }
    with (ROOT / "protocol.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(protocol, handle, ensure_ascii=False, indent=2)

    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
