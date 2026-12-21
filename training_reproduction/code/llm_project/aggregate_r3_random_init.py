"""Aggregate the R=3 random-initialization comparison."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_ROOT = Path(
    "data/raw_chronological_v2/coldstart_v2/compare_50_r3_random_init"
)
BASE_GROUPS = [
    "a_llm_aug", "b_llm_noaug", "c_tpe_aug", "d_tpe_noaug",
    "f_random_aug", "g_llm_noctx",
]
EXTRA_GROUPS = ["i_de_fixed30_aug", "h_hebo_aug"]
GROUP_ORDER = BASE_GROUPS + EXTRA_GROUPS
LABELS = {
    "a_llm_aug": "LLM+Aug",
    "b_llm_noaug": "LLM noAug",
    "c_tpe_aug": "TPE+Aug",
    "d_tpe_noaug": "TPE noAug",
    "f_random_aug": "Random+Aug",
    "g_llm_noctx": "LLM noctx+Aug",
    "i_de_fixed30_aug": "DE fixed-30+Aug",
    "h_hebo_aug": "HEBO+Aug",
}
CONTRAST_PAIRS = [
    ("a_llm_aug", "c_tpe_aug"),
    ("a_llm_aug", "f_random_aug"),
    ("a_llm_aug", "g_llm_noctx"),
    ("a_llm_aug", "b_llm_noaug"),
    ("a_llm_aug", "i_de_fixed30_aug"),
    ("a_llm_aug", "h_hebo_aug"),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    parser.add_argument(
        "--sites", nargs="*", type=int, default=[212, 213]
    )
    args = parser.parse_args()
    root = Path(args.root)
    out = root / "final"
    out.mkdir(parents=True, exist_ok=True)
    run_frames = []
    per_seed_frames = []
    trial_frames = []
    chosen = {}
    for search_seed in [42, 43, 44]:
        for site in args.sites:
            run_frames.append(pd.read_csv(
                root / f"run{search_seed}/site{site}/summary.csv"
            ))
            per_seed = pd.read_csv(
                root / f"run{search_seed}/site{site}/per_seed.csv"
            )
            per_seed["search_seed"] = search_seed
            per_seed_frames.append(per_seed)
            trials = pd.read_csv(
                root / f"run{search_seed}/site{site}/trials.csv"
            )
            trials["search_seed"] = search_seed
            trial_frames.append(trials)
            with open(
                root / f"run{search_seed}/site{site}/best_configs.json",
                encoding="utf-8",
            ) as handle:
                configs = json.load(handle)
            for group, config in configs.items():
                chosen[
                    f"{site}|seed{search_seed}|{group}"
                ] = config
    run_base = pd.concat(run_frames, ignore_index=True)
    extra_dir = (
        root / "extra_fixed30"
        if (root / "extra_fixed30").exists()
        else root / "extra"
    )
    run_extra = pd.read_csv(extra_dir / "run_level.csv")
    run_extra = run_extra.rename(columns={
        "best_test_mean_audit_only": "test_mse_mean_audit_only",
    })
    run_all = pd.concat([run_base, run_extra], ignore_index=True)
    run_all["site"] = run_all["site"].astype(str)
    run_all = run_all[run_all["group"].isin(GROUP_ORDER)]
    run_all = run_all.drop(columns=["p_value", "wins"], errors="ignore")
    run_all.to_csv(out / "run_level.csv", index=False)

    summary_rows = []
    for site in args.sites:
        for group in GROUP_ORDER:
            block = run_all[
                (run_all["site"] == str(site))
                & (run_all["group"] == group)
            ].sort_values("search_seed")
            vals = block["best_val_mean"].values
            summary_rows.append({
                "site": site,
                "group": group,
                "variant": LABELS[group],
                "runs": len(vals),
                "val_r3_mean": vals.mean(),
                "val_r3_std": vals.std(ddof=1),
                "run_values": ",".join(f"{v:.8f}" for v in vals),
            })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out / "r3_summary.csv", index=False)

    per_seed = pd.concat(per_seed_frames, ignore_index=True)
    per_seed = per_seed[per_seed["group"].isin(BASE_GROUPS)]
    extra_seed = pd.read_csv(extra_dir / "per_seed.csv")
    extra_seed = extra_seed[extra_seed["group"].isin(EXTRA_GROUPS)]
    per_seed = pd.concat([per_seed, extra_seed], ignore_index=True)
    per_seed.to_csv(out / "per_seed_all_runs.csv", index=False)

    trials = pd.concat(trial_frames, ignore_index=True)
    trials = trials[trials["group"].isin(BASE_GROUPS)]
    extra_trials = pd.read_csv(extra_dir / "trials.csv")
    extra_trials = extra_trials[
        extra_trials["group"].isin(EXTRA_GROUPS)
    ]
    trials = pd.concat([trials, extra_trials], ignore_index=True)
    trials.to_csv(out / "trials_all_runs.csv", index=False)

    with open(
        extra_dir / "best_configs.json", encoding="utf-8"
    ) as handle:
        chosen.update(json.load(handle))
    with open(out / "best_configs.json", "w", encoding="utf-8") as handle:
        json.dump(chosen, handle, ensure_ascii=False, indent=2)

    contrast_rows = []
    for site in args.sites:
        pivot = run_all[run_all["site"] == str(site)].pivot(
            index="search_seed", columns="group", values="best_val_mean"
        )
        for left, right in CONTRAST_PAIRS:
            block = pivot[[left, right]].dropna()
            delta = block[left] - block[right]
            contrast_rows.append({
                "site": site,
                "left": LABELS[left],
                "right": LABELS[right],
                "left_mean_r3": float(block[left].mean()),
                "right_mean_r3": float(block[right].mean()),
                "delta_left_minus_right": float(delta.mean()),
                "delta_vs_right_pct": float(
                    (block[left].mean() / block[right].mean() - 1.0) * 100.0
                ),
                "left_better_runs": int((delta < 0).sum()),
                "right_better_runs": int((delta > 0).sum()),
                "ties": int((delta == 0).sum()),
                "pairs": int(len(block)),
            })
    pd.DataFrame(contrast_rows).to_csv(
        out / "r3_contrasts_no_pvalues.csv", index=False
    )

    protocol = {
        "sites": args.sites,
        "train_fraction": 0.5,
        "augmentation_mode": "replacement",
        "augmentation_factor_range": [4.0 / 3.0, 3.0],
        "replacement_fraction_range": [0.25, 2.0 / 3.0],
        "evaluation_seeds": [3, 11, 22, 29, 33],
        "search_seeds": [42, 43, 44],
        "trials_per_search": 10,
        "fixed_epochs": 30,
        "optimizer_updates": 60,
        "decision_metric": "validation median MSE over five seeds",
        "test_usage": "audit only; never used for method selection",
        "starting_points": "independently generated by each method",
        "fixed_budget_de": (
            "DE from dehb 0.1.2, pop_size=5 and one generation; DEHB itself "
            "does not permit fixed fidelity"
        ),
    }
    with open(out / "protocol.json", "w", encoding="utf-8") as handle:
        json.dump(protocol, handle, ensure_ascii=False, indent=2)

    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
