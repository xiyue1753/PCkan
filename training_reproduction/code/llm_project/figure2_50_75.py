"""Focused Figure 2 pilot over 50%-75% training-data fractions."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

_LLM_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJ_DIR = os.path.dirname(_LLM_DIR)
sys.path.insert(0, _LLM_DIR)
sys.path.insert(0, _PROJ_DIR)
os.chdir(os.path.dirname(_PROJ_DIR))

from config import PAPER_SEEDS  # noqa: E402
from llm_baselines import TPESearch  # noqa: E402
from llm_runner import SITES, train_one_val  # noqa: E402
from llm_search_space import (  # noqa: E402
    DEFAULT_CONFIG,
    MODEL_ONLY_SPACE,
    validate,
)

SEEDS = PAPER_SEEDS[:5]
SCALES = [0.5, 0.6, 0.7, 0.75]
TRIALS = 10
EPOCHS = 30
SEARCH_SEED = 42
ROOT = Path("data/raw_chronological_v2/coldstart_v2/figure2_50_75")

AUGMENTATION = {
    "212": ("mixup_replace25", dict(
        use_mixup=True,
        use_mixup_phys=False,
        use_mixup_temporal=False,
        use_jitter=False,
    )),
    "213": ("temporal_jitter_replace25", dict(
        use_mixup=False,
        use_mixup_phys=False,
        use_mixup_temporal=True,
        use_jitter=True,
    )),
}


def make_aug_config(overrides):
    cfg = dict(DEFAULT_CONFIG)
    cfg.update({
        "use_mixup": False,
        "use_mixup_phys": False,
        "use_mixup_temporal": False,
        "use_jitter": False,
        "sigma_mixup": 0.2,
        "sigma_phys": 0.2,
        "sigma_temporal": 0.2,
        "sigma_jitter": 0.05,
        "augmentation_factor": 4.0 / 3.0,
    })
    cfg.update(overrides)
    cfg = validate(cfg)
    if cfg is None:
        raise ValueError(f"invalid augmentation config: {cfg}")
    return cfg


def evaluate_five(site, config, scale, batch, aug_mode="append"):
    site_file, feats = SITES[site]
    per_seed = {}
    for seed in SEEDS:
        stats_out = []
        m_kw = {
            "use_kanconv": True,
            "kan_gate_init": 1.0,
            "hidden_size": config["hidden_dim"],
            "num_layers": config["num_layers"],
            "out_channels": config["out_channels"],
            "dropout": config["dropout"],
        }
        val, test, epoch = train_one_val(
            site_file, feats, m_kw, seed, lr=config["learning_rate"],
            aug_config=config if aug_mode != "none" else None,
            fixed_epochs=EPOCHS, subset=scale, subset_mode="prefix",
            batch=batch, aug_mode="replace", stats_out=stats_out,
        )
        per_seed[str(seed)] = {
            "val_mse": val,
            "test_mse_audit_only": test,
            "best_epoch": epoch,
            **stats_out[-1],
        }
    return {
        "config": config,
        "per_seed": per_seed,
        "median_val_mse": float(
            np.median([v["val_mse"] for v in per_seed.values()])
        ),
    }


def paired(base, candidate):
    x = np.array([candidate["per_seed"][str(s)]["val_mse"] for s in SEEDS])
    b = np.array([base["per_seed"][str(s)]["val_mse"] for s in SEEDS])
    _, p_value = stats.ttest_rel(x, b)
    return {
        "base_mean": float(b.mean()),
        "candidate_mean": float(x.mean()),
        "delta_pct": float((x.mean() / b.mean() - 1.0) * 100.0),
        "p_value": float(p_value),
        "wins": int((x < b).sum()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--site", choices=["212", "213"], required=True)
    parser.add_argument("--scales", nargs="*", type=float, default=SCALES)
    parser.add_argument(
        "--out-root",
        default="data/raw_chronological_v2/coldstart_v2/figure2_50_75",
    )
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()

    out = Path(args.out_root) / f"site{args.site}"
    out.mkdir(parents=True, exist_ok=True)
    trial_path = out / "hpo_trials.csv"
    summary_path = out / "summary.csv"
    raw_path = out / "per_seed.csv"
    config_path = out / "best_configs.json"
    if args.fresh:
        for path in (trial_path, summary_path, raw_path, config_path):
            if path.exists():
                path.unlink()

    arm_name, arm_overrides = AUGMENTATION[args.site]
    aug_config = make_aug_config(arm_overrides)
    trial_rows, summary_rows, raw_rows = [], [], []
    chosen = {}

    for scale in args.scales:
        batch = max(256, int(4096 * scale))
        print(f"\n===== site {args.site} scale {scale:.2f} =====",
              flush=True)
        default_entry = evaluate_five(
            args.site, DEFAULT_CONFIG, scale, batch, aug_mode="none"
        )

        method = TPESearch(
            seed=SEARCH_SEED, space=MODEL_ONLY_SPACE, base=DEFAULT_CONFIG
        )
        history = []
        for trial in range(1, TRIALS + 1):
            config = method.propose(history)
            entry = evaluate_five(
                args.site, config, scale, batch, aug_mode="none"
            )
            method.report(config, entry["median_val_mse"])
            history.append({
                "config": config,
                "objective": entry["median_val_mse"],
            })
            trial_rows.append({
                "site": args.site, "scale": scale, "trial": trial,
                "objective_median_val_mse": entry["median_val_mse"],
                **{f"cfg_{k}": v for k, v in config.items()},
            })
            print(
                f"  TPE {trial:02d}/{TRIALS} "
                f"val={entry['median_val_mse']:.6f}",
                flush=True,
            )
        best = min(history, key=lambda x: x["objective"])
        hpo_entry = evaluate_five(
            args.site, best["config"], scale, batch, aug_mode="none"
        )

        aug_entry = evaluate_five(
            args.site, aug_config, scale, batch, aug_mode="replace"
        )

        for name, entry in [
            ("default", default_entry),
            ("hpo", hpo_entry),
            ("none", default_entry),
            ("augment", aug_entry),
        ]:
            for seed, row in entry["per_seed"].items():
                raw_rows.append({
                    "site": args.site,
                    "scale": scale,
                    "condition": name,
                    "seed": seed,
                    "batch_size": batch,
                    **row,
                })

        hpo_cmp = paired(default_entry, hpo_entry)
        aug_cmp = paired(default_entry, aug_entry)
        summary_rows.extend([
            {"site": args.site, "scale": scale, "curve": "hpo",
             **hpo_cmp},
            {"site": args.site, "scale": scale, "curve": "augmentation",
             **aug_cmp},
        ])
        chosen[str(scale)] = {
            "batch_size": batch,
            "hpo_config": best["config"],
            "augmentation_config": aug_config,
            "augmentation_name": arm_name,
        }
        print(
            f"  HPO {hpo_cmp['delta_pct']:+.2f}% "
            f"p={hpo_cmp['p_value']:.4f}; "
            f"AUG {aug_cmp['delta_pct']:+.2f}% "
            f"p={aug_cmp['p_value']:.4f}",
            flush=True,
        )

    pd.DataFrame(trial_rows).to_csv(trial_path, index=False)
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
    pd.DataFrame(raw_rows).to_csv(raw_path, index=False)
    with open(config_path, "w", encoding="utf-8") as handle:
        json.dump(chosen, handle, ensure_ascii=False, indent=2)
    print(f"\nwrote {summary_path}")


if __name__ == "__main__":
    main()
