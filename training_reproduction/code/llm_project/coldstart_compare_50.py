"""50%-data LLM/TPE/random comparison under fixed replacement budgets."""
import argparse
import json
import os
import shutil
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

from config import (  # noqa: E402
    PAPER_SEEDS,
    SPLIT_RATIOS,
    TARGET_COL,
)
from llm_agent import LLMAgent  # noqa: E402
from llm_baselines import RandomSearch, TPESearch  # noqa: E402
from llm_runner import SITES, train_one_val  # noqa: E402
from llm_search_space import (  # noqa: E402
    AUG_FORCED_SPACE,
    AUG_ONLY_SPACE,
    DEFAULT_CONFIG,
    MODEL_ONLY_SPACE,
    config_hash,
    force_aug_on,
    validate,
)
from mode_code import prepare_chronological_multistep_data  # noqa: E402

SCALE = 0.50
EPOCHS = 30
BATCH = 2048
TRIALS = 10
SEARCH_SEED = 42
SEEDS = PAPER_SEEDS[:5]
ROOT = Path("data/raw_chronological_v2/coldstart_v2/compare_50")


class LLMAdapter:
    MAX_DUP = 8

    def __init__(self, agent, stats, space, base, seed=0, force_aug=False):
        self.agent = agent
        self.stats = stats
        self.space = space
        self.base = dict(base)
        self.name = agent.name
        self.force_aug = force_aug
        self.last_analysis = ""

    def propose(self, history):
        seen = {
            config_hash(row["config"]): row["objective"]
            for row in history
        }
        feedback = None
        for _ in range(self.MAX_DUP):
            out = self.agent.propose(
                history, self.stats, self.space, self.base,
                feedback=feedback,
            )
            if out is None:
                raise RuntimeError(
                    "LLM returned no valid configuration; stopping instead "
                    "of using a random fallback"
                )
            cfg = out["config"]
            if self.force_aug:
                cfg = force_aug_on(cfg)
            digest = config_hash(cfg)
            if digest not in seen:
                self.last_analysis = out["analysis"]
                return cfg
            feedback = (
                f"Configuration {digest[:8]} was already evaluated at "
                f"validation MSE {seen[digest]:.6f}. Propose a different one."
            )
        raise RuntimeError(
            f"LLM repeated an evaluated configuration for {self.MAX_DUP} "
            "consecutive attempts; stopping instead of using a random fallback"
        )

    def report(self, config, objective):
        pass


class SeparateLLMAdapter:
    """Two-stage LLM search with the same total ten-trial budget."""

    MAX_DUP = 8
    N_MODEL_TRIALS = 5

    def __init__(self, agent, stats, seed=0):
        self.agent = agent
        self.stats = stats
        self.name = "llm_separate"
        self.fixed_aug_base = dict(DEFAULT_CONFIG)
        self.fixed_aug_base.update(
            use_mixup=True,
            sigma_mixup=0.2,
            augmentation_factor=4.0 / 3.0,
        )
        self._best_stage1 = None
        self.last_analysis = ""

    def propose(self, history):
        if len(history) < self.N_MODEL_TRIALS:
            space = MODEL_ONLY_SPACE
            base = self.fixed_aug_base
        else:
            if self._best_stage1 is None:
                stage1 = history[:self.N_MODEL_TRIALS]
                self._best_stage1 = min(
                    stage1, key=lambda row: row["objective"]
                )["config"]
            space = AUG_ONLY_SPACE
            base = self._best_stage1

        seen = {
            config_hash(row["config"]): row["objective"]
            for row in history
        }
        feedback = None
        for _ in range(self.MAX_DUP):
            out = self.agent.propose(
                history, self.stats, space, base, feedback=feedback,
            )
            if out is None:
                raise RuntimeError(
                    "LLM returned no valid configuration; stopping instead "
                    "of using a random fallback"
                )
            cfg = force_aug_on(out["config"])
            digest = config_hash(cfg)
            if digest not in seen:
                self.last_analysis = out["analysis"]
                return cfg
            feedback = (
                f"Configuration {digest[:8]} was already evaluated at "
                f"validation MSE {seen[digest]:.6f}. Propose a different one."
            )
        raise RuntimeError(
            f"LLM repeated an evaluated configuration for {self.MAX_DUP} "
            "consecutive attempts; stopping instead of using a random fallback"
        )

    def report(self, config, objective):
        pass


def site_stats(site):
    site_file, feats = SITES[site]
    df = pd.read_csv(site_file, index_col=0, parse_dates=True)
    x_tr, _, _, _, _, _, _ = prepare_chronological_multistep_data(
        df, feature_cols=feats, target_col=TARGET_COL,
        seq_len=24, max_horizon=24, ratios=SPLIT_RATIOS,
        subset=SCALE, subset_mode="prefix",
    )
    ranges = {
        feature: [
            round(float(x_tr[:, 0, idx].min()), 3),
            round(float(x_tr[:, 0, idx].max()), 3),
        ]
        for idx, feature in enumerate(feats)
    }
    return {
        "site": site,
        "samples": int(len(x_tr)),
        "features": len(feats),
        "ranges": json.dumps(ranges, ensure_ascii=False),
    }


def evaluate(site, config, seeds, epochs=None):
    if epochs is None:
        epochs = EPOCHS
    config = validate(config)
    if config is None:
        raise ValueError("invalid config")
    site_file, feats = SITES[site]
    m_kw = {
        "use_kanconv": True,
        "kan_gate_init": 1.0,
        "hidden_size": config["hidden_dim"],
        "num_layers": config["num_layers"],
        "out_channels": config["out_channels"],
        "dropout": config["dropout"],
    }
    per_seed = {}
    aug_enabled = any(config[key] for key in (
        "use_mixup", "use_mixup_phys", "use_mixup_temporal", "use_jitter"
    ))
    for seed in seeds:
        stats_out = []
        val, test, epoch = train_one_val(
            site_file, feats, m_kw, seed, lr=config["learning_rate"],
            aug_config=config if aug_enabled else None,
            fixed_epochs=epochs, subset=SCALE, subset_mode="prefix",
            batch=BATCH, aug_mode="replace" if aug_enabled else "append",
            stats_out=stats_out,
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


def method_for(group, stats, seed):
    if group == "a_llm_aug":
        agent = LLMAgent(with_context=True, log_dir="data/runtime/llm_logs_v2")
        return LLMAdapter(
            agent, stats, AUG_FORCED_SPACE, DEFAULT_CONFIG,
            seed=seed, force_aug=True,
        )
    if group == "b_llm_noaug":
        agent = LLMAgent(with_context=True, log_dir="data/runtime/llm_logs_v2")
        return LLMAdapter(
            agent, stats, MODEL_ONLY_SPACE, DEFAULT_CONFIG, seed=seed
        )
    if group == "c_tpe_aug":
        return TPESearch(
            seed=seed, space=AUG_FORCED_SPACE, base=DEFAULT_CONFIG,
            force_aug=True,
        )
    if group == "d_tpe_noaug":
        return TPESearch(
            seed=seed, space=MODEL_ONLY_SPACE, base=DEFAULT_CONFIG
        )
    if group == "f_random_aug":
        return RandomSearch(
            seed=seed, space=AUG_FORCED_SPACE, base=DEFAULT_CONFIG,
            force_aug=True,
        )
    if group == "g_llm_noctx":
        agent = LLMAgent(
            with_context=False, log_dir="data/runtime/llm_logs_v2"
        )
        return LLMAdapter(
            agent, stats, AUG_FORCED_SPACE, DEFAULT_CONFIG,
            seed=seed, force_aug=True,
        )
    if group == "sep_llm":
        agent = LLMAgent(
            with_context=True, log_dir="data/runtime/llm_logs_v2"
        )
        return SeparateLLMAdapter(agent, stats, seed=seed)
    raise ValueError(group)


GROUP_NAMES = [
    "a_llm_aug",
    "b_llm_noaug",
    "c_tpe_aug",
    "d_tpe_noaug",
    "f_random_aug",
    "g_llm_noctx",
]


def main():
    global EPOCHS
    parser = argparse.ArgumentParser()
    parser.add_argument("--sites", nargs="*", default=["212", "213"])
    parser.add_argument("--groups", nargs="*", default=GROUP_NAMES)
    parser.add_argument("--trials", type=int, default=TRIALS)
    parser.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    parser.add_argument("--search-seed", type=int, default=SEARCH_SEED)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--out-root", default=str(ROOT))
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    EPOCHS = args.epochs

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    for site in args.sites:
        site_dir = out_root / f"site{site}"
        site_dir.mkdir(parents=True, exist_ok=True)
        trial_path = site_dir / "trials.csv"
        summary_path = site_dir / "summary.csv"
        per_seed_path = site_dir / "per_seed.csv"
        config_path = site_dir / "best_configs.json"
        if args.fresh:
            for path in (trial_path, summary_path, per_seed_path,
                         config_path):
                if path.exists():
                    path.unlink()

        stats_data = site_stats(site)
        default_entry = evaluate(site, DEFAULT_CONFIG, args.seeds)
        all_trials, all_per_seed, chosen = [], [], {}
        print(f"\n===== site {site}, scale {SCALE:.2f} =====",
              flush=True)

        for group in args.groups:
            method = method_for(group, stats_data, args.search_seed)
            history = []
            for trial in range(1, args.trials + 1):
                config = method.propose(history)
                entry = evaluate(site, config, args.seeds)
                objective = entry["median_val_mse"]
                method.report(config, objective)
                history.append({
                    "trial": trial,
                    "search_seed": args.search_seed,
                    "config": config,
                    "objective": objective,
                })
                all_trials.append({
                    "site": site,
                    "group": group,
                    "trial": trial,
                    "epochs": args.epochs,
                    "objective_median_val_mse": objective,
                    "config_hash": config_hash(config),
                    **{f"cfg_{k}": v for k, v in config.items()},
                })
                print(
                    f"  {group:16s} {trial:02d}/{args.trials} "
                    f"val={objective:.6f}",
                    flush=True,
                )
            best = min(history, key=lambda row: row["objective"])
            best_entry = evaluate(site, best["config"], args.seeds)
            chosen[group] = best["config"]
            for seed, row in best_entry["per_seed"].items():
                all_per_seed.append({
                    "site": site, "group": group, "seed": seed,
                    "batch_size": BATCH, "epochs": args.epochs, **row,
                })
            base_vals = np.array([
                default_entry["per_seed"][str(seed)]["val_mse"]
                for seed in args.seeds
            ])
            group_vals = np.array([
                best_entry["per_seed"][str(seed)]["val_mse"]
                for seed in args.seeds
            ])
            _, p_value = stats.ttest_rel(group_vals, base_vals)
            print(
                f"  best {group}: val={best['objective']:.6f}, "
                f"delta={(group_vals.mean() / base_vals.mean() - 1) * 100:+.2f}%, "
                f"p={p_value:.4f}",
                flush=True,
            )

        trials_df = pd.DataFrame(all_trials)
        trials_df.to_csv(trial_path, index=False)
        per_seed_df = pd.DataFrame(all_per_seed)
        per_seed_df.to_csv(per_seed_path, index=False)
        with open(config_path, "w", encoding="utf-8") as handle:
            json.dump(chosen, handle, ensure_ascii=False, indent=2)

        summary_rows = []
        default_values = np.array([
            default_entry["per_seed"][str(seed)]["val_mse"]
            for seed in args.seeds
        ])
        for group in args.groups:
            vals = per_seed_df[
                per_seed_df["group"] == group
            ].sort_values("seed")["val_mse"].values
            _, p_value = stats.ttest_rel(vals, default_values)
            summary_rows.append({
                "site": site,
                "group": group,
                "scale": SCALE,
                "batch_size": BATCH,
                "epochs": args.epochs,
                "seeds": len(args.seeds),
                "search_seed": args.search_seed,
                "base_val_mean": float(default_values.mean()),
                "best_val_mean": float(vals.mean()),
                "delta_pct": float(
                    (vals.mean() / default_values.mean() - 1.0) * 100.0
                ),
                "p_value": float(p_value),
                "wins": int((vals < default_values).sum()),
            })
        pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
        print(f"wrote {summary_path}")


if __name__ == "__main__":
    main()
