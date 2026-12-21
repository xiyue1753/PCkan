"""Run single-fidelity DE and HEBO for the fixed-budget comparison.

DEHB itself requires ``max_fidelity > min_fidelity``. The fixed-30-epoch
protocol therefore uses DE from the same ``dehb`` package, with five initial
individuals plus one offspring generation for exactly ten evaluations.
"""
import argparse
import json
import os
import sys
from itertools import combinations
from pathlib import Path

import pandas as pd
from ConfigSpace import (
    Categorical,
    ConfigurationSpace,
    Float,
    Integer,
)
from dehb import DE, DEHB

_LLM_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJ_DIR = os.path.dirname(_LLM_DIR)
sys.path.insert(0, _LLM_DIR)
sys.path.insert(0, _PROJ_DIR)
os.chdir(os.path.dirname(_PROJ_DIR))

from coldstart_compare_50 import evaluate  # noqa: E402
from llm_baselines import HEBOSearch  # noqa: E402
from llm_search_space import (  # noqa: E402
    AUG_FORCED_SPACE,
    DEFAULT_CONFIG,
    validate,
)

ROOT = Path(
    "data/raw_chronological_v2/coldstart_v2/"
    "compare_50_r3_random_init/extra_fixed30"
)
SEEDS = [3, 11, 22, 29, 33]
SEARCH_SEEDS = [42, 43, 44]
TRIALS = 10
EPOCHS = 30
AUG_SWITCHES = (
    "use_mixup", "use_mixup_phys", "use_mixup_temporal", "use_jitter",
)
AUG_COMBOS = {
    "+".join(combo): combo
    for size in range(1, len(AUG_SWITCHES) + 1)
    for combo in combinations(AUG_SWITCHES, size)
}


def make_config_space(search_space):
    cs = ConfigurationSpace(seed=42)
    params = {}
    defaults = dict(DEFAULT_CONFIG)
    defaults["use_mixup_phys"] = True
    defaults["augmentation_factor"] = 2.0
    for name, spec in search_space.items():
        if name in AUG_SWITCHES:
            continue
        kind = spec["type"]
        default = defaults.get(name)
        if kind == "log_float":
            param = Float(
                name, (spec["lb"], spec["ub"]), log=True,
                default=default,
            )
        elif kind == "float":
            param = Float(
                name, (spec["lb"], spec["ub"]), default=default
            )
        elif kind == "int":
            param = Integer(
                name, (spec["lb"], spec["ub"]), default=default
            )
        elif kind == "int_choice":
            param = Categorical(name, spec["values"], default=default)
        elif kind == "bool":
            param = Categorical(name, [False, True], default=default)
        elif kind == "enum":
            param = Categorical(name, spec["values"], default=default)
        else:
            raise ValueError(f"unsupported ConfigSpace type: {kind}")
        params[name] = param
    params["aug_combo"] = Categorical(
        "aug_combo", list(AUG_COMBOS), default="use_mixup_phys"
    )
    cs.add(list(params.values()))
    return cs


def normalized_config(config):
    raw = dict(config)
    combo = raw.pop("aug_combo", None)
    for key, value in list(raw.items()):
        if hasattr(value, "item"):
            raw[key] = value.item()
    if combo is not None:
        enabled = set(AUG_COMBOS[str(combo)])
        for key in AUG_SWITCHES:
            raw[key] = key in enabled
    else:
        for key in AUG_SWITCHES:
            raw.setdefault(key, False)
    out = validate(raw)
    if out is None:
        raise ValueError(f"DE produced invalid config: {raw}")
    return out


def run_de(site, search_seed, trials_count, seeds, epochs, output_dir):
    if trials_count != 10:
        raise ValueError("the fixed DE schedule expects exactly 10 trials")
    cs = make_config_space(AUG_FORCED_SPACE)
    records = []

    def objective(config, fidelity=None):
        if fidelity != epochs:
            raise RuntimeError(
                f"fixed-budget protocol requires {epochs} epochs, "
                f"got {fidelity}"
            )
        normalized = normalized_config(config)
        entry = evaluate(site, normalized, seeds, epochs=epochs)
        fitness = entry["median_val_mse"]
        cost = sum(v["train_time_s"] for v in entry["per_seed"].values())
        records.append({
            "config": normalized,
            "fitness": fitness,
            "cost": cost,
        })
        return {"fitness": fitness, "cost": cost, "info": {}}

    optimizer = DE(
        cs=cs,
        f=objective,
        dimensions=len(cs),
        pop_size=5,
        mutation_factor=0.5,
        crossover_prob=0.5,
        strategy="rand1_bin",
        seed=search_seed,
        output_path=str(output_dir / "_de_runtime"),
    )
    optimizer.run(generations=1, fidelity=epochs, verbose=False)
    if len(records) != trials_count:
        raise RuntimeError(
            f"expected {trials_count} DE evaluations, got {len(records)}"
        )

    trials = []
    for trial, record in enumerate(records, start=1):
        trials.append({
            "site": site,
            "group": f"i_de_fixed{epochs}_aug",
            "search_seed": search_seed,
            "trial": trial,
            "fidelity_epochs": epochs,
            "objective_median_val_mse": record["fitness"],
            **{f"cfg_{k}": v for k, v in record["config"].items()},
        })
        print(
            f"  DE site {site} run {search_seed} "
            f"trial {trial:02d} fid={epochs} "
            f"val={record['fitness']:.6f}",
            flush=True,
        )
    best = min(records, key=lambda row: row["fitness"])
    config = best["config"]
    final = evaluate(site, config, seeds, epochs=epochs)
    return config, final, trials


def run_dehb(site, search_seed, trials_count, seeds, output_dir):
    cs = make_config_space(AUG_FORCED_SPACE)
    state_dir = output_dir / f"dehb_state_site{site}_seed{search_seed}"
    state_dir.mkdir(parents=True, exist_ok=True)
    optimizer = DEHB(
        cs=cs,
        dimensions=len(cs),
        min_fidelity=10,
        max_fidelity=30,
        eta=3,
        seed=search_seed,
        n_workers=1,
        save_freq=None,
        output_path=str(state_dir),
        configspace=True,
    )
    trials = []
    for trial in range(1, trials_count + 1):
        job = optimizer.ask()
        config = normalized_config(job["config"])
        fidelity = int(job["fidelity"])
        entry = evaluate(site, config, seeds, epochs=fidelity)
        fitness = entry["median_val_mse"]
        cost = sum(v["train_time_s"] for v in entry["per_seed"].values())
        optimizer.tell(job, {
            "fitness": fitness,
            "cost": cost,
            "info": {"trial": trial},
        })
        trials.append({
            "site": site,
            "group": "i_dehb_aug",
            "search_seed": search_seed,
            "trial": trial,
            "fidelity_epochs": fidelity,
            "objective_median_val_mse": fitness,
            **{f"cfg_{k}": v for k, v in config.items()},
        })
        print(
            f"  DEHB site {site} run {search_seed} "
            f"trial {trial:02d} fid={fidelity} val={fitness:.6f}",
            flush=True,
        )
    incumbent, _ = optimizer.get_incumbents()
    config = normalized_config(incumbent)
    final = evaluate(site, config, seeds, epochs=30)
    return config, final, trials


def run_hebo(site, search_seed, trials_count, seeds, epochs):
    method = HEBOSearch(
        seed=search_seed, space=AUG_FORCED_SPACE,
        base=DEFAULT_CONFIG, force_aug=True,
    )
    history, trials = [], []
    for trial in range(1, trials_count + 1):
        config = method.propose(history)
        entry = evaluate(site, config, seeds, epochs=epochs)
        objective = entry["median_val_mse"]
        method.report(config, objective)
        history.append({
            "trial": trial, "config": config, "objective": objective,
        })
        trials.append({
            "site": site,
            "group": "h_hebo_aug",
            "search_seed": search_seed,
            "trial": trial,
            "fidelity_epochs": epochs,
            "objective_median_val_mse": objective,
            **{f"cfg_{k}": v for k, v in config.items()},
        })
        print(
            f"  HEBO site {site} run {search_seed} "
            f"trial {trial:02d} fid={epochs} val={objective:.6f}",
            flush=True,
        )
    best = min(history, key=lambda row: row["objective"])
    final = evaluate(site, best["config"], seeds, epochs=epochs)
    return best["config"], final, trials


def add_per_seed(rows, site, group, search_seed, epochs, entry):
    for seed, values in entry["per_seed"].items():
        rows.append({
            "site": site,
            "group": group,
            "search_seed": search_seed,
            "epochs": epochs,
            "seed": seed,
            "batch_size": 2048,
            **values,
        })


def main():
    global EPOCHS
    parser = argparse.ArgumentParser()
    parser.add_argument("--sites", nargs="*", default=["212", "213"])
    parser.add_argument("--search-seeds", nargs="*", type=int,
                        default=SEARCH_SEEDS)
    parser.add_argument("--trials", type=int, default=TRIALS)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    parser.add_argument("--out-root", default=str(ROOT))
    parser.add_argument(
        "--optimizers", nargs="*", choices=["de", "dehb", "hebo"],
        default=["dehb", "hebo"],
    )
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    EPOCHS = args.epochs

    root = Path(args.out_root)
    root.mkdir(parents=True, exist_ok=True)
    all_trials, all_per_seed, summaries, chosen = [], [], [], {}
    for search_seed in args.search_seeds:
        run_dir = root / f"run{search_seed}"
        run_dir.mkdir(parents=True, exist_ok=True)
        for site in args.sites:
            de_group = f"i_de_fixed{args.epochs}_aug"
            runners = [
                ("h_hebo_aug", lambda: run_hebo(
                    site, search_seed, args.trials, args.seeds, args.epochs
                )),
                ("i_dehb_aug", lambda: run_dehb(
                    site, search_seed, args.trials, args.seeds, run_dir
                )),
                (de_group, lambda: run_de(
                    site, search_seed, args.trials, args.seeds,
                    args.epochs, run_dir,
                )),
            ]
            chosen_optimizers = set(args.optimizers)
            for group, runner in runners:
                optimizer_name = (
                    "hebo" if group == "h_hebo_aug"
                    else "dehb" if group == "i_dehb_aug"
                    else "de"
                )
                if optimizer_name not in chosen_optimizers:
                    continue
                config, entry, trials = runner()
                all_trials.extend(trials)
                add_per_seed(
                    all_per_seed, site, group, search_seed,
                    args.epochs, entry,
                )
                chosen[f"{site}|seed{search_seed}|{group}"] = config
                summaries.append({
                    "site": site,
                    "group": group,
                    "search_seed": search_seed,
                    "epochs": args.epochs,
                    "best_val_mean": sum(
                        row["val_mse"] for row in entry["per_seed"].values()
                    ) / len(args.seeds),
                    "best_test_mean_audit_only": sum(
                        row["test_mse_audit_only"]
                        for row in entry["per_seed"].values()
                    ) / len(args.seeds),
                    "updates": entry["per_seed"][str(args.seeds[0])]["updates"],
                    "windows":
                        entry["per_seed"][str(args.seeds[0])]["used_train_windows"],
                })

    pd.DataFrame(all_trials).to_csv(root / "trials.csv", index=False)
    pd.DataFrame(all_per_seed).to_csv(root / "per_seed.csv", index=False)
    pd.DataFrame(summaries).to_csv(root / "run_level.csv", index=False)
    with open(root / "best_configs.json", "w", encoding="utf-8") as handle:
        json.dump(chosen, handle, ensure_ascii=False, indent=2)
    print(pd.DataFrame(summaries).to_string(index=False))


if __name__ == "__main__":
    main()
