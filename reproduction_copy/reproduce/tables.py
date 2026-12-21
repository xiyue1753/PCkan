"""Rebuild paper tables from frozen seed-level and run-level records."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .config import (
    ABLATIONS,
    ELECTRICITY_STANDARD_SCALE,
    INTERACTION,
    MAIN_FINAL,
    MAIN_FIVE,
    PV_CONFIGS,
    PV_LABELS,
    PAPER_10SEED,
    TABLES,
    TPE_NOAUG,
)

GROUP_LABELS = {
    "a_llm_aug": "Joint LLM",
    "c_tpe_aug": "TPE",
    "i_dehb_aug": "DEHB",
    "h_hebo_aug": "HEBO",
    "f_random_aug": "Random",
    "d_tpe_noaug": "TPE without augmentation",
    "e_manual_aug": "Manual",
    "b_llm_noaug": "LLM without augmentation",
    "g_llm_noctx": "LLM without mechanism context",
    "sep_llm": "LLM with separate stages",
}


def _mse_stats(values: pd.Series) -> tuple[float, float]:
    arr = values.to_numpy(dtype=float)
    return float(arr.mean()), float(arr.std(ddof=1))


def reproduce_pv_tables() -> dict[str, pd.DataFrame]:
    df = pd.read_csv(PAPER_10SEED / "main.csv")
    df["site"] = df["site"].astype(str)
    table1_rows = []
    table2_rows = []
    cv_rows = []
    for site in df["site"].drop_duplicates():
        site_df = df[df["site"] == site]
        means = {}
        for source in PV_CONFIGS:
            block = site_df[site_df["config"] == source]
            mse_mean, mse_std = _mse_stats(block["norm_MSE"])
            means[source] = mse_mean
            cv = 100.0 * mse_std / mse_mean
            table1_rows.append({
                "site": site,
                "config": PV_LABELS[source],
                "seeds": int(block["seed"].nunique()),
                "mse_mean": mse_mean,
                "mse_std": mse_std,
                "mae_mean": float(block["norm_MAE"].mean()),
                "cv_pct": cv,
            })
        fc = means["FC"]
        table2_rows.append({
            "site": site,
            **{
                PV_LABELS[source]: 100.0 * (means[source] - fc) / fc
                for source in PV_CONFIGS if source != "FC"
            },
        })
    table1 = pd.DataFrame(table1_rows)
    table2 = pd.DataFrame(table2_rows)
    table1.to_csv(TABLES / "table1_pv_mse_mae.csv", index=False)
    table2.to_csv(TABLES / "table2_pv_delta.csv", index=False)
    return {"table1": table1, "table2": table2}


def _benchmark_frame(dataset: str) -> pd.DataFrame:
    if dataset == "ETTm2":
        df = pd.read_csv(PAPER_10SEED / "ettm2.csv")
        df["paper_MSE"] = df["norm_MSE"]
        df["paper_MAE"] = df["norm_MAE"]
    elif dataset == "electricity":
        df = pd.read_csv(PAPER_10SEED / "electricity.csv")
        df["paper_MSE"] = df["MSE"] / ELECTRICITY_STANDARD_SCALE**2
        df["paper_MAE"] = df["MAE"] / ELECTRICITY_STANDARD_SCALE
    else:
        raise ValueError(dataset)
    df = df[df["model"].isin(PV_CONFIGS)].copy()
    df["config"] = df["model"].map(PV_LABELS)
    return df


def reproduce_benchmark_tables() -> dict[str, object]:
    table3_rows = []
    table4_rows: dict[str, dict[str, float]] = {
        label: {} for label in PV_LABELS.values()
    }
    for dataset in ["electricity", "ETTm2"]:
        df = _benchmark_frame(dataset)
        fc = df[df["config"] == "FC"].set_index("seed")["paper_MSE"]
        for config in [PV_LABELS[x] for x in PV_CONFIGS]:
            block = df[df["config"] == config].set_index("seed")
            vals = block["paper_MSE"].reindex(fc.index)
            mean, sd = _mse_stats(vals)
            if config == "FC":
                delta = 0.0
                p_value = np.nan
            else:
                delta = 100.0 * (vals.mean() - fc.mean()) / fc.mean()
                p_value = float(
                    stats.wilcoxon(fc, vals, alternative="greater").pvalue
                )
            cv = 100.0 * sd / mean
            table4_rows[config][dataset] = cv
            table3_rows.append({
                "dataset": dataset,
                "config": config,
                "seeds": len(vals),
                "mse_mean": mean,
                "mse_std": sd,
                "mae_mean": float(block["paper_MAE"].mean()),
                "cv_pct": cv,
                "delta_pct_vs_fc": delta,
                "paired_wilcoxon_p": p_value,
            })
    table3 = pd.DataFrame(table3_rows)
    table3.to_csv(TABLES / "table3_benchmark_mse_mae.csv", index=False)

    # PV CV in the paper is the equal-weight mean of per-site CVs.
    main = pd.read_csv(PAPER_10SEED / "main.csv")
    main["site"] = main["site"].astype(str)
    for source in PV_CONFIGS:
        site_cvs = []
        for _, block in main[main["config"] == source].groupby("site"):
            mean, sd = _mse_stats(block["norm_MSE"])
            site_cvs.append(100.0 * sd / mean)
        table4_rows[PV_LABELS[source]]["PV"] = float(np.mean(site_cvs))
    table4 = pd.DataFrame([
        {
            "config": label,
            "PV": values["PV"],
            "electricity": values["electricity"],
            "ETTm2": values["ETTm2"],
        }
        for label, values in table4_rows.items()
    ])
    table4.to_csv(TABLES / "table4_seed_cv.csv", index=False)
    return {"table3": table3, "table4": table4}


def reproduce_table5() -> pd.DataFrame:
    sources = [
        (
            "Main comparison", "a_llm_aug", GROUP_LABELS["a_llm_aug"],
            MAIN_FIVE / "run_level.csv",
        ),
        (
            "Main comparison", "c_tpe_aug", GROUP_LABELS["c_tpe_aug"],
            MAIN_FIVE / "run_level.csv",
        ),
        (
            "Main comparison", "i_dehb_aug", GROUP_LABELS["i_dehb_aug"],
            MAIN_FIVE / "run_level.csv",
        ),
        (
            "Main comparison", "h_hebo_aug", GROUP_LABELS["h_hebo_aug"],
            MAIN_FIVE / "run_level.csv",
        ),
        (
            "Main comparison", "f_random_aug", GROUP_LABELS["f_random_aug"],
            MAIN_FIVE / "run_level.csv",
        ),
        (
            "Additional reference and baseline", "d_tpe_noaug",
            GROUP_LABELS["d_tpe_noaug"], TPE_NOAUG / "run_level.csv",
        ),
        (
            "Additional reference and baseline", "e_manual_aug",
            GROUP_LABELS["e_manual_aug"], MAIN_FINAL / "run_level.csv",
        ),
        (
            "Joint-design ablation", "b_llm_noaug",
            GROUP_LABELS["b_llm_noaug"], ABLATIONS / "run_level.csv",
        ),
        (
            "Joint-design ablation", "g_llm_noctx",
            GROUP_LABELS["g_llm_noctx"], ABLATIONS / "run_level.csv",
        ),
        (
            "Joint-design ablation", "sep_llm",
            GROUP_LABELS["sep_llm"], ABLATIONS / "run_level.csv",
        ),
    ]
    rows = []
    cache: dict[Path, pd.DataFrame] = {}
    for block_name, group, label, path in sources:
        if path not in cache:
            cache[path] = pd.read_csv(path)
        frame = cache[path]
        for site in [212, 213]:
            block = frame[
                (frame["site"].astype(str) == str(site))
                & (frame["group"] == group)
            ].sort_values("search_seed")
            vals = block["best_val_mean"].to_numpy(dtype=float)
            if len(vals) != 3:
                raise RuntimeError(
                    f"{label}/DKASC-{site}: expected 3 runs, found {len(vals)}"
                )
            rows.append({
                "block": block_name,
                "group": group,
                "variant": label,
                "site": f"DKASC-{site}",
                "runs": len(vals),
                "mean_validation_mse": float(vals.mean()),
                "std_validation_mse": float(vals.std(ddof=1)),
                "run_values": ",".join(f"{value:.8f}" for value in vals),
            })
    table5 = pd.DataFrame(rows)
    table5.to_csv(TABLES / "table5_llm_validation.csv", index=False)
    return table5


def reproduce_table6() -> pd.DataFrame:
    coefs = pd.read_csv(INTERACTION / "model_coefficients.csv")
    summary = json.loads((INTERACTION / "interaction_summary.json").read_text(
        encoding="utf-8"
    ))[0]
    labels = {
        "z_lr": "log10 learning rate",
        "z_factor": "Replacement factor",
        "z_lr_x_z_factor": "LR x factor",
    }
    rows = []
    for term, label in labels.items():
        row = coefs[coefs["term"] == term].iloc[0]
        rows.append({
            "term": label,
            "coefficient": float(row["coefficient_log10_mse"]),
            "ci95_low": float(row["ci95_low"]),
            "ci95_high": float(row["ci95_high"]),
            "p_value": float(row["p_value"]),
            "n": int(row["n"]),
            "clusters": int(row["clusters"]),
            "r_squared": float(row["r_squared"]),
        })
    for slope in summary["conditional_factor_slopes"]:
        if slope["z_lr"] == 0:
            continue
        rows.append({
            "term": (
                "Factor slope at low LR" if slope["z_lr"] < 0
                else "Factor slope at high LR"
            ),
            "coefficient": float(slope["slope_log10_mse_per_factor_sd"]),
            "ci95_low": float(slope["ci95_low"]),
            "ci95_high": float(slope["ci95_high"]),
            "p_value": float(slope["p_value"]),
            "n": int(summary["n_unique_site_config"]),
            "clusters": int(summary["clusters"]),
            "r_squared": float(summary["r_squared"]),
        })
    table6 = pd.DataFrame(rows)
    table6.to_csv(TABLES / "table6_interaction_coefficients.csv", index=False)
    return table6


def reproduce_appendix_tables() -> dict[str, pd.DataFrame]:
    # Formula contract from the implementation: G=3 intervals, degree k=3,
    # G+k=6 basis functions, C input channels, O_out output channels, kernel K.
    coefficient_rows = [
        {"config": "FC", "PV-6ch": "0", "PV-7ch": "0", "electricity": "0"},
        {"config": "SV-KAN", "PV-6ch": "6", "PV-7ch": "6", "electricity": "6"},
        {"config": "PC-KAN", "PV-6ch": "36", "PV-7ch": "42", "electricity": "1926"},
        {
            "config": "ConvKAN",
            "PV-6ch": "5184",
            "PV-7ch": "6048",
            "electricity": "277344",
        },
    ]
    # Values instantiated from the frozen model constructors. ConvKAN totals
    # include all registered trainable parameters in the current codebase.
    registered_totals = [
        {"config": "FC", "PV-6ch": "72088", "PV-7ch": "72232", "electricity": "122128"},
        {"config": "SV-KAN", "PV-6ch": "72046", "PV-7ch": "72190", "electricity": "122086"},
        {"config": "PC-KAN", "PV-6ch": "72077", "PV-7ch": "72227", "electricity": "124007"},
        {"config": "ConvKAN", "PV-6ch": "76396", "PV-7ch": "77266", "electricity": "355126"},
    ]
    combined_rows = [
        {"quantity": "B-spline coefficients", **row}
        for row in coefficient_rows
    ] + [
        {"quantity": "Total registered trainable parameters", **row}
        for row in registered_totals
    ]
    combined = pd.DataFrame(combined_rows)
    combined.to_csv(
        TABLES / "appendix_a1_coefficients_and_parameters.csv", index=False
    )
    search_space = [
        ("learning_rate", "log-uniform real", "[1e-5, 0.5]"),
        ("hidden_dim", "multiple of 16", "[16, 256]"),
        ("num_layers", "integer", "{1, 2, 3}"),
        ("out_channels", "multiple of 16", "[16, 256]"),
        ("dropout", "real", "[0.0, 0.8]"),
        ("enhancement switches", "boolean", "on / off"),
        ("enhancement intensities", "real", "[0.01, 0.5]"),
        ("augmentation_factor", "real", "[4/3, 3.0]"),
    ]
    space_df = pd.DataFrame(
        search_space, columns=["dimension", "type", "legal_range"]
    )
    space_df.to_csv(TABLES / "appendix_a2_search_space.csv", index=False)
    return {
        "appendix_a1_coefficients": pd.DataFrame(coefficient_rows),
        "appendix_a1_parameters": combined,
        "appendix_a2_space": space_df,
    }


def reproduce_all_tables() -> dict[str, object]:
    TABLES.mkdir(parents=True, exist_ok=True)
    out: dict[str, object] = {}
    out.update(reproduce_pv_tables())
    out.update(reproduce_benchmark_tables())
    out["table5"] = reproduce_table5()
    out["table6"] = reproduce_table6()
    out.update(reproduce_appendix_tables())
    return out
