"""Analyze the mechanism-driven lr x replacement-factor interaction.

Learning rate controls how quickly the model adapts to a changed training
distribution. Replacement factor controls how much of the original training
set is replaced. Their interaction is therefore a direct model-data coupling
test under the fixed-update protocol. Manual remains in the pooled cohort.

SHAP is not used as primary evidence. Earlier and current SHAP screens are
biased references because configurations are adaptively chosen.
"""
from pathlib import Path
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from llm_search_space import config_hash


ROOT = Path(
    "data/raw_chronological_v2/coldstart_v2/"
    "compare_50_r3_random_init"
)
OUT = ROOT / "analysis" / "replacement_interaction_seeds46_49_50"
INPUTS = [
    ROOT / "paper_runs_46_49_50_212_213/final/trials_all_runs.csv",
    ROOT / "paper_runs_46_49_50_extra_methods/trials.csv",
    ROOT / "ablations_joint_separate_seeds46_49_50/final/trials_all_runs.csv",
]
GROUPS = [
    "a_llm_aug",
    "c_tpe_aug",
    "e_manual_aug",
    "f_random_aug",
    "g_llm_noctx",
    "sep_llm",
    "h_hebo_aug",
]
LABELS = {
    "a_llm_aug": "Joint LLM+Aug",
    "c_tpe_aug": "TPE+Aug",
    "e_manual_aug": "Manual",
    "f_random_aug": "Random+Aug",
    "g_llm_noctx": "LLM no-context+Aug",
    "sep_llm": "LLM Separate",
    "h_hebo_aug": "HEBO+Aug",
}


def load_cohort():
    data = pd.concat(
        [pd.read_csv(path) for path in INPUTS], ignore_index=True
    )
    data = data[data["group"].isin(GROUPS)].copy()
    cfg_cols = [col for col in data if col.startswith("cfg_")]
    data["config_hash_calculated"] = [
        config_hash({col[4:]: row[col] for col in cfg_cols})
        for _, row in data.iterrows()
    ]
    data["site"] = data["site"].astype(str)
    data["run_cluster"] = (
        data["site"] + "_"
        + data["search_seed"].astype(str) + "_"
        + data["group"].astype(str)
    )
    # Keep one row per evaluated configuration. Existing joint rows also occur
    # in the ablation aggregation, so this avoids double-counting them.
    data = (
        data.sort_values(["site", "config_hash_calculated", "group"])
        .drop_duplicates(["site", "config_hash_calculated"])
        .copy()
    )
    data["log_lr"] = np.log10(data["cfg_learning_rate"])
    lr_mean = float(data["log_lr"].mean())
    lr_std = float(data["log_lr"].std(ddof=0))
    factor_mean = float(data["cfg_augmentation_factor"].mean())
    factor_std = float(data["cfg_augmentation_factor"].std(ddof=0))
    data["z_lr"] = (data["log_lr"] - lr_mean) / lr_std
    data["z_factor"] = (
        data["cfg_augmentation_factor"] - factor_mean
    ) / factor_std
    data["log_y"] = np.log10(
        data["objective_median_val_mse"].clip(lower=1e-8)
    )
    if len(data) != 411:
        raise RuntimeError(f"Expected 411 unique configs, found {len(data)}")
    scaling = {
        "log_lr_mean": lr_mean,
        "log_lr_sd": lr_std,
        "factor_mean": factor_mean,
        "factor_sd": factor_std,
    }
    return data, scaling


def build_design(data):
    design = pd.DataFrame({"const": 1.0}, index=data.index)
    for site in sorted(data["site"].unique())[1:]:
        design[f"site_{site}"] = (data["site"] == site).astype(float)
    for group in sorted(data["group"].unique())[1:]:
        design[f"group_{group}"] = (data["group"] == group).astype(float)
    design["z_lr"] = data["z_lr"]
    design["z_factor"] = data["z_factor"]
    design["z_lr_x_z_factor"] = data["z_lr"] * data["z_factor"]
    return design


def fit_ols(data, cluster=False):
    design = build_design(data)
    x = design.to_numpy(dtype=float)
    y = data["log_y"].to_numpy(dtype=float)
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    residual = y - x @ beta
    xtx_inv = np.linalg.inv(x.T @ x)
    n, k = x.shape

    if cluster:
        meat = np.zeros((k, k))
        positions = data.index
        for _, idx in data.groupby("run_cluster").groups.items():
            loc = positions.get_indexer(idx)
            score = x[loc].T @ residual[loc]
            meat += np.outer(score, score)
        groups = int(data["run_cluster"].nunique())
        covariance = xtx_inv @ meat @ xtx_inv
        covariance *= (groups / (groups - 1)) * ((n - 1) / (n - k))
        degrees = groups - 1
    else:
        weights = residual ** 2
        meat = x.T @ (x * weights[:, None])
        covariance = xtx_inv @ meat @ xtx_inv
        degrees = n - k

    se = np.sqrt(np.diag(covariance))
    t_value = beta / se
    p_value = 2 * stats.t.sf(np.abs(t_value), degrees)
    fitted = x @ beta
    r2 = 1.0 - np.sum(residual ** 2) / np.sum((y - y.mean()) ** 2)
    return {
        "names": list(design.columns),
        "design": design,
        "beta": beta,
        "se": se,
        "p": p_value,
        "cov": covariance,
        "df": degrees,
        "r2": r2,
        "n": n,
        "clusters": int(data["run_cluster"].nunique()),
        "fitted": fitted,
    }


def key_coefficients(fit):
    rows = []
    for name in ("z_lr", "z_factor", "z_lr_x_z_factor"):
        i = fit["names"].index(name)
        rows.append({
            "term": name,
            "coefficient_log10_mse": float(fit["beta"][i]),
            "standard_error": float(fit["se"][i]),
            "ci95_low": float(fit["beta"][i] - 1.96 * fit["se"][i]),
            "ci95_high": float(fit["beta"][i] + 1.96 * fit["se"][i]),
            "p_value": float(fit["p"][i]),
            "n": fit["n"],
            "clusters": fit["clusters"],
            "r_squared": float(fit["r2"]),
        })
    return pd.DataFrame(rows)


def conditional_factor_slopes(fit):
    names = fit["names"]
    beta = fit["beta"]
    covariance = fit["cov"]
    i_factor = names.index("z_factor")
    i_interaction = names.index("z_lr_x_z_factor")
    rows = []
    for z_lr, label in [
        (-1.0, "low lr (-1 SD)"),
        (0.0, "mean lr"),
        (1.0, "high lr (+1 SD)"),
    ]:
        contrast = np.zeros(len(names))
        contrast[i_factor] = 1.0
        contrast[i_interaction] = z_lr
        estimate = float(contrast @ beta)
        se = float(np.sqrt(contrast @ covariance @ contrast))
        rows.append({
            "lr_group": label,
            "z_lr": z_lr,
            "slope_log10_mse_per_factor_sd": estimate,
            "ci95_low": estimate - 1.96 * se,
            "ci95_high": estimate + 1.96 * se,
            "p_value": float(
                2 * stats.t.sf(abs(estimate / se), fit["df"])
            ),
            "approx_mse_change_pct_per_factor_sd": float(
                (10.0 ** estimate - 1.0) * 100.0
            ),
        })
    return pd.DataFrame(rows)


def grouped_lr_factor_bins(data):
    data = data.copy()
    data["lr_group"] = pd.qcut(
        data["log_lr"], 3, labels=["Low lr", "Mid lr", "High lr"],
    )
    data["factor_group"] = pd.qcut(
        data["cfg_augmentation_factor"], 3,
        labels=["Low factor", "Mid factor", "High factor"],
    )
    return (
        data.groupby(
            ["site", "lr_group", "factor_group"], observed=True
        )
        .agg(
            samples=("objective_median_val_mse", "size"),
            mean_validation_mse=("objective_median_val_mse", "mean"),
            median_validation_mse=("objective_median_val_mse", "median"),
        )
        .reset_index()
    )


def plot_grouped_bars(bins):
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 9,
        "axes.linewidth": 0.8,
    })
    lr_order = ["Low lr", "Mid lr", "High lr"]
    factor_order = ["Low factor", "Mid factor", "High factor"]
    colors = ["#0072B2", "#E69F00", "#D55E00"]
    fig, axes = plt.subplots(
        1, 2, figsize=(10.2, 3.9), gridspec_kw={"wspace": 0.18}
    )
    x = np.arange(len(lr_order))
    width = 0.26
    for ax, site in zip(axes, [212, 213]):
        part = bins[bins["site"] == str(site)]
        table = part.pivot(
            index="lr_group", columns="factor_group",
            values="mean_validation_mse",
        ).loc[lr_order, factor_order]
        values = table.to_numpy()
        for j, factor_group in enumerate(factor_order):
            ax.bar(
                x + (j - 1) * width, values[:, j], width=width,
                color=colors[j],
                label=factor_group.replace(" factor", ""),
            )
            for i, value in enumerate(values[:, j]):
                ax.text(
                    x[i] + (j - 1) * width, value + 0.008,
                    f"{value:.3f}", ha="center", va="bottom", fontsize=7,
                )
        ax.set_xticks(x)
        ax.set_xticklabels(lr_order)
        ax.set_title(f"DKASC-{site}")
        ax.set_xlabel("Learning rate")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(direction="out", length=3, labelsize=8)
    axes[0].set_ylabel("Mean validation MSE")
    axes[0].legend(title="Augmentation factor", frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data, scaling = load_cohort()
    primary = fit_ols(data, cluster=True)

    data[[
        "site", "group", "search_seed", "config_hash_calculated",
        "objective_median_val_mse", "cfg_learning_rate",
        "cfg_augmentation_factor", "log_lr", "z_lr", "z_factor",
        "log_y",
    ]].to_csv(OUT / "analysis_cohort.csv", index=False)

    coefficients = key_coefficients(primary)
    coefficients.insert(0, "model", "cluster_robust")
    coefficients.to_csv(OUT / "model_coefficients.csv", index=False)

    slopes = conditional_factor_slopes(primary)
    bins = grouped_lr_factor_bins(data)
    bins.to_csv(OUT / "lr_factor_bins.csv", index=False)

    pd.DataFrame([{
        **scaling,
        "n_unique_site_config": primary["n"],
        "clusters": primary["clusters"],
        "r_squared": float(primary["r2"]),
        "interaction_coefficient": float(
            primary["beta"][
                primary["names"].index("z_lr_x_z_factor")
            ]
        ),
        "interaction_p_value_cluster": float(
            primary["p"][primary["names"].index("z_lr_x_z_factor")]
        ),
        "conditional_factor_slopes": slopes.to_dict(orient="records"),
        "analysis_pool": "all strict replacement configurations including Manual",
        "variable_selection_rationale":
            "mechanism-driven: learning rate controls optimization speed and "
            "replacement factor controls the proportion of original training "
            "samples replaced under a fixed update budget",
        "shap_reference_note":
            "SHAP is retained only as a biased auxiliary reference. It is not "
            "used to claim that lr x factor is the top-ranked pair.",
        "excluded_groups": "LLM no-Aug, DEHB",
    }]).to_json(
        OUT / "interaction_summary.json", orient="records", indent=2
    )

    fig = plot_grouped_bars(bins)
    fig.savefig(
        OUT / "fig_lr_factor_grouped_bars.png",
        dpi=300,
        bbox_inches="tight",
    )
    fig.savefig(
        OUT / "fig_lr_factor_grouped_bars.pdf",
        bbox_inches="tight",
    )
    paper_images = Path("paper_work/PC-KAN-layout/images")
    paper_images.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        shutil.copy2(
            OUT / f"fig_lr_factor_grouped_bars.{suffix}",
            paper_images / f"fig_lr_factor_interaction.{suffix}",
        )
    plt.close(fig)
    print(coefficients.to_string(index=False))
    print(bins.to_string(index=False))


if __name__ == "__main__":
    main()
