"""Create a non-confirmatory SHAP reference for the active 411-config pool.

This result is biased by adaptive search coverage and is not used to select
the main interaction pair or to support causal claims.
"""
from pathlib import Path
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import KFold, cross_val_score

from analyze_active_replacement_interaction import OUT, load_cohort


SEEDS = [0, 1, 42, 123, 2026]
REFERENCE_DIR = OUT / "shap_biased_reference"


def main():
    REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
    data, _ = load_cohort()
    features = [
        "learning_rate", "hidden_dim", "num_layers", "out_channels",
        "dropout", "use_mixup", "use_mixup_phys", "use_mixup_temporal",
        "use_jitter", "sigma_mixup", "sigma_phys", "sigma_temporal",
        "sigma_jitter", "augmentation_factor",
    ]
    x = data[["cfg_" + feature for feature in features]].copy()
    x.columns = features
    y = np.log10(data["objective_median_val_mse"].clip(lower=1e-8))

    importance_rows = []
    ranking_rows = []
    shap_stack = []
    for seed in SEEDS:
        model = GradientBoostingRegressor(
            n_estimators=400,
            max_depth=5,
            learning_rate=0.04,
            subsample=0.8,
            random_state=seed,
        )
        cv = KFold(n_splits=5, shuffle=True, random_state=seed)
        cv_r2 = cross_val_score(
            model, x, y, cv=cv, scoring="r2"
        ).mean()
        model.fit(x, y)
        explainer = shap.TreeExplainer(model)
        shap_values = np.asarray(explainer.shap_values(x))
        shap_stack.append(shap_values)
        importance = np.abs(shap_values).mean(axis=0)
        order = np.argsort(importance)[::-1]
        ranks = {
            features[index]: rank + 1
            for rank, index in enumerate(order)
        }

        interactions = np.asarray(
            explainer.shap_interaction_values(x)
        )
        pairs = []
        for i in range(len(features)):
            for j in range(i + 1, len(features)):
                pairs.append((
                    float(np.abs(interactions[:, i, j]).mean()),
                    frozenset((features[i], features[j])),
                ))
        pairs.sort(reverse=True)
        pair_ranks = {
            pair: rank + 1 for rank, (_, pair) in enumerate(pairs)
        }

        for feature, value in zip(features, importance):
            importance_rows.append({
                "gbdt_seed": seed,
                "feature": feature,
                "mean_abs_shap": float(value),
                "rank": ranks[feature],
            })
        augmentation = [
            "use_mixup", "use_mixup_phys", "use_mixup_temporal",
            "use_jitter", "sigma_mixup", "sigma_phys",
            "sigma_temporal", "sigma_jitter", "augmentation_factor",
        ]
        augmentation_rank = sorted(
            augmentation,
            key=lambda feature: importance[features.index(feature)],
            reverse=True,
        )
        ranking_rows.append({
            "gbdt_seed": seed,
            "cv_r2": float(cv_r2),
            "learning_rate_rank": ranks["learning_rate"],
            "factor_rank_all": ranks["augmentation_factor"],
            "factor_rank_augmentation":
                augmentation_rank.index("augmentation_factor") + 1,
            "lr_factor_interaction_rank": pair_ranks[
                frozenset(("learning_rate", "augmentation_factor"))
            ],
        })

    importance = pd.DataFrame(importance_rows)
    importance.to_csv(
        REFERENCE_DIR / "shap_importance_by_seed.csv", index=False
    )
    pd.DataFrame(ranking_rows).to_csv(
        REFERENCE_DIR / "shap_rank_summary.csv", index=False
    )

    grouped = (
        importance.groupby("feature")["mean_abs_shap"]
        .agg(["mean", "std"])
        .sort_values("mean")
    )
    plt.rcParams.update({
        "font.family": "Times New Roman",
        "font.size": 9,
        "axes.linewidth": 0.9,
        "axes.edgecolor": "black",
        "axes.labelcolor": "black",
        "xtick.color": "black",
        "ytick.color": "black",
    })
    stable_shap = np.mean(np.stack(shap_stack, axis=0), axis=0)
    cmap = LinearSegmentedColormap.from_list(
        "blue_magenta", ["#009EFF", "#7B2CBF", "#FF0080"]
    )
    shap.summary_plot(
        stable_shap,
        x.to_numpy(dtype=float),
        feature_names=features,
        max_display=10,
        show=False,
        color_bar=True,
        cmap=cmap,
        plot_size=(6.5, 5.8),
        alpha=0.85,
    )
    ax = plt.gca()
    ax.set_title("")
    ax.set_xlabel("SHAP value (impact on model output)", fontsize=9)
    ax.tick_params(direction="out", length=3.5, labelsize=8)
    ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.savefig(
        REFERENCE_DIR / "fig_shap_importance_figure10_style.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.savefig(
        REFERENCE_DIR / "fig_shap_importance_figure10_style.pdf",
        bbox_inches="tight",
    )
    paper_images = Path("paper_work/PC-KAN-layout/images")
    paper_images.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        shutil.copy2(
            REFERENCE_DIR / f"fig_shap_importance_figure10_style.{suffix}",
            paper_images / f"fig_shap_importance.{suffix}",
        )
    plt.close(plt.gcf())
    print(pd.DataFrame(ranking_rows).to_string(index=False))


if __name__ == "__main__":
    main()
