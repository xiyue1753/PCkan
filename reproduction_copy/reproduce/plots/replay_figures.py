"""Plot cached predictions and frozen analysis tables without fitting models."""
from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..config import (
    FIGURES,
    INTERACTION,
    PAPER_10SEED,
    SHAP_REFERENCE,
    TABLES,
)


def _style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 9,
        "axes.linewidth": 0.9,
        "axes.edgecolor": "black",
        "axes.labelcolor": "black",
        "xtick.color": "black",
        "ytick.color": "black",
        "legend.fontsize": 8,
    })


def _save(fig: plt.Figure, stem: Path, pdf: bool = True) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    if pdf:
        fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def replay_fig6_prediction() -> None:
    """Replot Figure 6 from cached seed-83 predictions; no training."""
    _style()
    cache = PAPER_10SEED / "paper_nonllm" / "pred_DKASC11"
    true = np.load(cache / "true_s83.npy")
    fc = np.load(cache / "pred_FC_s83.npy")
    pckan = np.load(cache / "pred_M5_s83.npy")
    stamps = np.load(cache / "stamps.npy")
    dt = pd.to_datetime(stamps[:, 0])
    days = ["2016-11-26", "2016-11-23", "2016-12-08"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, day in zip(axes, days):
        idx = np.where(dt.normalize() == pd.Timestamp(day))[0]
        if len(idx) == 0:
            raise RuntimeError(f"cached date missing: {day}")
        times = dt[idx]
        x = (times.hour + times.minute / 60.0).to_numpy()
        ax.plot(x, true[idx, 0], color="#222222", lw=2.0,
                label="Ground truth")
        ax.plot(x, fc[idx, 0], color="#0072B2", lw=1.4, label="FC")
        ax.plot(x, pckan[idx, 0], color="#D55E00", lw=1.4, label="PC-KAN")
        ax.set_title(day)
        ax.set_xlim(0, 24)
        ax.set_xticks(np.arange(0, 25, 4))
        ax.set_xlabel("Time of day (h)")
        ax.grid(alpha=0.3, lw=0.5)
    axes[0].set_ylabel("PV power")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="lower center", frameon=False)
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    _save(fig, FIGURES / "fig6_prediction_examples")


def replay_shap_reference() -> None:
    """Replay frozen SHAP outputs; never refit boosted trees."""
    for suffix in ["png", "pdf"]:
        source = SHAP_REFERENCE / f"fig_shap_importance_figure10_style.{suffix}"
        shutil.copy2(
            source, FIGURES / f"fig10_shap_beeswarm_frozen.{suffix}"
        )


def replay_interaction_figures() -> None:
    """Replot Figure 11 and Table 6 from frozen bins and coefficients."""
    _style()
    bins = pd.read_csv(INTERACTION / "lr_factor_bins.csv")
    lr_order = ["Low lr", "Mid lr", "High lr"]
    factor_order = ["Low factor", "Mid factor", "High factor"]
    colors = ["#0072B2", "#E69F00", "#D55E00"]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.9),
                             gridspec_kw={"wspace": 0.18})
    x = np.arange(len(lr_order))
    width = 0.26
    for ax, site in zip(axes, [212, 213]):
        part = bins[bins["site"].astype(str) == str(site)]
        table = part.pivot(
            index="lr_group", columns="factor_group",
            values="mean_validation_mse",
        ).loc[lr_order, factor_order]
        values = table.to_numpy()
        for j, factor_group in enumerate(factor_order):
            ax.bar(
                x + (j - 1) * width, values[:, j], width=width,
                color=colors[j], label=factor_group.replace(" factor", ""),
            )
            for i, value in enumerate(values[:, j]):
                ax.text(x[i] + (j - 1) * width, value + 0.008,
                        f"{value:.3f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels(lr_order)
        ax.set_title(f"DKASC-{site}")
        ax.set_xlabel("Learning rate")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("Mean validation MSE")
    axes[0].legend(title="Augmentation factor", frameon=False)
    fig.tight_layout()
    _save(fig, FIGURES / "fig11_lr_factor_interaction")


def replay_all() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    replay_fig6_prediction()
    replay_shap_reference()
    replay_interaction_figures()
