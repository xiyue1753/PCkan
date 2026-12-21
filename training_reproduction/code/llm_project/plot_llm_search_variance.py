"""Plot best-so-far variability across five independent LLM API runs."""
from pathlib import Path
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RESULT = (
    ROOT / "data" / "raw_chronological_v2" / "coldstart_v2"
    / "compare_50_r3_random_init" / "llm_search_variance_61_65_30ep"
    / "final"
)
FIG_DIR = RESULT / "figs"
PAPER_IMAGES = ROOT / "paper_work" / "PC-KAN-layout" / "images"


def run_curves(trials: pd.DataFrame, site: int) -> tuple[np.ndarray, np.ndarray]:
    block = trials[
        (trials["site"].astype(str) == str(site))
        & (trials["group"] == "a_llm_aug")
    ]
    rows = []
    for _, run in block.groupby("search_seed"):
        run = run.sort_values("trial")
        rows.append(
            np.minimum.accumulate(
                run["objective_median_val_mse"].to_numpy(dtype=float)
            )
        )
    curves = np.vstack(rows)
    if curves.shape != (5, 10):
        raise RuntimeError(f"Expected five ten-trial runs for {site}; got {curves.shape}")
    return np.arange(1, 11), curves


def main() -> None:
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
    trials = pd.read_csv(RESULT / "trials_all_runs.csv")
    fig, axes = plt.subplots(
        1, 2, figsize=(9.2, 3.4), gridspec_kw={"wspace": 0.22}
    )
    for ax, site in zip(axes, [212, 213]):
        x, curves = run_curves(trials, site)
        mean = curves.mean(axis=0)
        sd = curves.std(axis=0, ddof=1)
        for curve in curves:
            ax.plot(x, curve, color="#A6CEE3", linewidth=0.95, alpha=0.9)
        ax.fill_between(
            x, mean - sd, mean + sd, color="#D55E00",
            alpha=0.14, linewidth=0,
        )
        ax.plot(
            x, mean, color="#D55E00", marker="o", linewidth=2.0,
            markersize=4.5, label="Mean",
        )
        ax.fill_between(
            x, mean - sd, mean + sd, color="#D55E00",
            alpha=0.14, linewidth=0, label="$\\pm$1 SD",
        )
        ax.set_title(f"DKASC-{site}", fontsize=11, pad=7)
        ax.set_xlabel("Trial")
        ax.set_xlim(0.7, 10.3)
        ax.set_xticks(range(1, 11))
        ax.tick_params(direction="out", length=3.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=False, loc="upper right")
    axes[0].set_ylabel("Best-so-far validation MSE")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_IMAGES.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        out = FIG_DIR / f"fig_llm_search_variance.{suffix}"
        fig.savefig(out, dpi=300 if suffix == "png" else None, bbox_inches="tight")
        shutil.copy2(out, PAPER_IMAGES / out.name)
    plt.close(fig)
    print(f"Saved variance figure to {FIG_DIR} and {PAPER_IMAGES}")


if __name__ == "__main__":
    main()
