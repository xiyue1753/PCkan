"""Plot the final Figure 2 phenomenon on DKASC-212."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DATA = Path(
    "data/raw_chronological_v2/coldstart_v2/"
    "figure2/site212/summary.csv"
)
OUT = DATA.with_name("fig_figure2.png")
SCALES = [0.25, 0.50, 0.60, 0.75, 1.00]


def main():
    data = pd.read_csv(DATA)
    x = np.arange(len(SCALES))
    plt.rcParams.update({
        "font.family": "Times New Roman",
        "font.size": 9,
        "axes.linewidth": 0.9,
        "axes.edgecolor": "black",
        "axes.labelcolor": "black",
        "xtick.color": "black",
        "ytick.color": "black",
    })
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    styles = {
        "hpo": dict(label="Hyperparameter tuning", color="#0072B2",
                    linestyle="-", marker="o"),
        "augmentation": dict(
            label="Replacement quality enhancement", color="#E69F00",
            linestyle="-", marker="D",
        ),
    }
    for curve, style in styles.items():
        rows = data[data["curve"] == curve].set_index("scale").loc[SCALES]
        vals = rows["delta_pct"].values
        ax.plot(x, vals, lw=1.8, ms=6, **style)
    ax.axhline(0, color="#777777", lw=0.8, ls=":")
    ax.axvline(1, color="#999999", lw=0.8, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{round(s * 100)}%" for s in SCALES])
    ax.set_xlabel("Training-data fraction")
    ax.set_ylabel("Relative validation MSE change (%)")
    ax.legend(frameon=False, loc="upper left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=3.5)
    fig.savefig(OUT, dpi=300, bbox_inches="tight")
    fig.savefig(OUT.with_suffix(".pdf"), bbox_inches="tight")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
