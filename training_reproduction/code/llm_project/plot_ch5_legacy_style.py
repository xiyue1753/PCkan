"""Rebuild Chapter 5 joint-search figures in the legacy paper style.

The script uses the active five-method comparison under
compare_50_r3_random_init/paper_runs_46_49_50_212_213.
It preserves the two-panel layout, Okabe-Ito colors, marker shapes,
piecewise-compressed y axes, and box-plus-jitter presentation of the
pre-revision figures.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.scale import FuncScale
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RESULT = (
    ROOT / "data" / "raw_chronological_v2" / "coldstart_v2"
    / "compare_50_r3_random_init"
    / "paper_runs_46_49_50_212_213"
    / "final_five_methods"
)
FIG_DIR = RESULT / "figs"
PAPER_IMAGES = ROOT / "paper_work" / "PC-KAN-layout" / "images"

METHODS = [
    ("a_llm_aug", "LLM", "#0072B2", "o"),
    ("c_tpe_aug", "TPE", "#E69F00", "^"),
    ("f_random_aug", "Random", "#009E73", "s"),
    ("i_dehb_aug", "DEHB", "#D55E00", "D"),
    ("h_hebo_aug", "HEBO", "#CC79A7", "P"),
]

# Each panel uses its own piecewise-compressed axis. The presentation remains
# identical to the legacy figures, while the tick locations follow the range
# observed at that site.
JOINT_AXIS = {
    212: {
        "segments": [(0.108, 0.0), (0.13, 0.48), (0.16, 0.70),
                     (0.20, 0.85), (0.40, 1.0)],
        "ticks": [0.108, 0.11, 0.12, 0.13, 0.14, 0.16, 0.20, 0.30, 0.40],
        "labels": ["0.108", "0.11", "0.12", "0.13", "0.14",
                   "0.16", "0.20", "0.30", "0.40"],
        "limits": (0.108, 0.40),
    },
    213: {
        "segments": [(0.156, 0.0), (0.17, 0.50), (0.19, 0.72),
                     (0.24, 0.86), (0.40, 1.0)],
        "ticks": [0.157, 0.16, 0.17, 0.18, 0.19, 0.22, 0.28, 0.34, 0.40],
        "labels": ["0.157", "0.16", "0.17", "0.18", "0.19",
                   "0.22", "0.28", "0.34", "0.40"],
        "limits": (0.156, 0.40),
    },
}

SPREAD_AXIS = {
    212: {
        "segments": [(0.106, 0.0), (0.118, 0.52), (0.13, 0.76),
                     (0.14, 0.90), (0.15, 1.0)],
        "ticks": [0.106, 0.110, 0.115, 0.120, 0.125, 0.130, 0.140, 0.150],
        "labels": ["0.106", "0.110", "0.115", "0.120",
                   "0.125", "0.130", "0.140", "0.150"],
        "limits": (0.106, 0.15),
    },
    213: {
        "segments": [(0.154, 0.0), (0.165, 0.52), (0.175, 0.76),
                     (0.185, 0.92), (0.19, 1.0)],
        "ticks": [0.155, 0.160, 0.165, 0.170, 0.175, 0.180, 0.185, 0.190],
        "labels": ["0.155", "0.160", "0.165", "0.170",
                   "0.175", "0.180", "0.185", "0.190"],
        "limits": (0.154, 0.19),
    },
}


def _fwd(values, segments):
    values = np.asarray(values, dtype=float)
    out = np.empty_like(values)
    for i in range(len(segments) - 1):
        y0, d0 = segments[i]
        y1, d1 = segments[i + 1]
        mask = (values >= y0) & (values < y1)
        out[mask] = d0 + (values[mask] - y0) / (y1 - y0) * (d1 - d0)
    out[values >= segments[-1][0]] = segments[-1][1]
    out[values < segments[0][0]] = segments[0][1]
    return out


def _inv(display, segments):
    display = np.asarray(display, dtype=float)
    out = np.empty_like(display)
    for i in range(len(segments) - 1):
        y0, d0 = segments[i]
        y1, d1 = segments[i + 1]
        mask = (display >= d0) & (display < d1)
        out[mask] = y0 + (display[mask] - d0) / (d1 - d0) * (y1 - y0)
    out[display >= segments[-1][1]] = segments[-1][0]
    out[display < segments[0][1]] = segments[0][0]
    return out


def _scale(ax, spec):
    segments = spec["segments"]
    return FuncScale(
        ax,
        (lambda values: _fwd(values, segments),
         lambda values: _inv(values, segments)),
    )


def _configure_y_axis(ax, spec):
    ax.set_ylim(*spec["limits"])
    ax.set_yticks(spec["ticks"])
    ax.set_yticklabels(spec["labels"], fontsize=7)


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 9,
        "axes.linewidth": 0.9,
        "axes.edgecolor": "black",
        "axes.labelcolor": "black",
        "xtick.color": "black",
        "ytick.color": "black",
        "legend.fontsize": 7.5,
    })


def curve_rows(trials: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for site in [212, 213]:
        for group, label, _, _ in METHODS:
            block = trials[
                (trials["site"].astype(str) == str(site))
                & (trials["group"] == group)
            ]
            runs = sorted(block["search_seed"].astype(int).unique().tolist())
            if len(runs) != 3:
                raise RuntimeError(f"Expected 3 runs for {site}/{group}, got {runs}")
            for run_id in runs:
                run = block[block["search_seed"] == run_id].sort_values("trial")
                values = run["objective_median_val_mse"].to_numpy(dtype=float)
                best = np.minimum.accumulate(values)
                for trial, raw, best_value in zip(
                    run["trial"], values, best
                ):
                    rows.append({
                        "site": site,
                        "search_run": run_id,
                        "group": group,
                        "method": label,
                        "trial": int(trial),
                        "objective_median_val_mse": float(raw),
                        "best_so_far_objective": float(best_value),
                    })
    return pd.DataFrame(rows)


def plot_joint_search(curves: pd.DataFrame) -> None:
    fig, axes = plt.subplots(
        1, 2, figsize=(8.6, 2.9), gridspec_kw={"wspace": 0.28}
    )
    for ax, site, title in zip(
        axes, [212, 213], ["DKASC-212", "DKASC-213"]
    ):
        spec = JOINT_AXIS[site]
        ax.set_yscale(_scale(ax, spec))
        for group, label, color, marker in METHODS:
            block = curves[
                (curves["site"] == site) & (curves["group"] == group)
            ]
            mean = (
                block.groupby("trial", as_index=False)["best_so_far_objective"]
                .mean().sort_values("trial")
            )
            ax.plot(
                mean["trial"], mean["best_so_far_objective"],
                color=color, marker=marker, linewidth=1.7, markersize=4.0,
                markerfacecolor=color, markeredgecolor=color, label=label,
            )
        ax.set_xlim(0.5, 10.5)
        ax.set_xticks(range(1, 11))
        _configure_y_axis(ax, spec)
        ax.set_title(title, fontsize=10, pad=6)
        ax.set_xlabel("Trial")
        ax.tick_params(direction="out", length=3.5, labelsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if site == 212:
            ax.set_ylabel("Best-so-far median val. MSE", fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, frameon=False, loc="upper center",
        bbox_to_anchor=(0.5, 1.06), ncol=len(METHODS),
        handlelength=2.2, columnspacing=1.2,
    )
    fig.savefig(
        FIG_DIR / "fig_llm_joint_search_r3.pdf",
        bbox_inches="tight",
    )
    fig.savefig(
        FIG_DIR / "fig_llm_joint_search_r3.png",
        dpi=300, bbox_inches="tight",
    )
    plt.close(fig)


def plot_r3_spread(run_level: pd.DataFrame) -> None:
    fig, axes = plt.subplots(
        1, 2, figsize=(8.6, 2.9), gridspec_kw={"wspace": 0.30}
    )
    rng = np.random.default_rng(0)
    for ax, site, title in zip(
        axes, [212, 213], ["DKASC-212", "DKASC-213"]
    ):
        spec = SPREAD_AXIS[site]
        values = []
        for group, _, _, _ in METHODS:
            block = run_level[
                (run_level["site"].astype(str) == str(site))
                & (run_level["group"] == group)
            ].sort_values("search_seed")
            vals = block["best_val_mean"].to_numpy(dtype=float)
            if len(vals) != 3:
                raise RuntimeError(f"Expected 3 values for {site}/{group}")
            values.append(vals)

        ax.set_yscale(_scale(ax, spec))
        xpos = np.arange(len(METHODS))
        bp = ax.boxplot(
            values, positions=xpos, widths=0.5, patch_artist=True,
            boxprops={"linewidth": 0.8, "edgecolor": "black"},
            medianprops={"color": "black", "linewidth": 0.8},
            whiskerprops={"color": "black", "linewidth": 0.8},
            capprops={"color": "black", "linewidth": 0.8},
            showfliers=False,
        )
        for patch, (_, _, color, _) in zip(bp["boxes"], METHODS):
            patch.set_facecolor(color)
            patch.set_alpha(0.35)
        for index, ((_, _, color, _), vals) in enumerate(zip(METHODS, values)):
            jitter = rng.uniform(-0.12, 0.12, len(vals))
            ax.scatter(
                index + jitter, vals, s=35, color=color,
                edgecolor="black", linewidth=0.4, zorder=3,
            )
        ax.set_xlim(-0.6, len(METHODS) - 0.4)
        ax.set_xticks(xpos)
        ax.set_xticklabels([label for _, label, _, _ in METHODS])
        _configure_y_axis(ax, spec)
        ax.set_title(title, fontsize=10, pad=6)
        ax.set_xlabel("Method")
        ax.tick_params(direction="out", length=3.5, labelsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if site == 212:
            ax.set_ylabel("Best val. MSE (5-seed mean)", fontsize=9)
    fig.savefig(
        FIG_DIR / "fig_llm_r3_spread_r3.pdf",
        bbox_inches="tight",
    )
    fig.savefig(
        FIG_DIR / "fig_llm_r3_spread_r3.png",
        dpi=300, bbox_inches="tight",
    )
    plt.close(fig)


def main() -> None:
    configure_style()
    trials = pd.read_csv(RESULT / "trials_all_runs.csv")
    run_level = pd.read_csv(RESULT / "run_level.csv")
    curves = curve_rows(trials)
    curves.to_csv(RESULT / "best_so_far_curves.csv", index=False)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_IMAGES.mkdir(parents=True, exist_ok=True)
    plot_joint_search(curves)
    plot_r3_spread(run_level)

    for name in [
        "fig_llm_joint_search_r3.pdf",
        "fig_llm_joint_search_r3.png",
        "fig_llm_r3_spread_r3.pdf",
        "fig_llm_r3_spread_r3.png",
    ]:
        shutil.copy2(FIG_DIR / name, PAPER_IMAGES / name)
    print(f"Saved figures to {FIG_DIR} and {PAPER_IMAGES}")


if __name__ == "__main__":
    main()
