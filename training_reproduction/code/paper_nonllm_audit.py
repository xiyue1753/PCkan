"""Rebuild non-LLM result tables from the unified 10-seed results."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))

from config import DATA_DIR, MODEL_DIR  # noqa: E402
from mode_code import CNN_LSTM_Head  # noqa: E402

RESULT = DATA_DIR / "raw_chronological_v2" / "paper_10seed_unified"
OUT = RESULT / "paper_nonllm"
SEEDS = [3, 11, 22, 29, 33, 55, 83, 101, 109, 2026]


def summarize(df, configs, metric, mae):
    rows = []
    for site, group in df.groupby("site"):
        row = {"site": site}
        fc = group[group["config"] == "FC"].set_index("seed")[metric]
        for config in configs:
            vals = group[group["config"] == config].set_index("seed")
            x = vals[metric].reindex(fc.index)
            m = vals[mae].reindex(fc.index)
            d = (x - fc) / fc * 100
            p = stats.ttest_rel(x, fc).pvalue if config != "FC" else np.nan
            row[f"{config}_MSE_mean"] = x.mean()
            row[f"{config}_MSE_std"] = x.std()
            row[f"{config}_MAE_mean"] = m.mean()
            row[f"{config}_delta_pct"] = d.mean() if config != "FC" else 0.0
            row[f"{config}_p"] = p
        rows.append(row)
    return pd.DataFrame(rows)


def benchmark(df, metric, mae):
    rows = []
    fc = df[df["model"] == "FC"].set_index("seed")
    for model, group in df.groupby("model"):
        vals = group.set_index("seed")
        x = vals[metric].reindex(fc.index)
        m = vals[mae].reindex(fc.index)
        rows.append({
            "model": model,
            "MSE_mean": x.mean(), "MSE_std": x.std(),
            "MAE_mean": m.mean(),
            "CV_pct": x.std() / x.mean() * 100,
            "delta_pct": ((x.mean() - fc[metric].mean())
                          / fc[metric].mean() * 100) if model != "FC" else 0.0,
            "paired_p": stats.ttest_rel(x, fc[metric]).pvalue
            if model != "FC" else np.nan,
            "wins": int((x < fc[metric]).sum()) if model != "FC" else np.nan,
        })
    return pd.DataFrame(rows)


def parameter_counts():
    rows = []
    for dataset, in_features, horizon in [
        ("PV-6ch", 6, 24), ("PV-7ch", 7, 24), ("electricity", 321, 96)
    ]:
        for model, kwargs in [
            ("FC", {}),
            ("PC-KAN", dict(use_kanconv=True, kan_gate_init=1.0)),
        ]:
            net = CNN_LSTM_Head(
                in_features=in_features, horizon=horizon,
                head_type="FC", device="cpu", **kwargs
            )
            rows.append({
                "dataset": dataset, "model": model,
                "parameters": sum(
                    p.numel() for p in net.parameters() if p.requires_grad
                ),
            })
    return pd.DataFrame(rows)


def tex_escape(site):
    return site.replace("_", "\\_")


def make_tex(main_summary, gen_tables):
    lines = [
        "% Auto-generated from paper_10seed_unified",
        "% PC-KAN = KANConv_M5 (use_kanconv=True, kan_gate_init=1.0)",
        "\\begin{table*}[!t]",
        "\\centering",
        "\\caption{Ten-seed test-set MSE $\\pm$ std and MAE over ten PV sites.}",
        "\\label{tab:main-paper_10seed}",
        "\\footnotesize",
        "\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}lcccccccc@{\\extracolsep\\fill}}",
        "\\toprule",
        "& \\multicolumn{2}{c}{\\textbf{FC}} & \\multicolumn{2}{c}{\\textbf{PC-KAN}} & "
        "\\multicolumn{2}{c}{\\textbf{SV-KAN}} & \\multicolumn{2}{c}{\\textbf{ConvKAN}} \\\\",
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}",
        "\\textbf{Site} & \\textbf{MSE} & \\textbf{MAE} & \\textbf{MSE} & "
        "\\textbf{MAE} & \\textbf{MSE} & \\textbf{MAE} & \\textbf{MSE} & \\textbf{MAE} \\\\",
        "\\midrule",
    ]
    for _, r in main_summary.iterrows():
        vals = []
        for c in ["FC", "KANConv_M5", "Shared", "Kernel"]:
            vals += [
                f"{r[f'{c}_MSE_mean']:.4f}$\\pm${r[f'{c}_MSE_std']:.4f}",
                f"{r[f'{c}_MAE_mean']:.4f}",
            ]
        lines.append(f"{tex_escape(r['site'])} & " + " & ".join(vals) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular*}", "\\end{table*}", ""]

    for dataset, table in gen_tables.items():
        lines += [
            "\\begin{table}[!t]", "\\centering",
            f"\\caption{{Ten-seed test-set performance on {dataset}.}}",
            f"\\label{{tab:{dataset.lower()}-paper_10seed}}", "\\small",
            "\\begin{tabular}{lcccc}", "\\toprule",
            "Model & MSE & Std & MAE & $\\Delta$ vs FC \\\\", "\\midrule",
        ]
        for _, r in table.iterrows():
            lines.append(
                f"{r['model']} & {r['MSE_mean']:.4f} & {r['MSE_std']:.4f} "
                f"& {r['MAE_mean']:.4f} & {r['delta_pct']:+.2f}\\% \\\\"
            )
        lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    main_df = pd.read_csv(RESULT / "main.csv")
    configs = ["FC", "KANConv_M5", "Shared", "Kernel",
               "KANConv_base", "Frozen", "LinearCalib", "MLPConv"]
    main_summary = summarize(main_df, configs, "norm_MSE", "norm_MAE")
    main_summary.to_csv(OUT / "main_table_all_models.csv", index=False)

    et = pd.read_csv(RESULT / "ettm2.csv")
    el = pd.read_csv(RESULT / "electricity.csv")
    raw_electricity = pd.read_csv(DATA_DIR / "benchmarks" / "electricity.csv")
    raw_values = raw_electricity.drop(
        columns=["date"], errors="ignore"
    ).values.astype("float32")
    train_end = int(len(raw_values) * 0.7)
    electricity_scale = StandardScaler().fit(
        raw_values[:train_end]
    ).scale_[-1]
    # The paper table reports standardized-origin metrics for Electricity.
    el["MSE"] = el["MSE"] / float(electricity_scale) ** 2
    el["MAE"] = el["MAE"] / float(electricity_scale)
    et_summary = benchmark(et, "norm_MSE", "norm_MAE")
    el_summary = benchmark(el, "MSE", "MAE")
    et_summary.to_csv(OUT / "ettm2_table.csv", index=False)
    el_summary.to_csv(OUT / "electricity_table.csv", index=False)

    abst = pd.read_csv(RESULT / "ablation.csv")
    abl_summary = abst.groupby("config").agg(
        n=("seed", "size"), MSE_mean=("norm_MSE", "mean"),
        MSE_std=("norm_MSE", "std"), MAE_mean=("norm_MAE", "mean")
    ).reset_index()
    abl_summary.to_csv(OUT / "ablation_table.csv", index=False)
    params = parameter_counts()
    params.to_csv(OUT / "parameter_counts.csv", index=False)
    manifest = {
        "paper_seeds": SEEDS,
        "pc_kan_identity": "KANConv_M5: use_kanconv=True, kan_gate_init=1.0",
        "main_rows": len(main_df), "ablation_rows": len(abst),
        "ettm2_rows": len(et), "electricity_rows": len(el),
        "paper_items": ["Table 1", "Table 2", "Table 3",
                        "Fig. 6", "Fig. 7 ablation"],
    }
    (OUT / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(main_summary.to_string(index=False))
    print(et_summary.to_string(index=False))
    print(el_summary.to_string(index=False))
    print(abl_summary.to_string(index=False))
    print(params.to_string(index=False))


if __name__ == "__main__":
    main()
