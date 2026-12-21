"""Audit the no-training boundary and reproduced numerical targets."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import FIGURES, OUTPUTS, ROOT, TABLES


BANNED_IMPORTS = {
    "torch", "tensorflow", "keras", "transformers", "openai", "requests",
    "httpx", "optuna", "hebo", "dehb", "shap", "sklearn",
}
BANNED_CALLS = {
    "fit", "fit_transform", "train", "train_one", "train_one_val",
    "partial_fit", "GradientBoostingRegressor", "OpenAI",
}


def _source_audit() -> list[str]:
    findings = []
    for path in sorted((ROOT / "reproduce").rglob("*.py")):
        if path.name == "audit.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root in BANNED_IMPORTS:
                        findings.append(
                            f"{path.relative_to(ROOT)}:{node.lineno} "
                            f"imports {alias.name}"
                        )
            elif isinstance(node, ast.ImportFrom):
                module = (node.module or "").split(".")[0]
                if module in BANNED_IMPORTS:
                    findings.append(
                        f"{path.relative_to(ROOT)}:{node.lineno} "
                        f"imports from {node.module}"
                    )
            elif isinstance(node, ast.Call):
                func = node.func
                name = (
                    func.attr if isinstance(func, ast.Attribute)
                    else func.id if isinstance(func, ast.Name) else ""
                )
                if name in BANNED_CALLS:
                    findings.append(
                        f"{path.relative_to(ROOT)}:{node.lineno} calls {name}"
                    )
    return findings


def _check_close(errors: list[str], name: str, actual: float,
                 expected: float, tol: float = 5e-4) -> None:
    if not np.isclose(actual, expected, atol=tol, rtol=0):
        errors.append(f"{name}: got {actual:.6f}, expected {expected:.6f}")


def _numeric_audit() -> list[str]:
    errors: list[str] = []
    table2 = pd.read_csv(TABLES / "table2_pv_delta.csv")
    _check_close(errors, "Table 2 PC-KAN mean", table2["PC-KAN"].mean(), -6.722)
    _check_close(errors, "Table 2 SV-KAN mean", table2["SV-KAN"].mean(), -3.30,
                 tol=0.02)
    _check_close(errors, "Table 2 ConvKAN mean", table2["ConvKAN"].mean(), 6.76,
                 tol=0.02)

    table3 = pd.read_csv(TABLES / "table3_benchmark_mse_mae.csv").set_index(
        ["dataset", "config"]
    )
    _check_close(errors, "Table 3 electricity PC-KAN delta",
                 table3.loc[("electricity", "PC-KAN"), "delta_pct_vs_fc"],
                 -19.156, tol=0.01)
    _check_close(errors, "Table 3 ETTm2 PC-KAN delta",
                 table3.loc[("ETTm2", "PC-KAN"), "delta_pct_vs_fc"],
                 -12.528, tol=0.01)

    table4 = pd.read_csv(TABLES / "table4_seed_cv.csv").set_index("config")
    _check_close(errors, "Table 4 PC-KAN PV CV",
                 table4.loc["PC-KAN", "PV"], 6.44, tol=0.02)
    _check_close(errors, "Table 4 FC PV CV",
                 table4.loc["FC_ID", "PV"] if "FC_ID" in table4.index
                 else table4.loc["FC", "PV"], 6.61, tol=0.02)
    _check_close(errors, "Table 4 electricity PC-KAN CV",
                 table4.loc["PC-KAN", "electricity"], 7.6, tol=0.02)
    _check_close(errors, "Table 4 ETTm2 PC-KAN CV",
                 table4.loc["PC-KAN", "ETTm2"], 5.1566, tol=0.01)

    expected_t5 = {
        ("Joint LLM", "DKASC-212"): (0.1100, 0.0024),
        ("TPE", "DKASC-212"): (0.1120, 0.0074),
        ("TPE without augmentation", "DKASC-212"): (0.1470, 0.0077),
        ("DEHB", "DKASC-212"): (0.1218, 0.0101),
        ("HEBO", "DKASC-212"): (0.1341, 0.0095),
        ("Random", "DKASC-212"): (0.1323, 0.0145),
        ("Manual", "DKASC-212"): (0.2884, 0.1450),
        ("LLM without augmentation", "DKASC-212"): (0.1521, 0.0073),
        ("LLM without mechanism context", "DKASC-212"): (0.1137, 0.0050),
        ("LLM with separate stages", "DKASC-212"): (0.1161, 0.0060),
        ("Joint LLM", "DKASC-213"): (0.1588, 0.0016),
        ("TPE", "DKASC-213"): (0.1600, 0.0055),
        ("TPE without augmentation", "DKASC-213"): (0.1977, 0.0097),
        ("DEHB", "DKASC-213"): (0.1693, 0.0071),
        ("HEBO", "DKASC-213"): (0.1706, 0.0117),
        ("Random", "DKASC-213"): (0.1740, 0.0146),
        ("Manual", "DKASC-213"): (0.3037, 0.1338),
        ("LLM without augmentation", "DKASC-213"): (0.2187, 0.0073),
        ("LLM without mechanism context", "DKASC-213"): (0.1686, 0.0082),
        ("LLM with separate stages", "DKASC-213"): (0.1604, 0.0018),
    }
    table5 = pd.read_csv(TABLES / "table5_llm_validation.csv")
    for _, row in table5.iterrows():
        target = expected_t5[(row["variant"], row["site"])]
        _check_close(errors, f"Table 5 {row['variant']}/{row['site']} mean",
                     row["mean_validation_mse"], target[0])
        _check_close(errors, f"Table 5 {row['variant']}/{row['site']} std",
                     row["std_validation_mse"], target[1])

    table6 = pd.read_csv(TABLES / "table6_interaction_coefficients.csv")
    interaction = table6[table6["term"] == "LR x factor"].iloc[0]
    _check_close(errors, "Table 6 interaction coefficient",
                 interaction["coefficient"], -0.0488417412, tol=1e-6)
    _check_close(errors, "Table 6 interaction p-value",
                 interaction["p_value"], 0.0023244172, tol=1e-6)
    appendix = pd.read_csv(
        TABLES / "appendix_a1_coefficients_and_parameters.csv"
    )
    totals = appendix[
        appendix["quantity"] == "Total registered trainable parameters"
    ].set_index("config")
    for config, expected in {
        "FC": (72088, 72232, 122128),
        "SV-KAN": (72046, 72190, 122086),
        "PC-KAN": (72077, 72227, 124007),
        "ConvKAN": (76396, 77266, 355126),
    }.items():
        actual = tuple(int(totals.loc[config, c]) for c in
                       ["PV-6ch", "PV-7ch", "electricity"])
        if actual != expected:
            errors.append(f"Appendix A.1 totals {config}: {actual}")
    return errors


def _coverage_audit() -> list[str]:
    errors = []
    expected_figures = {
        "fig1_intro_channels.png", "fig1_intro_channels.pdf",
        "fig2_data_scale.png", "fig2_data_scale.pdf",
        "fig3_architecture.pdf", "fig4_workflow.pdf",
        "fig5_enhancement_families.pdf",
        "fig6_prediction_examples.png", "fig6_prediction_examples.pdf",
        "fig7_ablation.png", "fig7_ablation.pdf",
        "fig_llm_joint_search_r3.png",
        "fig_llm_joint_search_r3.pdf",
        "fig_llm_r3_spread_r3.png",
        "fig_llm_r3_spread_r3.pdf",
        "fig10_shap_beeswarm_frozen.png",
        "fig10_shap_beeswarm_frozen.pdf",
        "fig11_lr_factor_interaction.png",
        "fig11_lr_factor_interaction.pdf",
        "fig_llm_search_variance.png",
        "fig_llm_search_variance.pdf",
    }
    actual_figures = {
        path.name for path in FIGURES.iterdir() if path.is_file()
    }
    if actual_figures != expected_figures:
        errors.append(
            "figure set differs: "
            f"missing={sorted(expected_figures - actual_figures)}, "
            f"extra={sorted(actual_figures - expected_figures)}"
        )
    expected_tables = {
        "table1_pv_mse_mae.csv", "table2_pv_delta.csv",
        "table3_benchmark_mse_mae.csv", "table4_seed_cv.csv",
        "table5_llm_validation.csv",
        "table6_interaction_coefficients.csv",
        "appendix_a1_coefficients_and_parameters.csv",
        "appendix_a2_search_space.csv",
    }
    actual_tables = {
        path.name for path in TABLES.iterdir() if path.is_file()
    }
    if actual_tables != expected_tables:
        errors.append(
            "table set differs: "
            f"missing={sorted(expected_tables - actual_tables)}, "
            f"extra={sorted(actual_tables - expected_tables)}"
        )
    base = ROOT / "artifacts" / "frozen_results" / "coldstart_v2" / "compare_50_r3_random_init"
    trial_sources = {
        base / "paper_runs_46_49_50_212_213" / "final_five_methods" / "trials_all_runs.csv": 300,
        base / "paper_runs_46_49_50_212_213" / "final" / "trials_all_runs.csv": 240,
        base / "ablations_joint_separate_seeds46_49_50" / "final" / "trials_all_runs.csv": 240,
        base / "tpe_noaug_runs_46_49_50" / "trials_all_runs.csv": 60,
        base / "llm_search_variance_61_65_30ep" / "final" / "trials_all_runs.csv": 100,
    }
    for path, expected_rows in trial_sources.items():
        if not path.exists():
            errors.append(f"missing frozen trajectory: {path.name}")
        elif len(pd.read_csv(path)) != expected_rows:
            errors.append(f"unexpected trajectory size: {path}")
    return errors


def run_audit() -> dict[str, object]:
    source_findings = _source_audit()
    numeric_errors = _numeric_audit()
    coverage_errors = _coverage_audit()
    report = {
        "no_training_no_api_source_audit": "PASS" if not source_findings else "FAIL",
        "source_findings": source_findings,
        "paper_numeric_targets": "PASS" if not numeric_errors else "FAIL",
        "numeric_errors": numeric_errors,
        "figure_and_trajectory_coverage": "PASS" if not coverage_errors else "FAIL",
        "coverage_errors": coverage_errors,
        "llm_api_called": False,
        "training_performed": False,
        "model_fitting_performed": False,
    }
    (OUTPUTS / "reproduction_audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if source_findings or numeric_errors or coverage_errors:
        raise RuntimeError(json.dumps(report, indent=2, ensure_ascii=False))
    return report
