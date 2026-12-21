"""Emit paper-only reproduction traceability and checksums."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from .config import OUTPUTS, ROOT, TRACEABILITY


@dataclass(frozen=True)
class ReproductionItem:
    reproduction_id: str
    paper_trace_ids: str
    paper_item: str
    output: str
    generator: str
    frozen_source: str
    replay_mode: str
    note: str


ITEMS = [
    ReproductionItem(
        "REP-01", "Figure 1", "Figure 1 input-channel relationships",
        "outputs/figures/fig1_intro_channels.png",
        "reproduce/plots/fig1_intro_channels.py",
        "artifacts/frozen_results/hkust/hkust_Zone_J1.csv",
        "recomputed from frozen raw channel table",
        "Six normalized meteorological channels versus normalized PV power.",
    ),
    ReproductionItem(
        "REP-02", "R1", "Figure 2 data-scale curves",
        "outputs/figures/fig2_data_scale.png",
        "reproduce/plots/fig2_data_scale.py",
        "artifacts/frozen_results/coldstart_v2/figure2/site212/summary.csv",
        "recomputed plot from frozen summary",
        "No optimizer run; both curves come from the saved DKASC-212 summary.",
    ),
    ReproductionItem(
        "REP-03", "R2", "Table 1 PV model comparison",
        "outputs/tables/table1_pv_mse_mae.csv",
        "reproduce/tables.py",
        "artifacts/frozen_results/raw_chronological_v2/paper_10seed_unified/main.csv",
        "recomputed from seed rows",
        "MSE mean/std and MAE over ten seeds for all ten sites and four models.",
    ),
    ReproductionItem(
        "REP-04", "R3", "Table 2 per-site relative change",
        "outputs/tables/table2_pv_delta.csv",
        "reproduce/tables.py",
        "artifacts/frozen_results/raw_chronological_v2/paper_10seed_unified/main.csv",
        "recomputed from seed rows",
        "Relative change of seed-averaged site MSE versus FC.",
    ),
    ReproductionItem(
        "REP-05", "R4", "Figure 6 three-day prediction examples",
        "outputs/figures/fig6_prediction_examples.png",
        "reproduce/plots/replay_figures.py::replay_fig6_prediction",
        "artifacts/frozen_results/raw_chronological_v2/paper_10seed_unified/paper_nonllm/pred_DKASC11",
        "replayed from cached predictions",
        "Only the paper's three cached days are plotted; no model forward pass or training.",
    ),
    ReproductionItem(
        "REP-06", "R5, R6", "Figure 7 PC-KAN ablations",
        "outputs/figures/fig7_ablation.png",
        "reproduce/plots/fig7_ablation.py",
        "artifacts/frozen_results/raw_chronological_v2/paper_10seed_unified/main.csv; artifacts/frozen_results/raw_chronological_v2/paper_10seed_unified/ablation.csv",
        "recomputed from seed rows",
        "Replacement-style and removal-style bars.",
    ),
    ReproductionItem(
        "REP-07", "R7, R8, R9", "Table 3 benchmark MSE, MAE and paired tests",
        "outputs/tables/table3_benchmark_mse_mae.csv",
        "reproduce/tables.py",
        "artifacts/frozen_results/raw_chronological_v2/paper_10seed_unified/ettm2.csv; artifacts/frozen_results/raw_chronological_v2/paper_10seed_unified/electricity.csv",
        "recomputed from seed rows",
        "Electricity is converted to the paper's standardized scale using the frozen training scaler.",
    ),
    ReproductionItem(
        "REP-08", "R10, R11", "Table 4 seed-level CV",
        "outputs/tables/table4_seed_cv.csv",
        "reproduce/tables.py",
        "artifacts/frozen_results/raw_chronological_v2/paper_10seed_unified/main.csv; artifacts/frozen_results/raw_chronological_v2/paper_10seed_unified/ettm2.csv; artifacts/frozen_results/raw_chronological_v2/paper_10seed_unified/electricity.csv",
        "recomputed from seed rows",
        "PV CV is the equal-weight mean of ten per-site CVs.",
    ),
    ReproductionItem(
        "REP-09", "R18", "Figures 8 and 9 joint-search overview",
        "outputs/figures/fig_llm_joint_search_r3.png",
        "reproduce/plots/fig8_fig9_legacy.py",
        "artifacts/frozen_results/coldstart_v2/compare_50_r3_random_init/paper_runs_46_49_50_212_213/final_five_methods/trials_all_runs.csv; artifacts/frozen_results/coldstart_v2/compare_50_r3_random_init/paper_runs_46_49_50_212_213/final_five_methods/run_level.csv",
        "replayed from frozen trajectories",
        "Cumulative minima and R=3 spread are reconstructed without optimizer or API calls.",
    ),
    ReproductionItem(
        "REP-10", "R13, R14, R19, R21", "Table 5 joint-search and ablation comparison",
        "outputs/tables/table5_llm_validation.csv",
        "reproduce/tables.py",
        "artifacts/frozen_results/coldstart_v2/compare_50_r3_random_init",
        "recomputed from frozen run-level records",
        "Main methods, Manual, TPE without augmentation, and LLM ablations.",
    ),
    ReproductionItem(
        "REP-11", "R16", "Table 6 interaction regression",
        "outputs/tables/table6_interaction_coefficients.csv",
        "reproduce/tables.py",
        "artifacts/frozen_results/coldstart_v2/compare_50_r3_random_init/analysis/replacement_interaction_seeds46_49_50",
        "replayed from frozen regression outputs",
        "Coefficients, CIs and slopes are read from saved analysis results.",
    ),
    ReproductionItem(
        "REP-12", "R16", "Figure 11 learning-rate by factor grouped bars",
        "outputs/figures/fig11_lr_factor_interaction.png",
        "reproduce/plots/replay_figures.py::replay_interaction_figures",
        "artifacts/frozen_results/coldstart_v2/compare_50_r3_random_init/analysis/replacement_interaction_seeds46_49_50/lr_factor_bins.csv",
        "recomputed plot from frozen bin table",
        "Only the paper figure is produced.",
    ),
    ReproductionItem(
        "REP-13", "R17", "Figure 10 SHAP auxiliary reference",
        "outputs/figures/fig10_shap_beeswarm_frozen.png",
        "reproduce/plots/replay_figures.py::replay_shap_reference",
        "artifacts/frozen_results/coldstart_v2/compare_50_r3_random_init/analysis/replacement_interaction_seeds46_49_50/shap_biased_reference/fig_shap_importance_figure10_style.png",
        "frozen artifact replay",
        "Per-sample SHAP values were not saved, so the copy never refits boosted trees.",
    ),
    ReproductionItem(
        "REP-14", "R15, R20", "Figure 12 independent LLM run variability",
        "outputs/figures/fig_llm_search_variance.png",
        "reproduce/plots/fig12_variance.py",
        "artifacts/frozen_results/coldstart_v2/compare_50_r3_random_init/llm_search_variance_61_65_30ep/final/trials_all_runs.csv",
        "replayed from frozen trajectories",
        "Five stored independent API trajectories are read; no API is called.",
    ),
    ReproductionItem(
        "REP-15", "R12, R23", "Appendix A.1 coefficients and registered parameter totals",
        "outputs/tables/appendix_a1_coefficients_and_parameters.csv",
        "reproduce/tables.py",
        "artifacts/frozen_results/raw_chronological_v2/paper_10seed_unified/paper_nonllm/parameter_counts.csv",
        "replayed from frozen model contract and measured totals",
        "Contains both B-spline coefficient counts and all registered trainable totals.",
    ),
    ReproductionItem(
        "REP-16", "R24, R26", "Appendix A.2 search-space ranges",
        "outputs/tables/appendix_a2_search_space.csv",
        "reproduce/tables.py",
        "reproduce/tables.py",
        "replayed from the declared search-space contract",
        "The search-space ranges used in the paper tables.",
    ),
    ReproductionItem(
        "REP-17", "Figures 3-5", "Static architecture, workflow and enhancement schematics",
        "outputs/figures/fig3_architecture.pdf",
        "run_reproduction.py::copy_static_diagrams",
        "artifacts/static/fig3-eps-converted-to.pdf; artifacts/static/fig4-eps-converted-to.pdf; artifacts/static/fig_enh_family-eps-converted-to.pdf",
        "static artifact copy",
        "Also copied as fig4_workflow.pdf and fig5_enhancement_families.pdf.",
    ),
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rel(path: Path) -> str:
    return str(path.relative_to(ROOT)).replace("\\", "/")


def write_traceability() -> list[dict[str, str]]:
    TRACEABILITY.mkdir(parents=True, exist_ok=True)
    rows = []
    errors = []
    for item in ITEMS:
        output_path = ROOT / item.output
        if not output_path.exists():
            errors.append(f"missing output: {item.output}")
        for source in item.frozen_source.split("; "):
            if not (ROOT / source).exists():
                errors.append(f"{item.reproduction_id} missing source: {source}")
        rows.append({**asdict(item), "output_exists": output_path.exists()})
    if errors:
        raise RuntimeError("; ".join(errors))
    frame = pd.DataFrame(rows)
    frame.to_csv(TRACEABILITY / "REPRODUCTION_TRACEABILITY.csv", index=False)
    lines = [
        "# Paper-only reproduction traceability",
        "",
        "All paths are relative to `PC-KAN_experiment/reproduction_copy`.",
        "",
        "| Reproduction ID | Paper trace | Paper item | Output | Generator | Frozen source | Mode | Note |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for item in ITEMS:
        lines.append(
            "| " + " | ".join([
                item.reproduction_id,
                item.paper_trace_ids,
                item.paper_item,
                f"`{item.output}`",
                f"`{item.generator}`",
                f"`{item.frozen_source}`",
                item.replay_mode,
                item.note,
            ]) + " |"
        )
    lines += [
        "",
        "The copy contains only exhibits shown in the manuscript. It does not "
        "train neural networks, execute search trials, call an LLM API, or refit "
        "the SHAP surrogate. Saved optimizer trajectories are read directly by "
        "the Figure 8, 9 and 12 generators.",
    ]
    (TRACEABILITY / "REPRODUCTION_TRACEABILITY.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    return rows


def write_manifest() -> dict[str, object]:
    artifact_files = sorted(
        path for path in (ROOT / "artifacts").rglob("*") if path.is_file()
    )
    output_files = sorted(
        path for path in OUTPUTS.rglob("*")
        if path.is_file() and path.name != "reproduction_manifest.json"
    )
    manifest = {
        "root": str(ROOT),
        "training_performed": False,
        "api_called": False,
        "model_fitting_performed": False,
        "artifacts": [
            {"path": _rel(path), "bytes": path.stat().st_size, "sha256": sha256(path)}
            for path in artifact_files
        ],
        "outputs": [
            {"path": _rel(path), "bytes": path.stat().st_size, "sha256": sha256(path)}
            for path in output_files
        ],
    }
    (OUTPUTS / "reproduction_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest
