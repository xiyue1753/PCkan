"""Path registry for the self-contained reproduction copy."""
from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
FROZEN = ARTIFACTS / "frozen_results"
STATIC = ARTIFACTS / "static"

PAPER_10SEED = FROZEN / "raw_chronological_v2" / "paper_10seed_unified"
SPLIT_MANIFEST = (
    FROZEN / "raw_chronological_v2" / "split_manifest.csv"
)
COLDSTART = FROZEN / "coldstart_v2"
FIGURE2 = COLDSTART / "figure2"
COMPARE = COLDSTART / "compare_50_r3_random_init"

MAIN = COMPARE / "paper_runs_46_49_50_212_213"
MAIN_FINAL = MAIN / "final"
MAIN_FIVE = MAIN / "final_five_methods"
ABLATIONS = COMPARE / "ablations_joint_separate_seeds46_49_50" / "final"
TPE_NOAUG = COMPARE / "tpe_noaug_runs_46_49_50"
VARIANCE = COMPARE / "llm_search_variance_61_65_30ep" / "final"
INTERACTION = (
    COMPARE / "analysis" / "replacement_interaction_seeds46_49_50"
)
SHAP_REFERENCE = INTERACTION / "shap_biased_reference"

OUTPUTS = ROOT / "outputs"
FIGURES = OUTPUTS / "figures"
TABLES = OUTPUTS / "tables"
TRACEABILITY = ROOT / "traceability"

ELECTRICITY_STANDARD_SCALE = 554.4267023823821

PV_CONFIGS = ["FC", "KANConv_M5", "Shared", "Kernel"]
PV_LABELS = {
    "FC": "FC",
    "KANConv_M5": "PC-KAN",
    "Shared": "SV-KAN",
    "Kernel": "ConvKAN",
}

def ensure_output_dirs() -> None:
    for path in [
        FIGURES,
        TABLES,
        TRACEABILITY,
    ]:
        path.mkdir(parents=True, exist_ok=True)
