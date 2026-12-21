"""Regenerate PC-KAN figures, tables, and trajectory audits from frozen records.

This entry point is intentionally read-only with respect to all experimental
results. It never trains a neural model, runs an optimizer, contacts an LLM
API, or fits the SHAP surrogate.
"""
from __future__ import annotations

import argparse
import atexit
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# The execution sandbox may not own the user's default Matplotlib directory.
# Use a process-local cache and remove it on exit.
_MPL_CONFIG = tempfile.mkdtemp(prefix="pc_kan_replay_mpl_")
os.environ["MPLCONFIGDIR"] = _MPL_CONFIG
atexit.register(shutil.rmtree, _MPL_CONFIG, ignore_errors=True)

from reproduce.audit import run_audit
from reproduce.config import FIGURES, STATIC, ensure_output_dirs
from reproduce.plots import (
    fig1_intro_channels,
    fig12_variance,
    fig2_data_scale,
    fig7_ablation,
    fig8_fig9_legacy,
)
from reproduce.plots.replay_figures import (
    replay_all as replay_cached_figures,
)
from reproduce.tables import reproduce_all_tables
from reproduce.traceability import write_manifest, write_traceability


STATIC_OUTPUTS = {
    "fig3-eps-converted-to.pdf": "fig3_architecture.pdf",
    "fig4-eps-converted-to.pdf": "fig4_workflow.pdf",
    "fig_enh_family-eps-converted-to.pdf": "fig5_enhancement_families.pdf",
}


def copy_static_diagrams() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    for source_name, target_name in STATIC_OUTPUTS.items():
        shutil.copy2(STATIC / source_name, FIGURES / target_name)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--skip-audit", action="store_true",
        help="generate outputs without running target checks",
    )
    args = parser.parse_args()
    started = time.time()
    ensure_output_dirs()
    print("[1/6] tables")
    reproduce_all_tables()
    print("[2/6] frozen schematics")
    copy_static_diagrams()
    print("[3/6] original paper figure scripts")
    fig1_intro_channels.main()
    fig2_data_scale.main()
    fig7_ablation.main()
    fig8_fig9_legacy.main()
    fig12_variance.main()
    print("[4/6] cached prediction and analysis figures")
    replay_cached_figures()
    print("[5/6] traceability map")
    items = write_traceability()
    print(f"      linked {len(items)} reproduction items")
    print("[6/6] audit and manifest")
    report = None
    if not args.skip_audit:
        report = run_audit()
        print(
            "      source audit:",
            report["no_training_no_api_source_audit"],
        )
        print("      numeric targets:", report["paper_numeric_targets"])
        print("      coverage:", report["figure_and_trajectory_coverage"])
    manifest = write_manifest()
    print(
        f"Done in {time.time() - started:.1f}s; "
        f"{len(manifest['outputs'])} output files."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
