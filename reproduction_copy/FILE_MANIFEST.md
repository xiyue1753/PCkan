# reproduction_copy file manifest

This file lists every leaf file in this directory and its role.

## Entry points and dependencies

- `README.md` - public instructions for the frozen-input reproduction workflow.
- `requirements.txt` - Python dependencies used by the replay scripts.
- `run_reproduction.py` - one-command pipeline that rebuilds all tables, figures, hashes, and audits.

## Replay code

- `reproduce/__init__.py` - package marker for the replay module.
- `reproduce/audit.py` - checks source separation, paper values, figure coverage, and the no-training/no-API rule.
- `reproduce/config.py` - central path and label definitions for frozen inputs and outputs.
- `reproduce/tables.py` - rebuilds Tables 1-6 and Appendix Tables A1-A2 from frozen records.
- `reproduce/traceability.py` - maps reproduction items to generators and frozen sources and writes SHA256 records.
- `reproduce/plots/__init__.py` - package marker for plotting modules.
- `reproduce/plots/fig1_intro_channels.py` - rebuilds Figure 1, the meteorological-channel scatter plots.
- `reproduce/plots/fig2_data_scale.py` - rebuilds Figure 2 from the frozen data-fraction summary.
- `reproduce/plots/fig7_ablation.py` - rebuilds Figure 7, replacement-style and removal-style ablations.
- `reproduce/plots/fig8_fig9_legacy.py` - rebuilds Figures 8 and 9 from recorded search trajectories and run summaries.
- `reproduce/plots/fig12_variance.py` - rebuilds Figure 12 from five recorded independent LLM runs.
- `reproduce/plots/replay_figures.py` - copies static schematics and replays cached prediction and SHAP figures.

## Frozen inputs: joint-search trajectories

- `artifacts/frozen_results/coldstart_v2/compare_50_r3_random_init/ablations_joint_separate_seeds46_49_50/final/run_level.csv` - run-level validation results for no-augmentation, no-context, and staged ablation variants.
- `artifacts/frozen_results/coldstart_v2/compare_50_r3_random_init/ablations_joint_separate_seeds46_49_50/final/trials_all_runs.csv` - every recorded trial configuration and validation objective for those ablations.
- `artifacts/frozen_results/coldstart_v2/compare_50_r3_random_init/analysis/replacement_interaction_seeds46_49_50/interaction_summary.json` - fitted interaction summary, cluster count, confidence intervals, p-values, and conditional slopes.
- `artifacts/frozen_results/coldstart_v2/compare_50_r3_random_init/analysis/replacement_interaction_seeds46_49_50/lr_factor_bins.csv` - grouped mean validation MSE used by Figure 11.
- `artifacts/frozen_results/coldstart_v2/compare_50_r3_random_init/analysis/replacement_interaction_seeds46_49_50/model_coefficients.csv` - regression coefficients used by Table 6.
- `artifacts/frozen_results/coldstart_v2/compare_50_r3_random_init/analysis/replacement_interaction_seeds46_49_50/shap_biased_reference/fig_shap_importance_figure10_style.pdf` - frozen vector SHAP beeswarm for Figure 10.
- `artifacts/frozen_results/coldstart_v2/compare_50_r3_random_init/analysis/replacement_interaction_seeds46_49_50/shap_biased_reference/fig_shap_importance_figure10_style.png` - raster preview of the frozen Figure 10 beeswarm.
- `artifacts/frozen_results/coldstart_v2/compare_50_r3_random_init/llm_search_variance_61_65_30ep/final/trials_all_runs.csv` - ten-trial histories from five independent LLM runs on each site, used by Figure 12.
- `artifacts/frozen_results/coldstart_v2/compare_50_r3_random_init/paper_runs_46_49_50_212_213/final_five_methods/run_level.csv` - run-level validation results for LLM, TPE, Random, DEHB, and HEBO.
- `artifacts/frozen_results/coldstart_v2/compare_50_r3_random_init/paper_runs_46_49_50_212_213/final_five_methods/trials_all_runs.csv` - trial histories for the five main joint-search methods, used by Figures 8 and 9.
- `artifacts/frozen_results/coldstart_v2/compare_50_r3_random_init/paper_runs_46_49_50_212_213/final/run_level.csv` - run-level results including the auxiliary Manual baseline.
- `artifacts/frozen_results/coldstart_v2/compare_50_r3_random_init/paper_runs_46_49_50_212_213/final/trials_all_runs.csv` - trial histories including Manual tuning.
- `artifacts/frozen_results/coldstart_v2/compare_50_r3_random_init/tpe_noaug_runs_46_49_50/run_level.csv` - run-level validation results for TPE without augmentation.
- `artifacts/frozen_results/coldstart_v2/compare_50_r3_random_init/tpe_noaug_runs_46_49_50/trials_all_runs.csv` - trial histories for the TPE-without-augmentation reference.

## Frozen inputs: PV, benchmarks, interaction, and examples

- `artifacts/frozen_results/coldstart_v2/figure2/site212/summary.csv` - aggregate values that define the two curves in Figure 2.
- `artifacts/frozen_results/hkust/hkust_Zone_J1.csv` - channel-level data used by the Figure 1 scatter plots.
- `artifacts/frozen_results/raw_chronological_v2/paper_10seed_unified/ablation.csv` - seed-level ablation results for Figure 7 and related tables.
- `artifacts/frozen_results/raw_chronological_v2/paper_10seed_unified/electricity.csv` - seed-level electricity benchmark results.
- `artifacts/frozen_results/raw_chronological_v2/paper_10seed_unified/ettm2.csv` - seed-level ETTm2 benchmark results.
- `artifacts/frozen_results/raw_chronological_v2/paper_10seed_unified/main.csv` - seed-level results for FC, PC-KAN, SV-KAN, ConvKAN, and ablations across ten PV sites.
- `artifacts/frozen_results/raw_chronological_v2/paper_10seed_unified/paper_nonllm/parameter_counts.csv` - measured coefficient and registered parameter totals for Appendix Table A1.
- `artifacts/frozen_results/raw_chronological_v2/paper_10seed_unified/paper_nonllm/pred_DKASC11/pred_FC_s83.npy` - cached FC predictions for the three Figure 6 days.
- `artifacts/frozen_results/raw_chronological_v2/paper_10seed_unified/paper_nonllm/pred_DKASC11/pred_M5_s83.npy` - cached PC-KAN predictions for the three Figure 6 days.
- `artifacts/frozen_results/raw_chronological_v2/paper_10seed_unified/paper_nonllm/pred_DKASC11/stamps.npy` - timestamps for the cached Figure 6 predictions.
- `artifacts/frozen_results/raw_chronological_v2/paper_10seed_unified/paper_nonllm/pred_DKASC11/true_s83.npy` - observed power values for the cached Figure 6 predictions.
- `artifacts/frozen_results/raw_chronological_v2/split_manifest.csv` - chronological split boundaries and zero-overlap checks for all sites.
- `artifacts/static/fig_enh_family-eps-converted-to.pdf` - frozen enhancement-family schematic used for Figure 5.
- `artifacts/static/fig3-eps-converted-to.pdf` - frozen PC-KAN architecture schematic used for Figure 3.
- `artifacts/static/fig4-eps-converted-to.pdf` - frozen joint-tuning workflow schematic used for Figure 4.

## Generated figures

- `outputs/figures/fig_llm_joint_search_r3.pdf` - vector Figure 8.
- `outputs/figures/fig_llm_joint_search_r3.png` - raster preview of Figure 8.
- `outputs/figures/fig_llm_r3_spread_r3.pdf` - vector Figure 9.
- `outputs/figures/fig_llm_r3_spread_r3.png` - raster preview of Figure 9.
- `outputs/figures/fig_llm_search_variance.pdf` - vector Figure 12.
- `outputs/figures/fig_llm_search_variance.png` - raster preview of Figure 12.
- `outputs/figures/fig1_intro_channels.pdf` - vector Figure 1.
- `outputs/figures/fig1_intro_channels.png` - raster preview of Figure 1.
- `outputs/figures/fig10_shap_beeswarm_frozen.pdf` - vector Figure 10.
- `outputs/figures/fig10_shap_beeswarm_frozen.png` - raster preview of Figure 10.
- `outputs/figures/fig11_lr_factor_interaction.pdf` - vector Figure 11.
- `outputs/figures/fig11_lr_factor_interaction.png` - raster preview of Figure 11.
- `outputs/figures/fig2_data_scale.pdf` - vector Figure 2.
- `outputs/figures/fig2_data_scale.png` - raster preview of Figure 2.
- `outputs/figures/fig3_architecture.pdf` - copied Figure 3 schematic.
- `outputs/figures/fig4_workflow.pdf` - copied Figure 4 schematic.
- `outputs/figures/fig5_enhancement_families.pdf` - copied Figure 5 schematic.
- `outputs/figures/fig6_prediction_examples.pdf` - vector Figure 6.
- `outputs/figures/fig6_prediction_examples.png` - raster preview of Figure 6.
- `outputs/figures/fig7_ablation.pdf` - vector Figure 7.
- `outputs/figures/fig7_ablation.png` - raster preview of Figure 7.

## Generated tables and audit records

- `outputs/reproduction_audit.json` - machine-readable PASS/FAIL summary and no-training/no-API assertions.
- `outputs/reproduction_manifest.json` - SHA256 manifest of every frozen input and generated output.
- `outputs/tables/appendix_a1_coefficients_and_parameters.csv` - Appendix Table A1 data.
- `outputs/tables/appendix_a2_search_space.csv` - Appendix Table A2 data.
- `outputs/tables/table1_pv_mse_mae.csv` - Table 1 data.
- `outputs/tables/table2_pv_delta.csv` - Table 2 data.
- `outputs/tables/table3_benchmark_mse_mae.csv` - Table 3 data.
- `outputs/tables/table4_seed_cv.csv` - Table 4 data.
- `outputs/tables/table5_llm_validation.csv` - Table 5 data.
- `outputs/tables/table6_interaction_coefficients.csv` - Table 6 data.

## Traceability

- `traceability/REPRODUCTION_TRACEABILITY.csv` - machine-readable map from each reproduction item to its generator and frozen source.
- `traceability/REPRODUCTION_TRACEABILITY.md` - human-readable version of the same map.
