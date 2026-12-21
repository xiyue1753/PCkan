# training_reproduction file manifest

This file lists every leaf file in this directory and its role.

## Entry points and dependency files

- `README.md` - public instructions for from-scratch model training and recorded-configuration retraining.
- `requirements.txt` - Python packages required by the training and analysis code.
- `retrain_recorded_configs.py` - retrains recorded LLM-side configurations without calling an API.

## Core model and training code

- `code/config.py` - fixed seeds, split ratios, data paths, and API configuration.
- `code/mode_code.py` - `CNN_LSTM_Head`, spline calibration layers, training loop, and chronological data preparation.
- `code/utils.py` - seeding, metric, statistical-test, and plotting utilities.
- `code/split_audit.py` - regenerates and verifies chronological split manifests.
- `code/paper_nonllm_audit.py` - computes non-LLM result tables, relative changes, parameter totals, and summaries.
- `code/generate_prediction_figure.py` - trains the DKASC-11 seed-83 models and rebuilds Figure 6.
- `code/plot_figure2.py` - plots Figure 2 from the frozen or regenerated data-fraction summary.
- `code/kanconv_ablation_c10.py` - trains removal-style variants for the ten main PV sites.
- `code/kanconv/__init__.py` - package marker for the KAN convolution modules.
- `code/kanconv/kan_layers.py` - `SplineAct`, value-side `KANConv1d`, and kernel-side ConvKAN implementations.
- `code/kanconv/kanconv_4sig_hkust.py` - trains the main PV comparison on HKUST Zone_J1, UG3, SQ2, and Zone_D.
- `code/kanconv/kanconv_8site_design.py` - trains the main PV comparison on HKUST-SQ1 and five DKASC sites.
- `code/kanconv/kanconv_ablation_fig.py` - rebuilds Figure 7 from the trained replacement and removal results.
- `code/kanconv/kanconv_fig_intro_channels.py` - rebuilds Figure 1 from HKUST Zone_J1 channel data.
- `code/kanconv/kanconv_ltsf_electricity_supp.py` - trains the electricity benchmark models.
- `code/kanconv/kanconv_ltsf_ettm2.py` - trains the ETTm2 benchmark models.
- `code/requirements.txt` - dependency list used by the original experiment workspace.

## LLM-side training and analysis code

- `code/llm_project/aggregate_r3_random_init.py` - aggregates the three independent joint-search runs into run-level and trial-level tables.
- `code/llm_project/aggregate_tpe_noaug.py` - aggregates the TPE-without-augmentation reference runs.
- `code/llm_project/analyze_active_replacement_interaction.py` - fits the learning-rate by replacement-factor regression and builds Figure 11.
- `code/llm_project/analyze_shap_reference.py` - fits the five boosted-tree models and builds the auxiliary Figure 10 beeswarm.
- `code/llm_project/coldstart_compare_50.py` - trains and evaluates LLM, TPE, and Random joint-search runs.
- `code/llm_project/coldstart_extra_optimizers_50.py` - trains and evaluates DEHB and HEBO joint-search runs.
- `code/llm_project/figure2_50_75.py` - trains the cold-start data-fraction curves used by Figure 2.
- `code/llm_project/llm_agent.py` - frozen system-context construction, user-message history, request handling, and JSON response parsing.
- `code/llm_project/llm_augment.py` - replacement augmentation and the four enhancement operators.
- `code/llm_project/llm_baselines.py` - TPE and random-search baseline implementations.
- `code/llm_project/llm_runner.py` - fixed-budget PC-KAN training and five-seed validation evaluation for LLM-side trials.
- `code/llm_project/llm_search_space.py` - legal search-space bounds, configuration validation, and configuration hashing.
- `code/llm_project/plot_ch5_legacy_style.py` - rebuilds Figures 8 and 9 in the paper style.
- `code/llm_project/plot_llm_search_variance.py` - rebuilds Figure 12 from independent LLM runs.

## Recorded configuration files

- `configs/ablations.json` - final configurations for no-augmentation, no-context, and staged LLM ablations.
- `configs/llm_variance.json` - final configurations from five independent LLM runs on each cold-start site.
- `configs/main_comparison.json` - final configurations for LLM, TPE, Random, DEHB, and HEBO.
- `configs/tpe_noaug.json` - final configurations for TPE without augmentation.

## Processed input data

- `data/benchmarks/electricity.csv` - electricity load and time covariates for the long-term benchmark.
- `data/benchmarks/ETTm2.csv` - ETTm2 load and temperature series for the long-term benchmark.
- `data/hkust/hkust_SQ1.csv` - processed HKUST-SQ1 PV and weather data.
- `data/hkust/hkust_SQ2.csv` - processed HKUST-SQ2 PV and weather data.
- `data/hkust/hkust_UG3.csv` - processed HKUST-UG3 PV and weather data.
- `data/hkust/hkust_Zone_D.csv` - processed HKUST-Zone_D PV and weather data.
- `data/hkust/hkust_Zone_J1.csv` - processed HKUST-Zone_J1 PV and weather data.
- `data/raw_chronological_v2/split_manifest.csv` - raw chronological split boundaries, window counts, and overlap checks.
- `data/site11_2016_15min.csv` - processed DKASC-11 data.
- `data/site212_2016_15min.csv` - processed DKASC-212 cold-start data.
- `data/site213_2016_15min.csv` - processed DKASC-213 cold-start data.
- `data/site56_2016_15min.csv` - processed DKASC-56 data.
- `data/site67_2016_15min.csv` - processed DKASC-67 data.
- `data/site73_2016_15min.csv` - processed DKASC-73 data.
- `data/site79_2016_15min.csv` - processed DKASC-79 data.
