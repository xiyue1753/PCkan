# PC-KAN training reproduction

This directory contains the code and processed inputs required to train
PC-KAN from scratch and rebuild the paper exhibits.

## Environment

Install the dependencies in `requirements.txt`. CUDA is recommended for the
full training runs. Run all commands from this directory.

## Non-LLM training

The main PV comparison trains four configurations at ten sites:

```bash
python code/kanconv/kanconv_4sig_hkust.py
python code/kanconv/kanconv_8site_design.py
```

The removal-style ablation trains the variants reported in Figure 7:

```bash
python code/kanconv_ablation_c10.py
```

The long-term forecasting benchmarks are trained with:

```bash
python code/kanconv/kanconv_ltsf_ettm2.py
python code/kanconv/kanconv_ltsf_electricity_supp.py
```

Build the paper tables, ablation figure, and seed-level coefficient of
variation summary from the resulting seed-level records:

```bash
python code/paper_nonllm_audit.py
python code/kanconv/kanconv_ablation_fig.py
```

Training outputs are written under
`data/raw_chronological_v2/paper_10seed_unified/`.

Additional paper figures are produced by:

```bash
python code/kanconv/kanconv_fig_intro_channels.py
python code/generate_prediction_figure.py
python code/llm_project/figure2_50_75.py --site 212 --scales 0.25 0.5 0.6 0.75 1.0
```

## LLM-side model retraining

The search trajectories are recorded in `../reproduction_copy/artifacts/`.
The JSON files in `configs/` contain the final configurations from each
recorded run.

Retrain all recorded configurations on both cold-start sites without calling
an API:

```bash
python retrain_recorded_configs.py
```

The script uses the five evaluation seeds from the paper, a 50% chronological
training prefix, 30 epochs, batch size 2,048, and 60 optimizer updates. It
writes per-seed and run-level validation results under
`outputs/llm_retraining/`.

The same entry point accepts one suite at a time:

```bash
python retrain_recorded_configs.py --suite main_comparison
python retrain_recorded_configs.py --suite ablations
python retrain_recorded_configs.py --suite tpe_noaug
python retrain_recorded_configs.py --suite llm_variance
```

Use `--limit 1` for a single-configuration smoke test.

## Notes

- The fixed seeds and split ratios are defined in `code/config.py`.
- ConvKAN is adapted to one-dimensional time series as described in the
  paper.
- Exact values can vary slightly with GPU and library versions.
- Fresh LLM API search is not required for strict reproduction. The recorded
  search trajectories determine which configurations are retrained.
