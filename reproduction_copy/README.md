# PC-KAN paper reproduction

This directory reproduces the figures and tables shown in the paper from
frozen inputs. It does not train neural networks, call an LLM API, or refit
the boosted-tree models used for the auxiliary SHAP figure.

## Run

```bash
python run_reproduction.py
```

The script uses NumPy, pandas, matplotlib, and SciPy. A successful run ends
with:

```text
source audit: PASS
numeric targets: PASS
coverage: PASS
```

## Outputs

The generated exhibits cover Figures 1-12, Tables 1-6, and Appendix
Tables A1-A2:

- Figure 1: meteorological channels and PV power for HKUST Zone_J1.
- Figure 2: validation-MSE change across training-data fractions.
- Figures 3-5: architecture, workflow, and enhancement schematics.
- Figure 6: three cached prediction days for DKASC-11.
- Figure 7: replacement-style and removal-style ablations.
- Figures 8-9: joint-search trajectories and run-level dispersion.
- Figure 10: frozen SHAP beeswarm used as an auxiliary descriptive view.
- Figure 11: grouped validation MSE by learning-rate and replacement-factor
  tercile.
- Figure 12: trajectories from five independent LLM API runs.

Tables 1-4 report PV and benchmark metrics. Table 5 reports the joint-search
comparison and ablation results. Table 6 reports the interaction regression.
Tables A1 and A2 report parameter counts and search-space ranges.

## Frozen inputs

`artifacts/frozen_results/` contains the records required for the exhibits:
seed-level PV and benchmark results, cached prediction arrays, recorded search
trajectories, interaction-analysis tables, and the frozen SHAP figure. Outputs,
source hashes, and the numerical audit are written under `outputs/`.

## Traceability

`traceability/REPRODUCTION_TRACEABILITY.csv` maps every reproduction item to
its generator and frozen source. `outputs/reproduction_manifest.json` records
SHA256 hashes, and `outputs/reproduction_audit.json` records source, numerical,
coverage, and no-training/no-API checks.
