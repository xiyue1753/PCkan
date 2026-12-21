# PC-KAN public reproduction package

This repository provides the public reproducibility materials for the
PC-KAN paper. It contains two self-contained workflows:

- `reproduction_copy/` rebuilds all paper figures and tables from frozen
  results, recorded search trajectories, and cached predictions. It does not
  train models or call an LLM API.
- `training_reproduction/` contains the model, training, augmentation,
  search, aggregation, and plotting code together with the processed datasets
  required to reproduce the experiments from scratch.

Each directory includes its own `README.md` and `FILE_MANIFEST.md` describing
the workflow and the role of every file.

## Rebuild the paper exhibits from frozen inputs

This is the shortest route for checking the reported figures and tables. It
uses only NumPy, pandas, matplotlib, and SciPy.

```bash
cd reproduction_copy
python -m pip install -r requirements.txt
python run_reproduction.py
```

The run regenerates Figures 1-12, Tables 1-6, and Appendix Tables A1-A2 under
`reproduction_copy/outputs/`. A successful run ends with:

```text
source audit: PASS
numeric targets: PASS
coverage: PASS
```

The output manifest and numerical checks are written to
`reproduction_copy/outputs/reproduction_manifest.json` and
`reproduction_copy/outputs/reproduction_audit.json`. The mapping from each
paper item to its generator and frozen source is provided in
`reproduction_copy/traceability/REPRODUCTION_TRACEABILITY.md`.

## Run the training workflow

The processed datasets, full training code, and recorded final
configurations are under `training_reproduction/`. CUDA is recommended for
full training runs.

```bash
cd training_reproduction
python -m pip install -r requirements.txt
python retrain_recorded_configs.py
```

This entry point retrains the recorded LLM-side configurations without
calling an API and writes the results under `outputs/llm_retraining/`.
Commands for the non-LLM experiments, benchmarks, ablations, and analysis are
listed in `training_reproduction/README.md`.

## Data sources

The public source datasets are:

- HKUST photovoltaic data:
  <https://datadryad.org/dataset/doi:10.5061/dryad.m37pvmd99>
- DKASC photovoltaic data: <https://dkasolarcentre.com.au/>

Processed inputs used by the training workflow are stored under
`training_reproduction/data/`. Chronological split boundaries and overlap
checks are recorded in
`training_reproduction/data/raw_chronological_v2/split_manifest.csv`.
