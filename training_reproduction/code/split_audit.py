"""Generate and verify leakage-free chronological split manifests."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))

from config import CLEAN_RESULT_DIR, SPLIT_RATIOS, TARGET_COL  # noqa: E402
from mode_code import chronological_multistep_split  # noqa: E402


RAW7 = ["GHI", "DHI", "Temperature", "Humidity", "Wind_Speed", "WD_sin", "WD_cos"]
SITE6_HK = ["GHI", "Temperature", "Humidity", "Wind_Speed", "WD_sin", "WD_cos"]
SITE6_LD = ["GHI", "Temperature", "Wind_Speed", "WD_sin", "WD_cos", "Air_Pressure"]

PV_SITES = {
    "Zone_J1": ("hkust/hkust_Zone_J1.csv", SITE6_HK),
    "UG3": ("hkust/hkust_UG3.csv", SITE6_HK),
    "SQ2": ("hkust/hkust_SQ2.csv", SITE6_HK),
    "Zone_D": ("hkust/hkust_Zone_D.csv", SITE6_HK),
    "SQ1": ("hkust/hkust_SQ1.csv", SITE6_HK),
    "11": ("site11_2016_15min.csv", SITE6_LD),
    "56": ("site56_2016_15min.csv", RAW7),
    "67": ("site67_2016_15min.csv", RAW7),
    "73": ("site73_2016_15min.csv", RAW7),
    "79": ("site79_2016_15min.csv", RAW7),
    "212": ("site212_2016_15min.csv", RAW7),
    "213": ("site213_2016_15min.csv", RAW7),
}


def add_manifest(rows, dataset, site, data, target, seq_len, horizon, ratios,
                 features):
    _, _, _, _, _, _, manifest = chronological_multistep_split(
        data, target, seq_len, horizon, ratios=ratios
    )
    rows.append({
        "dataset": dataset,
        "site": site,
        "split_version": manifest["split_version"],
        "n_features": len(features),
        "features": json.dumps(features),
        "row_bounds": json.dumps(manifest["row_bounds"]),
        "window_counts": json.dumps(manifest["window_counts"]),
        "input_bounds": json.dumps(manifest["input_bounds"]),
        "target_bounds": json.dumps(manifest["target_bounds"]),
        "train_validation_overlap": manifest["target_overlap"]["train_validation"],
        "validation_test_overlap": manifest["target_overlap"]["validation_test"],
    })


def main():
    CLEAN_RESULT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for site, (rel_path, features) in PV_SITES.items():
        df = pd.read_csv(
            ROOT / "data" / rel_path, index_col=0, parse_dates=True
        )
        add_manifest(
            rows, "PV", site, df[features].values.astype("float32"),
            df[TARGET_COL].values.astype("float32"), 24, 24, SPLIT_RATIOS,
            features,
        )

    for dataset, rel_path in (
        ("ETTm2", "benchmarks/ETTm2.csv"),
        ("Electricity", "benchmarks/electricity.csv"),
    ):
        df = pd.read_csv(ROOT / "data" / rel_path)
        values = df.drop(columns=["date"], errors="ignore").values.astype("float32")
        add_manifest(
            rows, dataset, dataset, values, values[:, -1],
            96, 96, (0.7, 0.1, 0.2),
            df.drop(columns=["date"], errors="ignore").columns.tolist(),
        )

    out = pd.DataFrame(rows)
    if (out[["train_validation_overlap", "validation_test_overlap"]] != 0).any().any():
        raise AssertionError("Leakage-free split manifest contains overlap")
    path = CLEAN_RESULT_DIR / "split_manifest.csv"
    out.to_csv(path, index=False)
    print(out.to_string(index=False))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
