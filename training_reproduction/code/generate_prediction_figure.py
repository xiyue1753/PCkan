"""Regenerate Fig. 6 from a leakage-free, 10-seed median seed."""
import os
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
os.chdir(ROOT)

from config import CLEAN_RESULT_DIR, DEVICE, MODEL_DIR, SPLIT_RATIOS, TARGET_COL
from kanconv.kanconv_8site_design import SITES
from mode_code import CNN_LSTM_Head, Trainer, prepare_chronological_multistep_data
from utils import set_seed

SEED = 83
H = 24
SEQ = 24
OUT = CLEAN_RESULT_DIR / "paper_10seed_unified" / "paper_nonllm"
DAYS = ["2016-11-26", "2016-11-23", "2016-12-08"]


def tensors():
    site_file, features = SITES["11"]
    df = pd.read_csv(site_file, index_col=0, parse_dates=True)
    x_tr, y_tr, x_vl, y_vl, x_ts, y_ts, manifest = \
        prepare_chronological_multistep_data(
            df, feature_cols=features, target_col=TARGET_COL,
            seq_len=SEQ, max_horizon=H, ratios=SPLIT_RATIOS,
        )
    sx = MinMaxScaler((-1, 1)).fit(x_tr.reshape(-1, x_tr.shape[2]))
    sy = MinMaxScaler((-1, 1)).fit(y_tr.reshape(-1, 1))
    def scale_x(a):
        return torch.FloatTensor(
            sx.transform(a.reshape(-1, a.shape[-1])).reshape(a.shape)
        ).to(DEVICE)
    def scale_y(a):
        return torch.FloatTensor(
            sy.transform(a.reshape(-1, 1)).reshape(a.shape)
        ).to(DEVICE)
    test_start = manifest["row_bounds"][2][0]
    starts = np.arange(test_start, test_start + len(x_ts))
    stamps = np.stack([
        df.index[i + SEQ:i + SEQ + H].values for i in starts
    ])
    return (
        scale_x(x_tr), scale_y(y_tr), scale_x(x_vl), scale_y(y_vl),
        scale_x(x_ts), scale_y(y_ts), features, stamps, sy
    )


def train_prediction(kwargs, data):
    x_tr, y_tr, x_vl, y_vl, x_ts, _, features, _, sy = data
    set_seed(SEED)
    shutil.rmtree(MODEL_DIR, ignore_errors=True)
    model = CNN_LSTM_Head(
        in_features=len(features), horizon=H, head_type="FC",
        device=DEVICE, **kwargs,
    ).to(DEVICE)
    Trainer(model, lr=0.01, device=DEVICE).train(
        x_tr, y_tr, x_vl, y_vl, epochs=100, batch_size=4096, patience=30
    )
    model.eval()
    with torch.no_grad():
        pred = model(x_ts).cpu().numpy()
    return sy.inverse_transform(pred.reshape(-1, 1)).reshape(pred.shape)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = tensors()
    _, _, _, _, _, y_ts, _, stamps, sy = data
    true = sy.inverse_transform(y_ts.cpu().numpy().reshape(-1, 1)).reshape(y_ts.shape)
    fc = train_prediction({}, data)
    pckan = train_prediction(
        dict(use_kanconv=True, kan_gate_init=1.0), data
    )
    cache = OUT / "pred_DKASC11"
    cache.mkdir(exist_ok=True)
    np.save(cache / f"true_s{SEED}.npy", true)
    np.save(cache / f"pred_FC_s{SEED}.npy", fc)
    np.save(cache / f"pred_M5_s{SEED}.npy", pckan)
    np.save(cache / "stamps.npy", stamps)

    dt = pd.to_datetime(stamps[:, 0])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, day in zip(axes, DAYS):
        idx = np.where(dt.normalize() == pd.Timestamp(day))[0]
        if len(idx) == 0:
            raise ValueError(f"Requested day is not in test split: {day}")
        # Match the paper figure: plot the first forecast step from every
        # 15-minute forecast origin on that day (not the 24-step horizon of
        # a single origin).
        times = dt[idx]
        x = (times.hour + times.minute / 60.0).to_numpy()
        ax.plot(x, true[idx, 0], color="#222222", lw=2.0,
                label="Ground truth")
        ax.plot(x, fc[idx, 0], color="#0072B2", lw=1.4, label="FC")
        ax.plot(x, pckan[idx, 0], color="#D55E00", lw=1.4,
                label="PC-KAN")
        ax.set_title(day)
        ax.set_xlim(0, 24)
        ax.set_xticks(np.arange(0, 25, 4))
        ax.set_xlabel("Time of day (h)")
        ax.grid(alpha=0.3, lw=0.5)
    axes[0].set_ylabel("PV power")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="lower center", frameon=False)
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    path = OUT / "figs" / "kanconv_vis_DKASC11_paper_10seed_sample_seed83.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    print(path)


if __name__ == "__main__":
    main()
