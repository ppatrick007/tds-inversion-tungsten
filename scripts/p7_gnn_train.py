#!/usr/bin/env python
"""Train + evaluate the GeoGNN surrogate of the DFT-calibrated H-binding oracle.

Runs three experiments on the real p7 dataset and prints/saves measured metrics:

  1. Leave-one-cluster-out generalisation
       train on the by-cluster train split, early-stop on val, report test MAE (eV).
  2. Size extrapolation (the headline result)
       train a fresh model on clusters with n<=20 only, evaluate MAE on the held-out n=21..40
       clusters; also report the worst single large-n band MAE over bins 21-25/26-30/31-35/36-40.
  3. Bottleneck ablation
       train a full-H-head variant (head reads the H-dim graph embedding, no 1-D bottleneck) and
       report its test MAE; compare to the 1-D-bottleneck test MAE (the accuracy cost of the
       1-D geometry bottleneck).

Artifacts: main model state_dict -> artifacts/p7_gnn_model.pt; all numbers -> artifacts/p7_gnn_metrics.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

# Make the repo root importable regardless of the caller's CWD.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from okmc_reverse.gnn import train as T  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "artifacts" / "p7_gnn_dataset.npz"
MODEL_OUT = ROOT / "artifacts" / "p7_gnn_model.pt"
METRICS_OUT = ROOT / "artifacts" / "p7_gnn_metrics.json"

HIDDEN = 64
N_LAYERS = 3
MAX_EPOCHS = 120
PATIENCE = 15
BATCH = 8192
LR = 3e-3
SEED = 0

LARGE_BANDS = [(21, 25), (26, 30), (31, 35), (36, 40)]


def _test_idx(ds: dict, sub_mask: np.ndarray | None = None) -> np.ndarray:
    """Flat example indices whose cluster split == test (optionally intersected with sub_mask)."""
    ex_split = ds["split"][ds["cluster_id"]]
    m = ex_split == 2
    if sub_mask is not None:
        m = m & np.asarray(sub_mask, dtype=bool)
    return np.flatnonzero(m)


def main():
    t0 = time.time()
    print(f"[load] {DATASET}")
    ds = T.load_dataset(str(DATASET))
    print(f"  n_clusters={ds['n_clusters']}  n_examples={ds['n_examples']}")
    split_counts = np.bincount(ds["split"], minlength=3)
    print(f"  cluster split train/val/test = {split_counts.tolist()}")

    ex_n = ds["n"]               # per-example cluster size n
    metrics: dict = {
        "config": {
            "hidden": HIDDEN, "n_layers": N_LAYERS, "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE, "batch_size": BATCH, "lr": LR, "seed": SEED,
        },
        "dataset": {
            "n_clusters": ds["n_clusters"], "n_examples": ds["n_examples"],
            "split_train_val_test": split_counts.tolist(),
        },
    }

    # ------------------------------------------------------------------ #
    # 1. leave-one-cluster-out generalisation (full train split)
    # ------------------------------------------------------------------ #
    print("\n[exp1] leave-one-cluster-out (train=all train clusters, early-stop on val)")
    all_mask = np.ones(ds["n_examples"], dtype=bool)
    model, hist = T.train_model(
        ds, all_mask, hidden=HIDDEN, n_layers=N_LAYERS, lr=LR,
        max_epochs=MAX_EPOCHS, patience=PATIENCE, batch_size=BATCH, seed=SEED, verbose=True,
    )
    loo_test_idx = _test_idx(ds)
    loo_mae = T.evaluate_mae(model, ds, loo_test_idx, batch_size=BATCH)
    print(f"  best_epoch={hist.best_epoch}  stopped_epoch={hist.stopped_epoch}  "
          f"best_val_mae={hist.best_val_mae:.5f} eV")
    print(f"  LOO Test MAE = {loo_mae:.5f} eV  (over {loo_test_idx.size} test examples)")
    metrics["leave_one_cluster_out"] = {
        "test_mae_eV": loo_mae,
        "best_val_mae_eV": hist.best_val_mae,
        "best_epoch": hist.best_epoch,
        "stopped_epoch": hist.stopped_epoch,
        "n_test_examples": int(loo_test_idx.size),
    }

    # save the main model
    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), str(MODEL_OUT))
    print(f"  saved main model -> {MODEL_OUT}")

    # ------------------------------------------------------------------ #
    # 2. size extrapolation: train n<=20, test n=21..40
    # ------------------------------------------------------------------ #
    print("\n[exp2] size extrapolation (train n<=20, evaluate n=21..40)")
    small_mask = ex_n <= 20
    extrap_model, extrap_hist = T.train_model(
        ds, small_mask, hidden=HIDDEN, n_layers=N_LAYERS, lr=LR,
        max_epochs=MAX_EPOCHS, patience=PATIENCE, batch_size=BATCH, seed=SEED, verbose=True,
    )
    # held-out large clusters: n in 21..40 (regardless of train/val/test split — none were trained)
    large_mask = (ex_n >= 21) & (ex_n <= 40)
    large_idx = np.flatnonzero(large_mask)
    extrap_mae = T.evaluate_mae(extrap_model, ds, large_idx, batch_size=BATCH)
    print(f"  best_epoch={extrap_hist.best_epoch}  best_val_mae={extrap_hist.best_val_mae:.5f} eV")
    print(f"  Extrap MAE (n=21..40) = {extrap_mae:.5f} eV  (over {large_idx.size} examples)")

    band_maes = {}
    worst_band = -1.0
    for lo, hi in LARGE_BANDS:
        band_idx = np.flatnonzero((ex_n >= lo) & (ex_n <= hi))
        bmae = T.evaluate_mae(extrap_model, ds, band_idx, batch_size=BATCH)
        band_maes[f"{lo}-{hi}"] = {"mae_eV": bmae, "n_examples": int(band_idx.size)}
        worst_band = max(worst_band, bmae)
        print(f"    band {lo:2d}-{hi:2d}: MAE = {bmae:.5f} eV  (n_ex={band_idx.size})")
    print(f"  Worst large-n band MAE = {worst_band:.5f} eV")
    metrics["size_extrapolation"] = {
        "train_n_max": 20,
        "extrap_mae_eV": extrap_mae,
        "worst_large_n_band_mae_eV": worst_band,
        "bands": band_maes,
        "best_val_mae_eV": extrap_hist.best_val_mae,
        "best_epoch": extrap_hist.best_epoch,
        "n_extrap_examples": int(large_idx.size),
    }

    # ------------------------------------------------------------------ #
    # 3. bottleneck ablation: full-H head vs 1-D bottleneck (same test split)
    # ------------------------------------------------------------------ #
    print("\n[exp3] bottleneck ablation (full-H head vs 1-D bottleneck)")
    full_model, full_hist = T.train_model(
        ds, all_mask, full_h=True, hidden=HIDDEN, n_layers=N_LAYERS, lr=LR,
        max_epochs=MAX_EPOCHS, patience=PATIENCE, batch_size=BATCH, seed=SEED, verbose=True,
    )
    full_mae = T.evaluate_mae(full_model, ds, loo_test_idx, batch_size=BATCH)
    print(f"  full-H test MAE   = {full_mae:.5f} eV")
    print(f"  1-D bottleneck    = {loo_mae:.5f} eV (from exp1)")
    print(f"  bottleneck cost   = {loo_mae - full_mae:+.5f} eV")
    metrics["bottleneck_ablation"] = {
        "bottleneck_1d_test_mae_eV": loo_mae,
        "full_h_test_mae_eV": full_mae,
        "bottleneck_cost_eV": loo_mae - full_mae,
        "full_h_best_val_mae_eV": full_hist.best_val_mae,
        "full_h_best_epoch": full_hist.best_epoch,
    }

    metrics["wall_time_s"] = time.time() - t0

    METRICS_OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(METRICS_OUT, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n[save] metrics -> {METRICS_OUT}")

    # ------------------------------------------------------------------ #
    # final summary (every metric)
    # ------------------------------------------------------------------ #
    print("\n=================== summary ===================")
    print(f"LOO test MAE           : {loo_mae:.5f} eV   (gate <=0.03)")
    print(f"Extrap MAE (n21-40)    : {extrap_mae:.5f} eV   (gate <=0.05)")
    print(f"Worst large-n band MAE : {worst_band:.5f} eV")
    for k, v in band_maes.items():
        print(f"    band {k:>5s}: {v['mae_eV']:.5f} eV")
    print(f"1-D bottleneck test MAE: {loo_mae:.5f} eV")
    print(f"Full-H head test MAE   : {full_mae:.5f} eV")
    print(f"Bottleneck cost        : {loo_mae - full_mae:+.5f} eV")
    print(f"Wall time              : {metrics['wall_time_s']:.1f} s")
    print("===============================================")


if __name__ == "__main__":
    main()
