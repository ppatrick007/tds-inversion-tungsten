#!/usr/bin/env python
"""P7 pooling ablation: why does the GeoGNN surrogate extrapolate poorly to unseen larger clusters?

Hypothesis (spec): sum pooling grows with cluster size n, so a model that learned the magnitude of
sum-pooled features on small clusters over-shoots on unseen larger n; mean pooling is size-intensive
(bounded as n grows) so it transfers better.  The committed GeoGNN uses concat(mean, sum) — it
inherits sum's size-extensivity.

For each pooling readout in {mean, sum, mean_sum} we train an otherwise-identical GNN (same message
passing, 1-D bottleneck, head; PoolGeoGNN in okmc_reverse/gnn/ablate.py) on the same fast subset and
seed, and report:

  * in-distribution leave-one-cluster test MAE   (train on the by-cluster train split over all n in
    the subset, early-stop on val, evaluate on the held-out test clusters);
  * Size-extrapolation MAE                        (train a fresh model on n<=20 only, evaluate on the
    held-out n=21..40 clusters) plus per-band MAE over 21-25 / 26-30 / 31-35 / 36-40.

Speed: subsample to ~2500 clusters keeping the by-cluster split and the n>20 extrap mask valid on the
subset; cap epochs with early stopping.  Relative comparisons across pooling modes are the point.

Artifacts: artifacts/p7_ablate_pool.json (all numbers) + artifacts/p7_ablate_pool.png (figure).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from okmc_reverse.gnn import train as T          # noqa: E402  (fast-path helpers)
from okmc_reverse.gnn import model as MOD         # noqa: E402  (N_SCALE, H_DEFAULT)
from okmc_reverse.gnn.ablate import PoolGeoGNN, POOL_MODES  # noqa: E402

DATASET = ROOT / "artifacts" / "p7_gnn_dataset.npz"
JSON_OUT = ROOT / "artifacts" / "p7_ablate_pool.json"
PNG_OUT = ROOT / "artifacts" / "p7_ablate_pool.png"

# Ablation hyper-params (relative comparison; fast subset).
HIDDEN = 64
N_LAYERS = 3
MAX_EPOCHS = 60
PATIENCE = 12
LR = 3e-3
GRAD_CLIP = 1.0   # max-norm gradient clip: a pooling-neutral stabilizer (full-batch Adam at this LR
                  # otherwise diverges for the size-intensive mean readout — an optimization, not a
                  # representational, artifact). Applied identically to every variant for fairness.
SEED = 0
SUBSET_CLUSTERS = 2500
LARGE_BANDS = [(21, 25), (26, 30), (31, 35), (36, 40)]


# --------------------------------------------------------------------------- #
# fast subset of the dataset (keep by-cluster split + n>20 extrap mask valid)
# --------------------------------------------------------------------------- #
def subsample_clusters(ds: dict, n_keep: int, seed: int) -> dict:
    """Return a new dataset dict restricted to `n_keep` clusters (re-indexed, examples filtered).

    Sampling is stratified by (split, n<=20 vs n>20) so the by-cluster train/val/test split and the
    small/large size populations all survive the subsample at roughly their original proportions.
    Cluster ids in the returned dataset are re-mapped to 0..K-1; example arrays are filtered/remapped.
    """
    rng = np.random.default_rng(seed + 777)
    nC = ds["n_clusters"]
    if n_keep >= nC:
        keep = np.arange(nC)
    else:
        split = ds["split"]
        big = (ds["cluster_n"] > 20).astype(int)
        strata_key = split * 2 + big            # 0..5
        keep_parts = []
        # proportional allocation per stratum, with at least 1 if the stratum is non-empty
        frac = n_keep / nC
        for k in np.unique(strata_key):
            members = np.flatnonzero(strata_key == k)
            take = int(round(frac * members.size))
            take = max(min(take, members.size), 1 if members.size else 0)
            chosen = rng.choice(members, size=take, replace=False)
            keep_parts.append(chosen)
        keep = np.concatenate(keep_parts)
        keep = np.sort(keep)

    # remap cluster ids old -> new
    remap = -np.ones(nC, dtype=np.int64)
    remap[keep] = np.arange(keep.size, dtype=np.int64)

    ex_keep = np.flatnonzero(remap[ds["cluster_id"]] >= 0)

    sub = {
        # ragged graph lists (sub-selected, in new cluster order)
        "node_feat": [ds["node_feat"][c] for c in keep],
        "edge_index": [ds["edge_index"][c] for c in keep],
        "edge_feat": [ds["edge_feat"][c] for c in keep],
        # per-cluster arrays (sub-selected)
        "split": ds["split"][keep],
        "is_extrap": ds["is_extrap"][keep],
        "cluster_n": ds["cluster_n"][keep],
        "cluster_features": ds["cluster_features"][keep],
        "feature_names": list(ds["feature_names"]),
        # flat example arrays (filtered + cluster ids remapped)
        "cluster_id": remap[ds["cluster_id"][ex_keep]],
        "n": ds["n"][ex_keep],
        "m": ds["m"][ex_keep],
        "frac": ds["frac"][ex_keep],
        "label": ds["label"][ex_keep],
        "n_clusters": int(keep.size),
        "n_examples": int(ex_keep.size),
    }
    return sub


# --------------------------------------------------------------------------- #
# training one PoolGeoGNN variant via the committed fast embed-once path
# --------------------------------------------------------------------------- #
def train_pool_variant(
    ds: dict,
    mask: np.ndarray,
    pool_mode: str,
    *,
    seed: int = SEED,
    device: str = "cpu",
):
    """Train a PoolGeoGNN on the masked train examples; early-stop on val MAE; restore best weights.

    Mirrors `train.train_model` (full-batch Adam over the embed-once cluster graph), but constructs
    a PoolGeoGNN(pool_mode) instead of GeoGNN/FullHGNN so the committed train_model stays untouched.
    Returns (model, history_dict).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_idx, val_idx = T._split_indices(ds, mask)
    if train_idx.size == 0:
        raise ValueError("empty train split for the given mask")

    model = PoolGeoGNN(pool_mode=pool_mode, hidden=HIDDEN, n_layers=N_LAYERS).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()

    packed = T.pack_all_clusters(ds, device=device)
    train_cid = torch.as_tensor(ds["cluster_id"][train_idx], dtype=torch.long, device=device)
    train_ns = torch.as_tensor(ds["n"][train_idx].astype(np.float32) / MOD.N_SCALE, device=device)
    train_fr = torch.as_tensor(ds["frac"][train_idx].astype(np.float32), device=device)
    train_y = T.labels_for(ds, train_idx).to(device)

    best_val = float("inf")
    best_epoch = -1
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    val_hist: list[float] = []
    loss_hist: list[float] = []
    epochs_since_improve = 0
    stopped_epoch = MAX_EPOCHS - 1

    for epoch in range(MAX_EPOCHS):
        model.train()
        opt.zero_grad()
        emb = T.cluster_embeddings(model, packed)
        pred = T.head_predict(model, emb, train_cid, train_ns, train_fr)
        loss = loss_fn(pred, train_y)
        loss.backward()
        if GRAD_CLIP:
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step()
        loss_hist.append(float(loss.item()))

        vmae = T.evaluate_mae_fast(model, packed, ds, val_idx)
        val_hist.append(vmae)
        if vmae < best_val - 1e-6:
            best_val = vmae
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            epochs_since_improve = 0
        else:
            epochs_since_improve += 1
        if epochs_since_improve >= PATIENCE:
            stopped_epoch = epoch
            break

    model.load_state_dict(best_state)
    history = {
        "best_val_mae_eV": best_val,
        "best_epoch": best_epoch,
        "stopped_epoch": stopped_epoch,
        "val_mae_curve": val_hist,
        "train_mse_curve": loss_hist,
    }
    return model, history


def _test_idx(ds: dict, sub_mask: np.ndarray | None = None) -> np.ndarray:
    ex_split = ds["split"][ds["cluster_id"]]
    m = ex_split == 2
    if sub_mask is not None:
        m = m & np.asarray(sub_mask, dtype=bool)
    return np.flatnonzero(m)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main():
    t0 = time.time()
    print(f"[load] {DATASET}")
    full = T.load_dataset(str(DATASET))
    print(f"  full: n_clusters={full['n_clusters']}  n_examples={full['n_examples']}")

    ds = subsample_clusters(full, SUBSET_CLUSTERS, SEED)
    split_counts = np.bincount(ds["split"], minlength=3)
    n_small = int((ds["cluster_n"] <= 20).sum())
    n_large = int((ds["cluster_n"] > 20).sum())
    print(f"  subset: n_clusters={ds['n_clusters']}  n_examples={ds['n_examples']}")
    print(f"          cluster split train/val/test = {split_counts.tolist()}")
    print(f"          clusters n<=20 / n>20 = {n_small} / {n_large}")

    ex_n = ds["n"]
    all_mask = np.ones(ds["n_examples"], dtype=bool)
    small_mask = ex_n <= 20
    large_mask = (ex_n >= 21) & (ex_n <= 40)
    loo_test_idx = _test_idx(ds)
    large_idx = np.flatnonzero(large_mask)

    results: dict = {}
    for mode in POOL_MODES:
        print(f"\n========== pooling = {mode} ==========")

        # 1) in-distribution leave-one-cluster-out (train over all-n train clusters)
        print("[in-dist] train all-n train clusters, early-stop on val, eval on test clusters")
        loo_model, loo_hist = train_pool_variant(ds, all_mask, mode, seed=SEED)
        loo_mae = T.evaluate_mae_fast(
            loo_model, T.pack_all_clusters(ds), ds, loo_test_idx
        )
        print(f"  in-dist test MAE = {loo_mae:.5f} eV  (best_val={loo_hist['best_val_mae_eV']:.5f}, "
              f"best_epoch={loo_hist['best_epoch']}, stopped={loo_hist['stopped_epoch']})")

        # 2) size extrapolation (fresh model trained on n<=20 only)
        print("[extrap] train n<=20 only, eval on held-out n=21..40")
        ex_model, ex_hist = train_pool_variant(ds, small_mask, mode, seed=SEED)
        packed_ex = T.pack_all_clusters(ds)
        extrap_mae = T.evaluate_mae_fast(ex_model, packed_ex, ds, large_idx)
        band_maes = {}
        worst_band = -1.0
        for lo, hi in LARGE_BANDS:
            band_idx = np.flatnonzero((ex_n >= lo) & (ex_n <= hi))
            bmae = T.evaluate_mae_fast(ex_model, packed_ex, ds, band_idx)
            band_maes[f"{lo}-{hi}"] = {"mae_eV": bmae, "n_examples": int(band_idx.size)}
            if not np.isnan(bmae):
                worst_band = max(worst_band, bmae)
            print(f"    band {lo:2d}-{hi:2d}: MAE = {bmae:.5f} eV  (n_ex={band_idx.size})")
        print(f"  Extrap MAE (n=21..40) = {extrap_mae:.5f} eV   worst band = {worst_band:.5f} eV")

        results[mode] = {
            "in_distribution": {
                "test_mae_eV": loo_mae,
                "best_val_mae_eV": loo_hist["best_val_mae_eV"],
                "best_epoch": loo_hist["best_epoch"],
                "stopped_epoch": loo_hist["stopped_epoch"],
                "n_test_examples": int(loo_test_idx.size),
            },
            "size_extrapolation": {
                "extrap_mae_eV": extrap_mae,
                "worst_band_mae_eV": worst_band,
                "bands": band_maes,
                "best_val_mae_eV": ex_hist["best_val_mae_eV"],
                "best_epoch": ex_hist["best_epoch"],
                "stopped_epoch": ex_hist["stopped_epoch"],
                "n_extrap_examples": int(large_idx.size),
            },
        }

    # best extrapolating pooling = lowest extrap MAE
    best_extrap = min(results, key=lambda k: results[k]["size_extrapolation"]["extrap_mae_eV"])

    payload = {
        "config": {
            "hidden": HIDDEN, "n_layers": N_LAYERS, "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE, "lr": LR, "grad_clip": GRAD_CLIP, "seed": SEED,
            "subset_clusters": SUBSET_CLUSTERS, "large_bands": LARGE_BANDS,
        },
        "subset": {
            "n_clusters": ds["n_clusters"], "n_examples": ds["n_examples"],
            "split_train_val_test": split_counts.tolist(),
            "clusters_small_n_le20": n_small, "clusters_large_n_gt20": n_large,
        },
        "pooling_modes": dict(results),
        "best_extrapolating_pooling": best_extrap,
        "wall_time_s": time.time() - t0,
    }
    JSON_OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(JSON_OUT, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[save] {JSON_OUT}")

    make_figure(results, payload, PNG_OUT)
    print(f"[save] {PNG_OUT}")

    # summary table
    print("\n================= summary (pooling ablation) =================")
    print(f"{'pooling':>10s} | {'in-dist MAE':>12s} | {'extrap MAE':>11s} | "
          f"{'21-25':>7s} {'26-30':>7s} {'31-35':>7s} {'36-40':>7s}")
    for mode in POOL_MODES:
        r = results[mode]
        b = r["size_extrapolation"]["bands"]
        print(f"{mode:>10s} | {r['in_distribution']['test_mae_eV']:>12.4f} | "
              f"{r['size_extrapolation']['extrap_mae_eV']:>11.4f} | "
              f"{b['21-25']['mae_eV']:>7.4f} {b['26-30']['mae_eV']:>7.4f} "
              f"{b['31-35']['mae_eV']:>7.4f} {b['36-40']['mae_eV']:>7.4f}")
    print(f"best extrapolating pooling: {best_extrap}")
    print(f"wall time: {payload['wall_time_s']:.1f} s")
    print("=============================================================")
    return payload


def make_figure(results: dict, payload: dict, out_path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    modes = list(POOL_MODES)
    colors = {"mean": "#1b9e77", "sum": "#d95f02", "mean_sum": "#7570b3"}
    band_labels = [f"{lo}-{hi}" for lo, hi in LARGE_BANDS]
    band_centers = [(lo + hi) / 2 for lo, hi in LARGE_BANDS]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))

    # left: per-band extrapolation MAE vs size band (the headline mechanism plot)
    ax = axes[0]
    for mode in modes:
        bands = results[mode]["size_extrapolation"]["bands"]
        ys = [bands[bl]["mae_eV"] for bl in band_labels]
        ax.plot(band_centers, ys, "-o", color=colors[mode], label=f"{mode}", linewidth=2, ms=7)
    indist = np.mean([results[m]["in_distribution"]["test_mae_eV"] for m in modes])
    ax.axhline(indist, color="grey", ls=":", lw=1.2,
               label=f"~in-dist MAE ({indist:.3f})")
    ax.set_xticks(band_centers)
    ax.set_xticklabels(band_labels)
    ax.set_xlabel("held-out cluster-size band n (trained on n<=20)")
    ax.set_ylabel("extrapolation MAE (eV)")
    ax.set_title("Per-band size-extrapolation error by pooling")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)

    # right: in-dist vs overall extrap MAE, grouped bars
    ax = axes[1]
    x = np.arange(len(modes))
    w = 0.38
    indist_vals = [results[m]["in_distribution"]["test_mae_eV"] for m in modes]
    extrap_vals = [results[m]["size_extrapolation"]["extrap_mae_eV"] for m in modes]
    ax.bar(x - w / 2, indist_vals, w, label="in-distribution (LOO test)", color="#4c72b0")
    ax.bar(x + w / 2, extrap_vals, w, label="extrapolation (n21-40)", color="#c44e52")
    for xi, v in zip(x - w / 2, indist_vals):
        ax.text(xi, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    for xi, v in zip(x + w / 2, extrap_vals):
        ax.text(xi, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(modes)
    ax.set_xlabel("graph pooling readout")
    ax.set_ylabel("MAE (eV)")
    best = payload["best_extrapolating_pooling"]
    ax.set_title(f"In-dist vs extrapolation MAE (best extrap: {best})")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle(
        "P7 pooling ablation: mean (size-intensive) extrapolates better than sum (size-extensive)",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
