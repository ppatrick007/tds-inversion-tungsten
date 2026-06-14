# scripts/p7_ablate_depth.py
"""Message-passing depth ablation for the GeoGNN surrogate (P7, locality hypothesis).

The DFT-calibrated bond-count oracle is a local function of each vacancy's 1NN/2NN coordination,
so message-passing's local-aggregation inductive bias should match it, and the *required depth*
should equal the physical interaction range (~1-2 shells).  We test this directly by training
GeoGNN with K in {0,1,2,3} message-passing layers (K=0 = node-encoder -> pool -> head, no message
passing) under one identical fast config/subset/seed, and report the leave-one-cluster-out test MAE.

Locality prediction: MAE should drop sharply from K=0 to K=1..2 then plateau (extra layers buy
little) — i.e. a few shells suffice, which is the core "why the GNN works" answer.

For speed we subsample to ~2500 clusters (keeping the by-cluster 80/10/10 split valid on the subset)
and cap epochs with early stopping; relative comparisons across K are what matter here.

Outputs:
  artifacts/p7_ablate_depth.json  — {K: test_mae, ...} + config/metadata
  artifacts/p7_ablate_depth.png   — bar chart of test MAE vs K
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from okmc_reverse.gnn import train as T

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "artifacts" / "p7_gnn_dataset.npz"
OUT_JSON = ROOT / "artifacts" / "p7_ablate_depth.json"
OUT_PNG = ROOT / "artifacts" / "p7_ablate_depth.png"

# Fast, identical config for every K (relative comparison is the point).
SUBSET_CLUSTERS = 2500
SEED = 0
KS = [0, 1, 2, 3]
# Generous budget + early stopping so every K converges (the fixed-budget run showed all four still
# improving at epoch 59 -> undertrained, which unfairly favours the fast-converging shallow models).
MAX_EPOCHS = 300
PATIENCE = 30
BATCH_SIZE = 8192        # minibatched SGD path (sample-efficient, fast to converge)
LR = 1e-3
HIDDEN = 64


def subsample_dataset(ds: dict, n_clusters_keep: int, seed: int) -> dict:
    """Keep the first `n_clusters_keep` clusters (by a seeded permutation), remap everything.

    Preserves the per-cluster 80/10/10 split (taken from the full-dataset split column, restricted
    to the kept clusters) so train/val/test remain by-cluster and never share a cluster.  Flat
    example arrays are filtered to kept clusters and their cluster_id is remapped to the new compact
    cluster index space.  The ragged graph lists are likewise restricted+reordered.
    """
    nC = ds["n_clusters"]
    if n_clusters_keep >= nC:
        keep = np.arange(nC)
    else:
        rng = np.random.default_rng(seed + 777)
        keep = np.sort(rng.permutation(nC)[:n_clusters_keep])

    # old cluster id -> new compact id
    remap = -np.ones(nC, dtype=np.int64)
    remap[keep] = np.arange(keep.size, dtype=np.int64)

    # restrict ragged graph lists (preserve order = new id order)
    node_feat = [ds["node_feat"][c] for c in keep]
    edge_index = [ds["edge_index"][c] for c in keep]
    edge_feat = [ds["edge_feat"][c] for c in keep]

    # per-cluster arrays
    split = ds["split"][keep]
    cluster_n = ds["cluster_n"][keep]
    is_extrap = ds["is_extrap"][keep]
    cluster_features = ds["cluster_features"][keep]

    # flat example arrays: keep examples whose cluster survived
    ex_keep = np.isin(ds["cluster_id"], keep)
    new_cid = remap[ds["cluster_id"][ex_keep]]

    sub = dict(ds)  # shallow copy of metadata (feature_names etc.)
    sub["node_feat"] = node_feat
    sub["edge_index"] = edge_index
    sub["edge_feat"] = edge_feat
    sub["split"] = split
    sub["cluster_n"] = cluster_n
    sub["is_extrap"] = is_extrap
    sub["cluster_features"] = cluster_features
    sub["cluster_id"] = new_cid
    sub["n"] = ds["n"][ex_keep]
    sub["m"] = ds["m"][ex_keep]
    sub["frac"] = ds["frac"][ex_keep]
    sub["label"] = ds["label"][ex_keep]
    sub["n_clusters"] = int(keep.size)
    sub["n_examples"] = int(new_cid.size)
    return sub


def test_indices(ds: dict, mask: np.ndarray) -> np.ndarray:
    """Flat example indices for the leave-one-cluster-out test split (cluster split==2)."""
    mask = np.asarray(mask, dtype=bool)
    ex_split = ds["split"][ds["cluster_id"]]
    return np.flatnonzero(mask & (ex_split == 2))


def main() -> dict:
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    print(f"loading dataset {DATASET} ...", flush=True)
    full = T.load_dataset(str(DATASET))
    print(f"  full: {full['n_clusters']} clusters, {full['n_examples']} examples", flush=True)

    ds = subsample_dataset(full, SUBSET_CLUSTERS, SEED)
    print(f"  subset: {ds['n_clusters']} clusters, {ds['n_examples']} examples", flush=True)

    # train on all examples (mask = all True); the n>20 extrap mask stays valid on the subset but is
    # not used here — locality is an in-distribution depth question.
    mask = np.ones(ds["n_examples"], dtype=bool)

    split = ds["split"]
    n_tr = int(np.sum(split == 0)); n_va = int(np.sum(split == 1)); n_te = int(np.sum(split == 2))
    print(f"  by-cluster split: train={n_tr} val={n_va} test={n_te} clusters", flush=True)

    packed = T.pack_all_clusters(ds, device="cpu")
    test_idx = test_indices(ds, mask)
    print(f"  test examples: {test_idx.size}", flush=True)

    results: dict[int, float] = {}
    histories: dict[int, dict] = {}
    for K in KS:
        t0 = time.time()
        # re-seed per K so all four start from the same RNG state (identical init/shuffle modulo K).
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        model, hist = T.train_model(
            ds,
            mask,
            full_h=False,
            hidden=HIDDEN,
            n_layers=K,
            lr=LR,
            max_epochs=MAX_EPOCHS,
            batch_size=BATCH_SIZE,
            patience=PATIENCE,
            seed=SEED,
            device="cpu",
            verbose=False,
        )
        test_mae = T.evaluate_mae_fast(model, packed, ds, test_idx)
        dt = time.time() - t0
        results[K] = float(test_mae)
        histories[K] = {
            "best_val_mae": float(hist.best_val_mae),
            "best_epoch": int(hist.best_epoch),
            "stopped_epoch": int(hist.stopped_epoch),
        }
        print(f"  K={K}: Test MAE = {test_mae:.4f} eV  "
              f"(best_val={hist.best_val_mae:.4f} @ epoch {hist.best_epoch}, "
              f"stopped @ {hist.stopped_epoch}, {dt:.1f}s)", flush=True)

    # --- locality verdict --------------------------------------------------- #
    mae0, mae1, mae2, mae3 = (results[k] for k in (0, 1, 2, 3))
    drop_0_to_1 = mae0 - mae1
    drop_1_to_2 = mae1 - mae2
    drop_2_to_3 = mae2 - mae3
    # "local & few shells suffice": big drop entering mp (K0->K1/K2), then a plateau (small later gains).
    early_gain = mae0 - mae2                       # total improvement over the first 1-2 shells
    plateau_gain = abs(mae2 - mae3)               # further improvement from a 3rd shell
    locality_confirmed = bool(
        (mae1 < mae0) and (mae2 <= mae1 + 1e-4) and (early_gain > 3.0 * plateau_gain)
    )

    payload = {
        "experiment": "p7_ablate_depth",
        "description": "Message-passing depth (K) ablation testing the locality hypothesis for the "
                       "local bond-count oracle. Test MAE = leave-one-cluster-out (cluster split==2).",
        "config": {
            "dataset": str(DATASET),
            "subset_clusters": int(ds["n_clusters"]),
            "subset_examples": int(ds["n_examples"]),
            "Ks": KS,
            "seed": SEED,
            "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE,
            "batch_size": BATCH_SIZE,
            "lr": LR,
            "hidden": HIDDEN,
            "split": {"train_clusters": n_tr, "val_clusters": n_va, "test_clusters": n_te},
            "n_test_examples": int(test_idx.size),
        },
        "test_mae_by_K": {str(k): results[k] for k in KS},
        "histories": {str(k): histories[k] for k in KS},
        "drops": {
            "K0_to_K1": float(drop_0_to_1),
            "K1_to_K2": float(drop_1_to_2),
            "K2_to_K3": float(drop_2_to_3),
            "early_gain_K0_to_K2": float(early_gain),
            "plateau_gain_K2_to_K3": float(plateau_gain),
        },
        "locality_confirmed": locality_confirmed,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"wrote {OUT_JSON}", flush=True)

    _plot(results, payload, OUT_PNG)
    print(f"wrote {OUT_PNG}", flush=True)
    return payload


def _plot(results: dict, payload: dict, out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Ks = KS
    maes = [results[k] for k in Ks]
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    colors = ["#bdbdbd"] + ["#2b6cb0"] * (len(Ks) - 1)  # K=0 (no mp) greyed out
    bars = ax.bar([str(k) for k in Ks], maes, color=colors, edgecolor="black", linewidth=0.8)
    for b, v in zip(bars, maes):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}",
                ha="center", va="bottom", fontsize=10)
    ax.set_xlabel("Number of message-passing layers $K$")
    ax.set_ylabel("Leave-one-cluster-out test MAE (eV)")
    ax.set_title("GNN depth ablation: locality of the bond-count oracle")
    ax.set_ylim(0, max(maes) * 1.18)
    verdict = "Local: few shells suffice" if payload["locality_confirmed"] else "see drops in JSON"
    ax.text(0.98, 0.96, f"K=0 has no message passing\n{verdict}",
            transform=ax.transAxes, ha="right", va="top", fontsize=9,
            bbox=dict(boxstyle="round", fc="#fffbe6", ec="#d4a017"))
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
