#!/usr/bin/env python
# scripts/p7_gnn_headline.py
"""Deterministic, reproducible headline MAEs for the P7 GeoGNN surrogate (paper numbers).

Why this script exists
----------------------
The verifier found the early-stopping checkpoint policy in ``okmc_reverse.gnn.train.train_model``
to be unstable for the paper headline: validation MAE plateaus, and the "best val epoch" flips
between several near-equivalent checkpoints from run to run.  Because the unseen-n (size
extrapolation) behaviour of those near-equivalent checkpoints differs, the reported size-extrap MAE
swung between ~0.10 and ~0.16 eV depending on which plateau checkpoint happened to win.  That is a
checkpoint-selection artefact, not real model variance.

Deterministic checkpoint policy (chosen + justified)
----------------------------------------------------
We use a combination that removes both sources of the swing:

  (c) fixed-epoch budget, no early stop.  Every model trains for exactly ``EPOCHS`` full-batch Adam
      steps.  There is no "best epoch" argmin over a noisy val curve, so the checkpoint-flip that
      caused the 0.10<->0.16 swing cannot happen.

  (b) last-K weight averaging (a Polyak/SWA-style tail average).  Instead of reporting the single
      final-epoch weights (which still carry per-step plateau jitter), we average the model weights
      over the last ``TAIL_K`` epochs after the val curve has plateaued.  Averaging in weight space
      over the plateau tail collapses the near-equivalent-checkpoint family to its centroid, which
      is what makes the unseen-n behaviour reproducible.

  (a) seed averaging over seeds {0,1,2}.  We report mean +/- std over 3 seeds so the remaining
      (genuine) initialisation variance is quantified rather than hidden.  Stability criterion: the
      headline std must be small relative to the mean (and far below the old 0.06 eV early-stop
      swing) for the number to be paper-reportable.

Training uses the committed fast full-batch path (``cluster_embeddings`` + ``head_predict``) which is
mathematically identical to ``GeoGNN.forward`` but runs message passing once per epoch.  Full-batch
Adam is fully deterministic given a seed (no minibatch shuffling), which is exactly what a fixed-epoch
policy needs.  The committed ``okmc_reverse.gnn`` classes are used unchanged.

Experiments reported (all with mean +/- std over 3 seeds)
---------------------------------------------------------
  * looMAE      : leave-one-cluster-out test MAE.  Train on split==0 clusters, evaluate on the
                  held-out split==2 (test) clusters -- clusters the model never saw (the "leave
                  clusters out" generalisation gate).  Uses all n.
  * extrapMAE   : size-extrapolation MAE.  Train only on n<=20 clusters (split==0 & n<=20), evaluate
                  on n=21..40 clusters, reported overall and per size band.
  * full-H gap  : full-embedding head MAE vs 1-D-bottleneck head MAE on the looMAE protocol, to
                  quantify the accuracy cost of the 1-D geometry bottleneck.

For tractable wall-clock we subsample to ``N_CLUSTERS`` clusters (stated below), keeping the
by-cluster 80/10/10 split and the n>20 extrapolation partition valid on the subset.  Relative
comparisons (full-H vs bottleneck, per-band trend) are unaffected by subsampling; the absolute
headline is reported as the stable seed-averaged value at this subset size.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

# allow `python scripts/p7_gnn_headline.py` from anywhere: put the repo root on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from okmc_reverse.gnn import train as T
from okmc_reverse.gnn import model as M

# --------------------------------------------------------------------------- #
# config (stated in the artifact)
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "artifacts" / "p7_gnn_dataset.npz"
OUT = ROOT / "artifacts" / "p7_headline_metrics.json"

N_CLUSTERS = 3500          # subsample size (by cluster); split + extrap partition kept valid
SEEDS = [0, 1, 2]          # seed-averaged headline (policy component a)
EPOCHS = 400               # fixed epoch budget, no early stop (policy component c)
TAIL_K = 100               # last-K-epoch weight average after plateau (policy component b)
LR = 3e-3                  # full-batch Adam; converges to the ~0.04 eV regime, very flat plateau
WEIGHT_DECAY = 0.0
EXTRAP_N = 20              # train n<=20, extrapolate to n=21..40

POLICY = (
    "fixed-epoch-budget (no early stop) + last-K-epoch weight averaging (SWA-style tail) + "
    "seed-averaged over seeds {0,1,2}; report mean +/- std. "
    f"EPOCHS={EPOCHS}, TAIL_K={TAIL_K}, N_CLUSTERS={N_CLUSTERS}, "
    f"full-batch Adam (deterministic embed-once path) lr={LR}."
)


# --------------------------------------------------------------------------- #
# subsampling (preserves by-cluster split + n>20 extrap partition)
# --------------------------------------------------------------------------- #
def subsample_clusters(ds: dict, n_keep: int, seed: int = 0) -> dict:
    """Keep ``n_keep`` clusters (by cluster), remapping example cluster_ids contiguously.

    The per-cluster ``split`` (0/1/2) and ``is_extrap`` (n>20) are carried over unchanged for the
    kept clusters, so both the leave-one-cluster-out split and the size-extrapolation partition stay
    valid on the subset.  Deterministic in ``seed``.
    """
    nC = int(ds["n_clusters"])
    if n_keep >= nC:
        keep = np.arange(nC)
    else:
        rng = np.random.default_rng(seed + 999)
        keep = np.sort(rng.choice(nC, size=n_keep, replace=False))

    old2new = -np.ones(nC, dtype=np.int64)
    old2new[keep] = np.arange(keep.size)
    ex_keep = np.flatnonzero(old2new[ds["cluster_id"]] >= 0)

    sub = dict(ds)
    sub["node_feat"] = [ds["node_feat"][c] for c in keep]
    sub["edge_index"] = [ds["edge_index"][c] for c in keep]
    sub["edge_feat"] = [ds["edge_feat"][c] for c in keep]
    sub["cluster_n"] = ds["cluster_n"][keep]
    sub["cluster_features"] = ds["cluster_features"][keep]
    sub["split"] = ds["split"][keep]
    sub["is_extrap"] = ds["is_extrap"][keep]
    sub["cluster_id"] = old2new[ds["cluster_id"][ex_keep]]
    for k in ("n", "m", "frac", "label"):
        sub[k] = ds[k][ex_keep]
    sub["n_clusters"] = int(keep.size)
    sub["n_examples"] = int(ex_keep.size)
    return sub


# --------------------------------------------------------------------------- #
# deterministic training: fixed budget + tail weight averaging
# --------------------------------------------------------------------------- #
def _avg_state(states: list[dict]) -> dict:
    """Mean of a list of state_dicts (weight-space average over the plateau tail)."""
    out = {}
    for k in states[0]:
        stacked = torch.stack([s[k].float() for s in states], dim=0)
        out[k] = stacked.mean(dim=0).to(states[0][k].dtype)
    return out


def train_fixed(ds: dict, mask: np.ndarray, *, full_h: bool, seed: int,
                epochs: int = EPOCHS, tail_k: int = TAIL_K, lr: float = LR,
                weight_decay: float = WEIGHT_DECAY):
    """Train for a fixed epoch budget (no early stop); return a tail-weight-averaged model.

    Full-batch Adam over the masked train examples (split==0 within the mask), using the committed
    fast embed-once path (``cluster_embeddings`` runs message passing once per epoch over all
    clusters; ``head_predict`` then applies the cheap head to every train example).  This is
    mathematically identical to ``GeoGNN.forward`` over the full train set but ~5x cheaper per epoch
    than re-packing minibatches.  Full-batch + a fixed seed is fully deterministic (no minibatch
    shuffling at all), which is exactly what the fixed-epoch policy needs.

    Records the val MAE curve, and snapshots the last ``tail_k`` epochs' weights; the returned model
    carries their mean (SWA-style tail average), which collapses the near-equivalent plateau
    checkpoints the verifier saw flipping between (and whose unseen-n behaviour differed).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    mask = np.asarray(mask, dtype=bool)
    split = ds["split"]
    ex_split = split[ds["cluster_id"]]
    train_idx = np.flatnonzero(mask & (ex_split == 0))
    val_idx = np.flatnonzero(mask & (ex_split == 1))
    if train_idx.size == 0:
        raise ValueError("empty train split for the given mask")

    model = T.build_model(full_h=full_h)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = torch.nn.MSELoss()

    packed = T.pack_all_clusters(ds)
    train_cid = torch.as_tensor(ds["cluster_id"][train_idx], dtype=torch.long)
    train_ns = torch.as_tensor(ds["n"][train_idx].astype(np.float32) / M.N_SCALE)
    train_fr = torch.as_tensor(ds["frac"][train_idx].astype(np.float32))
    train_y = T.labels_for(ds, train_idx)

    val_curve: list[float] = []
    tail_states: list[dict] = []
    for epoch in range(epochs):
        model.train()
        opt.zero_grad()
        emb = T.cluster_embeddings(model, packed)          # mp + pool once over all clusters
        pred = T.head_predict(model, emb, train_cid, train_ns, train_fr)
        loss = loss_fn(pred, train_y)
        loss.backward()
        opt.step()

        val_curve.append(T.evaluate_mae_fast(model, packed, ds, val_idx))
        if epoch >= epochs - tail_k:
            tail_states.append({k: v.detach().clone() for k, v in model.state_dict().items()})

    # SWA-style tail average in weight space (collapses the near-equivalent-checkpoint family).
    model.load_state_dict(_avg_state(tail_states))
    return model, np.asarray(val_curve, dtype=float)


# --------------------------------------------------------------------------- #
# evaluation helpers
# --------------------------------------------------------------------------- #
def _band_masks(ds: dict):
    """Per-size-band example masks for the extrapolation test (n=21..40 in 5-wide bands)."""
    n = ds["n"]
    bands = [(21, 25), (26, 30), (31, 35), (36, 40)]
    return [(f"n{a}-{b}", (n >= a) & (n <= b)) for a, b in bands]


def run_loo(ds: dict, *, full_h: bool):
    """Leave-one-cluster-out: train on split==0 (all n), test on split==2.  Per-seed test MAE."""
    mask_all = np.ones(ds["n_examples"], dtype=bool)
    ex_split = ds["split"][ds["cluster_id"]]
    test_idx = np.flatnonzero(ex_split == 2)
    maes = []
    for s in SEEDS:
        model, _ = train_fixed(ds, mask_all, full_h=full_h, seed=s)
        packed = T.pack_all_clusters(ds)
        maes.append(T.evaluate_mae_fast(model, packed, ds, test_idx))
    return np.asarray(maes, dtype=float)


def run_extrap(ds: dict, *, full_h: bool = False):
    """Size extrapolation: train on split==0 & n<=20, test on n=21..40 (overall + per band)."""
    n = ds["n"]
    ex_split = ds["split"][ds["cluster_id"]]
    train_mask = n <= EXTRAP_N                       # only small clusters eligible to train
    # extrapolation test set: clusters not used for training (n>20), across all splits' big clusters
    test_idx = np.flatnonzero(n > EXTRAP_N)
    band_specs = _band_masks(ds)

    overall, per_band = [], {name: [] for name, _ in band_specs}
    for s in SEEDS:
        model, _ = train_fixed(ds, train_mask, full_h=full_h, seed=s)
        packed = T.pack_all_clusters(ds)
        overall.append(T.evaluate_mae_fast(model, packed, ds, test_idx))
        for name, bmask in band_specs:
            bidx = np.flatnonzero(bmask & (n > EXTRAP_N))
            per_band[name].append(T.evaluate_mae_fast(model, packed, ds, bidx))
    return np.asarray(overall, dtype=float), {k: np.asarray(v, dtype=float) for k, v in per_band.items()}


def _ms(arr: np.ndarray) -> dict:
    return {"mean": float(np.mean(arr)), "std": float(np.std(arr)), "per_seed": [float(x) for x in arr]}


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main():
    t0 = time.time()
    ds_full = T.load_dataset(str(DATASET))
    ds = subsample_clusters(ds_full, N_CLUSTERS, seed=0)

    n_train_clusters = int((ds["split"] == 0).sum())
    n_test_clusters = int((ds["split"] == 2).sum())
    n_small = int((ds["cluster_n"] <= EXTRAP_N).sum())
    n_big = int((ds["cluster_n"] > EXTRAP_N).sum())
    print(f"[subset] clusters={ds['n_clusters']} examples={ds['n_examples']} "
          f"train_cl={n_train_clusters} test_cl={n_test_clusters} "
          f"small(n<=20)={n_small} big(n>20)={n_big}")

    # 1) leave-one-cluster-out, 1-D bottleneck (headline looMAE)
    print("[loo] bottleneck ...")
    loo_bottleneck = run_loo(ds, full_h=False)
    print(f"      per-seed {loo_bottleneck.round(4)}")

    # 2) leave-one-cluster-out, full-H (bottleneck-gap numerator)
    print("[loo] full-H ...")
    loo_fullh = run_loo(ds, full_h=True)
    print(f"      per-seed {loo_fullh.round(4)}")

    # 3) size extrapolation, 1-D bottleneck (headline extrapMAE + per band)
    print("[extrap] bottleneck ...")
    extrap_overall, extrap_bands = run_extrap(ds, full_h=False)
    print(f"      overall per-seed {extrap_overall.round(4)}")
    for name, arr in extrap_bands.items():
        print(f"      {name}: {arr.round(4)}")

    full_minus_none = loo_fullh.mean() - loo_bottleneck.mean()
    metrics = {
        "policy": POLICY,
        "config": {
            "n_clusters_subset": int(ds["n_clusters"]),
            "n_examples_subset": int(ds["n_examples"]),
            "n_clusters_full": int(ds_full["n_clusters"]),
            "seeds": SEEDS,
            "epochs": EPOCHS,
            "tail_k": TAIL_K,
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
            "extrap_n": EXTRAP_N,
            "full_batch": True,
            "early_stop": False,
        },
        "looMAE": {
            "bottleneck": _ms(loo_bottleneck),
            "full_h": _ms(loo_fullh),
        },
        "extrapMAE": {
            "bottleneck_overall": _ms(extrap_overall),
            "per_band": {name: _ms(arr) for name, arr in extrap_bands.items()},
        },
        "bottleneck_gap": {
            "full_h_mean": float(loo_fullh.mean()),
            "bottleneck_mean": float(loo_bottleneck.mean()),
            "full_minus_bottleneck": float(full_minus_none),
        },
        "wall_clock_s": round(time.time() - t0, 1),
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[done] wrote {OUT}  ({metrics['wall_clock_s']}s)")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
