# scripts/p7_probe_z.py
"""Interpret what the learned 1-D geometry bottleneck z of the P7 GeoGNN encodes.

No new training is required for the interpretation: we load the committed full model
(artifacts/p7_gnn_model.pt, a GeoGNN state_dict) and compute z = embed_z(cluster) for
every cluster in artifacts/p7_gnn_dataset.npz.  We then report:

  * Pearson + Spearman corr(z, n)              (size)
  * Pearson + Spearman corr(z, m_max)          (per-cluster de-trapping-spectrum length M)
  * Pearson + Spearman corr(z, each of the 5 geometry features)
        lambda, kappa2, f_coord, angle_mean, angle_var
  * a linear probe R^2 predicting n from z alone,
  * a linear probe R^2 predicting n from the 5 geometry features alone,
  * a feature-importance ranking for predicting z from the 5 features
        (standardized-coefficient magnitude + drop-one-out R^2), naming the dominant feature.

The expected story: z mostly tracks size/coordination (n), not the shape descriptors -- which is
why a single geometric tau is weak and why the model's accuracy is driven by size+occupancy.

We also report the bottleneck-dimension effect cheaply: tiny models with geometry-bottleneck dim
in {1,2,4} are trained on a fast by-cluster subset (keeping the by-cluster split + n>20 extrap mask
valid) and their leave-one-cluster-out test MAE is reported, to show how fast accuracy saturates
with geometric dimensionality.

Outputs: artifacts/p7_probe_z.json and artifacts/p7_probe_z.png .
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from okmc_reverse.gnn import model as M
from okmc_reverse.gnn import train as T
from okmc_reverse.gnn.model import GeoGNN
from okmc_reverse.gnn.train import (
    cluster_embeddings,
    head_predict,
    labels_for,
    pack_all_clusters,
)
from okmc_reverse.figstyle import apply_paper_style, GRID32

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "artifacts" / "p7_gnn_dataset.npz"
MODEL_PT = ROOT / "artifacts" / "p7_gnn_model.pt"
OUT_JSON = ROOT / "artifacts" / "p7_probe_z.json"
OUT_PNG = ROOT / "artifacts" / "p7_probe_z.png"
PLOTDATA = ROOT / "artifacts" / "p7_probe_z_plotdata.npz"   # cache for fast --replot


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _corr(x: np.ndarray, y: np.ndarray) -> dict:
    """Pearson + Spearman correlation of two 1-D arrays.

    If either input is (near-)constant the correlation is mathematically undefined; we report 0.0
    (no linear/monotone association) and flag it with `constant_input=True` rather than NaN.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.std() < 1e-12 or y.std() < 1e-12:
        return {"pearson": 0.0, "spearman": 0.0, "constant_input": True}
    pear = float(stats.pearsonr(x, y)[0])
    spear = float(stats.spearmanr(x, y)[0])
    return {"pearson": pear, "spearman": spear, "constant_input": False}


def _ols_r2(X: np.ndarray, y: np.ndarray) -> float:
    """In-sample R^2 of an OLS fit y ~ [1, X] (linear probe)."""
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    y = np.asarray(y, dtype=float)
    A = np.concatenate([np.ones((X.shape[0], 1)), X], axis=1)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    yhat = A @ coef
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


def _standardized_coeffs(X: np.ndarray, y: np.ndarray):
    """OLS on z-scored X and y; |std coeff| is a unit-free importance for each feature."""
    Xs = (X - X.mean(0)) / (X.std(0) + 1e-12)
    ys = (y - y.mean()) / (y.std() + 1e-12)
    A = np.concatenate([np.ones((Xs.shape[0], 1)), Xs], axis=1)
    coef, *_ = np.linalg.lstsq(A, ys, rcond=None)
    return coef[1:]  # drop intercept


# --------------------------------------------------------------------------- #
# model loading
# --------------------------------------------------------------------------- #
def load_full_model() -> tuple[GeoGNN, str]:
    """Load the committed full GeoGNN; retrain a small one only if the state_dict won't load."""
    model = GeoGNN(hidden=64, n_layers=3)
    note = "loaded committed artifacts/p7_gnn_model.pt"
    try:
        sd = torch.load(str(MODEL_PT), map_location="cpu", weights_only=False)
        model.load_state_dict(sd)
        model.eval()
    except Exception as exc:  # pragma: no cover - fallback path
        note = f"Fallback: committed model failed to load ({exc!r}); retrained one small model"
        ds = T.load_dataset(str(DATASET))
        mask = np.ones(ds["n_examples"], dtype=bool)
        model, _ = T.train_model(
            ds, mask, full_h=False, hidden=64, n_layers=3,
            lr=3e-3, max_epochs=60, patience=12, seed=0,
        )
        model.eval()
    return model, note


# --------------------------------------------------------------------------- #
# z for every cluster (fast embed-once path)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def compute_all_z(model: GeoGNN, ds: dict) -> np.ndarray:
    """z [nC] for every cluster via the packed-all-clusters embed-once path."""
    packed = pack_all_clusters(ds, device="cpu")
    z = cluster_embeddings(model, packed)  # [nC] for the 1-D bottleneck GeoGNN
    return z.detach().cpu().numpy().astype(float)


def m_max_per_cluster(ds: dict) -> np.ndarray:
    """Per-cluster de-trapping spectrum length M = max example m for that cluster."""
    nC = ds["n_clusters"]
    cid = ds["cluster_id"]
    m = ds["m"]
    out = np.zeros(nC, dtype=float)
    np.maximum.at(out, cid, m.astype(float))
    return out


# --------------------------------------------------------------------------- #
# bottleneck-dimension ablation on a fast by-cluster subset
# --------------------------------------------------------------------------- #
class BottleneckKGNN(GeoGNN):
    """GeoGNN whose geometry bottleneck has dimension k (>=1) instead of 1.

    Identical message passing + pooling; the bottleneck is Linear(H -> k) and the head reads
    [z_k (k-dim), n_scaled, frac].  k=1 reproduces the committed GeoGNN head exactly.
    """

    def __init__(self, bottleneck_dim: int = 1, hidden: int = 64, n_layers: int = 3):
        super().__init__(hidden=hidden, n_layers=n_layers)
        self.bottleneck_dim = int(bottleneck_dim)
        H = self.hidden
        self.bottleneck = nn.Linear(H, self.bottleneck_dim)
        self.head = nn.Sequential(
            nn.Linear(self.bottleneck_dim + 2, H),
            nn.ReLU(),
            nn.Linear(H, 1),
        )


def _embed_k(model: BottleneckKGNN, packed) -> torch.Tensor:
    nf, ei, ef, batch, num_graphs = packed
    h = model._message_passing(nf, ei, ef)
    h_graph = model._pool(h, batch, num_graphs)
    return model.bottleneck(h_graph)  # [nC, k]


def _head_predict_k(model: BottleneckKGNN, emb, cluster_id, n_scaled, frac) -> torch.Tensor:
    e_ex = emb[cluster_id]  # [Nex, k]
    head_in = torch.cat(
        [e_ex, n_scaled.unsqueeze(1).to(e_ex.dtype), frac.unsqueeze(1).to(e_ex.dtype)], dim=1
    )
    return model.head(head_in).squeeze(1)


def _subset_dataset(ds: dict, n_keep: int, seed: int = 0) -> dict:
    """Subsample to ~n_keep clusters keeping the by-cluster split + n>20 extrap mask valid.

    We keep whole clusters (and all their examples), re-deriving a contiguous cluster_id remap so
    pack_all_clusters / split / cluster_n stay consistent on the subset.
    """
    nC = ds["n_clusters"]
    if n_keep >= nC:
        return ds
    rng = np.random.default_rng(seed)
    keep = np.sort(rng.choice(nC, size=n_keep, replace=False))
    remap = -np.ones(nC, dtype=np.int64)
    remap[keep] = np.arange(keep.size)

    ex_mask = remap[ds["cluster_id"]] >= 0
    sub = {
        "node_feat": [ds["node_feat"][c] for c in keep],
        "edge_index": [ds["edge_index"][c] for c in keep],
        "edge_feat": [ds["edge_feat"][c] for c in keep],
        "cluster_id": remap[ds["cluster_id"][ex_mask]],
        "n": ds["n"][ex_mask],
        "m": ds["m"][ex_mask],
        "frac": ds["frac"][ex_mask],
        "label": ds["label"][ex_mask],
        "split": ds["split"][keep],
        "is_extrap": ds["is_extrap"][keep],
        "cluster_n": ds["cluster_n"][keep],
        "cluster_features": ds["cluster_features"][keep],
        "feature_names": list(ds["feature_names"]),
        "n_clusters": int(keep.size),
        "n_examples": int(ex_mask.sum()),
    }
    return sub


def _make_batch_k(sub: dict, idx: np.ndarray):
    """Pack the flat example rows in `idx` into a single deduped graph (mirrors train.make_batch).

    Returns (packed_graph_tuple, graph_id, n_scaled, frac) where packed_graph_tuple feeds
    _embed_k and graph_id maps each example to its packed-graph row.
    """
    idx = np.asarray(idx, dtype=np.int64)
    cid = sub["cluster_id"]
    ex_clusters = cid[idx]
    uniq, inv = np.unique(ex_clusters, return_inverse=True)
    node_feats, edge_indices, edge_feats, batch_idx = [], [], [], []
    offset = 0
    for gid, c in enumerate(uniq):
        c = int(c)
        g = M.collate_graph(sub["node_feat"][c], sub["edge_index"][c], sub["edge_feat"][c])
        ni = g["node_feat"].shape[0]
        node_feats.append(g["node_feat"])
        if g["edge_index"].numel() > 0:
            edge_indices.append(g["edge_index"] + offset)
            edge_feats.append(g["edge_feat"])
        batch_idx.append(torch.full((ni,), gid, dtype=torch.long))
        offset += ni
    nf = torch.cat(node_feats, dim=0)
    if edge_indices:
        ei = torch.cat(edge_indices, dim=0)
        ef = torch.cat(edge_feats, dim=0)
    else:
        ei = torch.zeros((0, 2), dtype=torch.long)
        ef = torch.zeros((0, 2), dtype=torch.float32)
    batch = torch.cat(batch_idx, dim=0)
    packed = (nf, ei, ef, batch, int(uniq.size))
    graph_id = torch.as_tensor(inv, dtype=torch.long)
    n_scaled = torch.as_tensor(sub["n"][idx].astype(np.float32) / M.N_SCALE)
    frac = torch.as_tensor(sub["frac"][idx].astype(np.float32))
    return packed, graph_id, n_scaled, frac


@torch.no_grad()
def _eval_mae_k(model: BottleneckKGNN, packed_all, sub: dict, idx: np.ndarray) -> float:
    if idx.size == 0:
        return float("nan")
    model.eval()
    emb = _embed_k(model, packed_all)  # [nC, k]
    cid = torch.as_tensor(sub["cluster_id"][idx], dtype=torch.long)
    ns = torch.as_tensor(sub["n"][idx].astype(np.float32) / M.N_SCALE)
    fr = torch.as_tensor(sub["frac"][idx].astype(np.float32))
    pred = _head_predict_k(model, emb, cid, ns, fr)
    y = labels_for(sub, idx)
    return float(torch.mean(torch.abs(pred - y)).item())


def _train_bottleneck_k(sub: dict, k: int, *, max_epochs: int = 120, seed: int = 0):
    """Minibatched-SGD training of a BottleneckKGNN on the subset (mirrors the committed recipe:
    batch_size=8192, lr=3e-3, early stop on val MAE); returns leave-one-cluster-out test MAE."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    split = sub["split"]
    ex_split = split[sub["cluster_id"]]
    train_idx = np.flatnonzero(ex_split == 0)
    val_idx = np.flatnonzero(ex_split == 1)
    test_idx = np.flatnonzero(ex_split == 2)

    model = BottleneckKGNN(bottleneck_dim=k, hidden=64, n_layers=3)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    loss_fn = nn.MSELoss()
    packed_all = pack_all_clusters(sub, device="cpu")

    best_val = float("inf")
    best_state = {kk: v.detach().clone() for kk, v in model.state_dict().items()}
    since = 0
    patience = 15
    batch_size = 8192
    rng = np.random.default_rng(seed)
    for _ in range(max_epochs):
        model.train()
        perm = rng.permutation(train_idx)
        for start in range(0, perm.size, batch_size):
            chunk = perm[start:start + batch_size]
            packed, gid, ns, fr = _make_batch_k(sub, chunk)
            y = labels_for(sub, chunk)
            opt.zero_grad()
            emb = _embed_k(model, packed)          # [num_graphs, k]
            pred = _head_predict_k(model, emb, gid, ns, fr)
            loss = loss_fn(pred, y)
            loss.backward()
            opt.step()

        vmae = _eval_mae_k(model, packed_all, sub, val_idx)
        if vmae < best_val - 1e-6:
            best_val = vmae
            best_state = {kk: v.detach().clone() for kk, v in model.state_dict().items()}
            since = 0
        else:
            since += 1
            if since >= patience:
                break

    model.load_state_dict(best_state)
    test_mae = _eval_mae_k(model, packed_all, sub, test_idx)
    return test_mae, best_val


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def _make_figure(pd):
    """Build the 6-panel diagnostic figure (3 rows x 2 cols) from cached inputs ``pd``."""
    apply_paper_style()
    feat_names = [str(s) for s in pd["feat_names"]]
    corr_zn = abs(float(pd["corr_zn_pearson"]))
    fig, axes = plt.subplots(3, 2, figsize=GRID32)

    ax = axes[0, 0]
    ax.scatter(pd["n"], pd["z"], s=4, alpha=0.25, color="#1f77b4")
    ax.set_xlabel("cluster size n"); ax.set_ylabel("bottleneck z")
    ax.set_title(f"z vs n  (r={float(pd['corr_zn_pearson']):.2f})")

    ax = axes[0, 1]
    ax.scatter(pd["mmax"], pd["z"], s=4, alpha=0.25, color="#ff7f0e")
    ax.set_xlabel("m_max (spectrum length M)"); ax.set_ylabel("bottleneck z")
    ax.set_title(f"z vs spectrum length  (r={float(pd['corr_zmmax_pearson']):.2f})")

    ax = axes[1, 0]
    xpos = np.arange(len(feat_names))
    ax.bar(xpos - 0.2, pd["feat_pear"], width=0.4, label="|Pearson|", color="#2ca02c")
    ax.bar(xpos + 0.2, pd["feat_spear"], width=0.4, label="|Spearman|", color="#9467bd")
    ax.axhline(corr_zn, color="k", ls="--", lw=1, label=f"|corr(z,n)|={corr_zn:.2f}")
    ax.set_xticks(xpos); ax.set_xticklabels(feat_names, rotation=25, ha="right", fontsize=7)
    ax.set_ylabel("|corr| with z"); ax.set_title("z vs geometry features")
    ax.legend(fontsize=6)

    ax = axes[1, 1]
    imp = list(pd["feat_imp"])
    order = np.argsort(imp)[::-1]
    ax.bar(np.arange(len(feat_names)), [imp[i] for i in order], color="#d62728")
    ax.set_xticks(np.arange(len(feat_names)))
    ax.set_xticklabels([feat_names[i] for i in order], rotation=25, ha="right", fontsize=7)
    ax.set_ylabel(r"drop-one-out $R^2$ loss")
    ax.set_title(f"Feature importance  (top: {str(pd['dominant_feature'])})")

    ax = axes[2, 0]
    labels = ["n|z", "n|5f", "z|5f", "z|n"]
    vals = [float(pd["r2_n_from_z"]), float(pd["r2_n_from_feats"]),
            float(pd["r2_z_from_feats"]), float(pd["r2_z_from_n"])]
    ax.bar(labels, vals, color=["#1f77b4", "#8c564b", "#e377c2", "#7f7f7f"])
    for i, v in enumerate(vals):
        ax.text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_ylim(0, 1.12); ax.set_ylabel(r"linear-probe $R^2$")
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_title("Linear probes")

    ax = axes[2, 1]
    ks = [int(k) for k in pd["ks"]]; maes = [float(v) for v in pd["maes"]]
    ax.plot(ks, maes, "o-", color="#17becf")
    for k, mv in zip(ks, maes):
        ax.text(k, mv, f"  {mv:.3f}", va="center", fontsize=7)
    ax.set_xticks(ks); ax.set_xlabel("geometry-bottleneck dim")
    ax.set_ylabel("LOCO test MAE (eV)")
    ax.set_title("Accuracy vs bottleneck dim")

    fig.suptitle("What the geometry bottleneck encodes", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(str(OUT_PNG))
    plt.close(fig)
    print(f"plot -> {OUT_PNG}")


def replot_from_cache():
    """Redraw the figure from the cached plot inputs (skips the bottleneck retraining)."""
    d = np.load(str(PLOTDATA), allow_pickle=False)
    _make_figure({k: d[k] for k in d.files})
    print("replotted probe_z from cache")


def main():
    ds = T.load_dataset(str(DATASET))
    feat_names = list(ds["feature_names"])
    feats = ds["cluster_features"].astype(float)          # [nC, 5]
    n = ds["cluster_n"].astype(float)                     # [nC]
    mmax = m_max_per_cluster(ds)                          # [nC]

    model, model_note = load_full_model()
    z = compute_all_z(model, ds)                          # [nC]

    # ---- correlations ----
    corr_z_n = _corr(z, n)
    corr_z_mmax = _corr(z, mmax)
    corr_z_feats = {fn: _corr(z, feats[:, i]) for i, fn in enumerate(feat_names)}

    # ---- linear probes ----
    r2_n_from_z = _ols_r2(z, n)            # predict n from z alone
    r2_n_from_feats = _ols_r2(feats, n)    # predict n from the 5 geometry features alone
    # bonus: how well do the 5 features reconstruct z (the geometry the bottleneck keeps)
    r2_z_from_feats = _ols_r2(feats, z)
    r2_z_from_n = _ols_r2(n, z)

    # ---- feature importance for predicting z from the 5 features ----
    std_coeffs = _standardized_coeffs(feats, z)
    full_r2 = _ols_r2(feats, z)
    drop_one = {}
    for i, fn in enumerate(feat_names):
        keep = [j for j in range(feats.shape[1]) if j != i]
        r2_wo = _ols_r2(feats[:, keep], z)
        drop_one[fn] = full_r2 - r2_wo      # R^2 lost by removing this feature
    importance = {
        fn: {
            "std_coeff": float(std_coeffs[i]),
            "abs_std_coeff": float(abs(std_coeffs[i])),
            "drop_one_r2": float(drop_one[fn]),
            "abs_pearson_z": float(abs(corr_z_feats[fn]["pearson"])),
        }
        for i, fn in enumerate(feat_names)
    }
    # Dominant feature = the one explaining the most unique variance of z (drop-one-out R^2 loss).
    # This is robust to multicollinearity, unlike |std coeff| where lambda/f_coord partially cancel.
    dominant_feature = max(feat_names, key=lambda fn: importance[fn]["drop_one_r2"])
    dominant_feature_by_stdcoeff = max(feat_names, key=lambda fn: importance[fn]["abs_std_coeff"])

    # ---- bottleneck-dimension ablation on a fast subset ----
    sub = _subset_dataset(ds, n_keep=2500, seed=0)
    bottleneck_mae = {}
    for k in (1, 2, 4):
        mae, bval = _train_bottleneck_k(sub, k, max_epochs=120, seed=0)
        bottleneck_mae[k] = {"test_mae_eV": mae, "best_val_mae_eV": bval}

    # ---- assemble JSON ----
    out = {
        "model_note": model_note,
        "n_clusters": int(ds["n_clusters"]),
        "z_stats": {
            "mean": float(z.mean()), "std": float(z.std()),
            "min": float(z.min()), "max": float(z.max()),
        },
        "corr_z_n": corr_z_n,
        "corr_z_mmax": corr_z_mmax,
        "corr_z_features": corr_z_feats,
        "linear_probe": {
            "r2_n_from_z": r2_n_from_z,
            "r2_n_from_features": r2_n_from_feats,
            "r2_z_from_features": r2_z_from_feats,
            "r2_z_from_n": r2_z_from_n,
        },
        "z_feature_importance": importance,
        "dominant_feature_for_z": dominant_feature,
        "dominant_feature_for_z_by_stdcoeff": dominant_feature_by_stdcoeff,
        "dominant_feature_criterion": "max drop-one-out R^2 (unique variance of z explained)",
        "bottleneck_dim_ablation": {
            "subset_n_clusters": int(sub["n_clusters"]),
            "subset_n_examples": int(sub["n_examples"]),
            "test_mae_by_dim_eV": {str(k): bottleneck_mae[k]["test_mae_eV"] for k in (1, 2, 4)},
            "detail": {str(k): bottleneck_mae[k] for k in (1, 2, 4)},
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))

    # ---- figure (cache the plot inputs so --replot can restyle without retraining) ----
    pdata = dict(
        n=n, z=z, mmax=mmax,
        feat_names=np.array(feat_names),
        corr_zn_pearson=float(corr_z_n["pearson"]),
        corr_zmmax_pearson=float(corr_z_mmax["pearson"]),
        feat_pear=np.array([abs(corr_z_feats[fn]["pearson"]) for fn in feat_names]),
        feat_spear=np.array([abs(corr_z_feats[fn]["spearman"]) for fn in feat_names]),
        feat_imp=np.array([importance[fn]["drop_one_r2"] for fn in feat_names]),
        r2_n_from_z=float(r2_n_from_z), r2_n_from_feats=float(r2_n_from_feats),
        r2_z_from_feats=float(r2_z_from_feats), r2_z_from_n=float(r2_z_from_n),
        dominant_feature=str(dominant_feature),
        ks=np.array([1, 2, 4]),
        maes=np.array([bottleneck_mae[k]["test_mae_eV"] for k in (1, 2, 4)]),
        sub_n_clusters=int(sub["n_clusters"]),
    )
    np.savez(str(PLOTDATA), **pdata)
    _make_figure(pdata)

    # ---- console summary ----
    print(model_note)
    print(f"corr(z, n):     Pearson {corr_z_n['pearson']:.3f}  Spearman {corr_z_n['spearman']:.3f}")
    print(f"corr(z, m_max): Pearson {corr_z_mmax['pearson']:.3f}  Spearman {corr_z_mmax['spearman']:.3f}")
    for fn in feat_names:
        c = corr_z_feats[fn]
        print(f"corr(z, {fn:>10}): Pearson {c['pearson']:+.3f}  Spearman {c['spearman']:+.3f}")
    print(f"probe R^2  n | z         = {r2_n_from_z:.3f}")
    print(f"probe R^2  n | 5 feats   = {r2_n_from_feats:.3f}")
    print(f"probe R^2  z | 5 feats   = {r2_z_from_feats:.3f}")
    print(f"dominant feature for z   = {dominant_feature} (by drop-one-out R^2; "
          f"by |std coeff|: {dominant_feature_by_stdcoeff})")
    for k in (1, 2, 4):
        print(f"bottleneck dim {k}: test MAE = {bottleneck_mae[k]['test_mae_eV']:.4f} eV")
    print("wrote", OUT_JSON)
    print("wrote", OUT_PNG)
    return out


if __name__ == "__main__":
    if "--replot" in sys.argv:
        replot_from_cache()          # restyle from cache, skip the bottleneck retraining
    else:
        main()
