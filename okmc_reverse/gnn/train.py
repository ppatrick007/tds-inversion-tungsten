# okmc_reverse/gnn/train.py
"""Train the GeoGNN surrogate of the DFT-calibrated H-binding oracle.

`train_model(dataset, mask, ...)` runs full-batch Adam minimising MSE of E_pred vs the real-oracle
de-trapping label, with early stopping on validation MAE and a fixed seed.  Examples are selected by
a boolean `mask` over the flat per-example arrays (cluster_id / n / m / frac / label); the train/val
selection inside the mask is taken from the per-cluster `split` so no cluster spans train and val.

The dataset is the dict produced by `okmc_reverse.gnn.data.build_dataset` (or the npz written by
`save_dataset`, loaded via `load_dataset`).  Helpers here turn flat example indices into the packed
`GraphBatch` the model consumes, gathering each example's cluster graph + its (n, frac).

A "full-H" head variant is supported for the bottleneck ablation: when `full_h=True` the head reads
the whole H-dim graph embedding instead of the 1-D bottleneck scalar, so we can measure the accuracy
cost of the 1-D geometry bottleneck.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from . import model as M
from .model import GeoGNN, GraphBatch


# --------------------------------------------------------------------------- #
# dataset loading / example assembly
# --------------------------------------------------------------------------- #
def load_dataset(path: str) -> dict:
    """Load the npz written by `data.save_dataset` back into the build_dataset dict shape."""
    with np.load(str(path), allow_pickle=True) as d:
        ds = {
            "node_feat": [np.asarray(a) for a in d["node_feat"]],
            "edge_index": [np.asarray(a) for a in d["edge_index"]],
            "edge_feat": [np.asarray(a) for a in d["edge_feat"]],
            "cluster_id": np.asarray(d["cluster_id"], dtype=np.int64),
            "n": np.asarray(d["n"], dtype=np.int64),
            "m": np.asarray(d["m"], dtype=np.int64),
            "frac": np.asarray(d["frac"], dtype=float),
            "label": np.asarray(d["label"], dtype=float),
            "split": np.asarray(d["split"], dtype=np.int64),
            "is_extrap": np.asarray(d["is_extrap"], dtype=np.int64),
            "cluster_n": np.asarray(d["cluster_n"], dtype=np.int64),
            "cluster_features": np.asarray(d["cluster_features"], dtype=float),
            "feature_names": list(d["feature_names"]),
            "n_clusters": int(d["n_clusters"]),
            "n_examples": int(d["n_examples"]),
        }
    return ds


def _example_records(ds: dict, idx: np.ndarray) -> list[dict]:
    """Build collate_examples-ready records for the flat example rows in `idx`."""
    cid = ds["cluster_id"]
    n = ds["n"]
    frac = ds["frac"]
    node_feat = ds["node_feat"]
    edge_index = ds["edge_index"]
    edge_feat = ds["edge_feat"]
    recs = []
    for j in idx:
        c = int(cid[j])
        recs.append(
            {
                "node_feat": node_feat[c],
                "edge_index": edge_index[c],
                "edge_feat": edge_feat[c],
                "n": int(n[j]),
                "frac": float(frac[j]),
            }
        )
    return recs


def make_batch(ds: dict, idx: np.ndarray) -> GraphBatch:
    """Pack the flat example rows in `idx` into one GraphBatch, deduping shared cluster graphs.

    Many examples (different m / frac) share the same cluster graph.  Packing each example's graph
    separately (as `collate_examples` would) re-encodes the same nodes/edges thousands of times and
    is the dominant CPU cost.  Here each unique cluster in `idx` is packed exactly once; every
    example points at its cluster's `graph_id`.  This is mathematically identical to the per-example
    packing because `GeoGNN.forward` computes z (or h_graph) per graph and then gathers by graph_id.

    The emitted batch has exactly `len(idx)` examples (one per row), aligned with `ds['label'][idx]`,
    preserving order so labels line up.
    """
    idx = np.asarray(idx, dtype=np.int64)
    cid = ds["cluster_id"]
    n = ds["n"]
    frac = ds["frac"]
    node_feat = ds["node_feat"]
    edge_index = ds["edge_index"]
    edge_feat = ds["edge_feat"]

    ex_clusters = cid[idx]
    uniq, inv = np.unique(ex_clusters, return_inverse=True)  # inv: example -> packed graph id

    node_feats: list[torch.Tensor] = []
    edge_indices: list[torch.Tensor] = []
    edge_feats: list[torch.Tensor] = []
    batch_idx: list[torch.Tensor] = []
    offset = 0
    for gid, c in enumerate(uniq):
        c = int(c)
        g = M.collate_graph(node_feat[c], edge_index[c], edge_feat[c])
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

    return GraphBatch(
        node_feat=nf,
        edge_index=ei,
        edge_feat=ef,
        batch=batch,
        num_graphs=int(uniq.size),
        graph_id=torch.as_tensor(inv, dtype=torch.long),
        n_scaled=torch.as_tensor(n[idx].astype(np.float32) / M.N_SCALE, dtype=torch.float32),
        frac=torch.as_tensor(frac[idx].astype(np.float32), dtype=torch.float32),
    )


def labels_for(ds: dict, idx: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(ds["label"][idx], dtype=torch.float32)


def pack_all_clusters(ds: dict, device: str = "cpu"):
    """Pack every cluster graph once into a single big graph (nodes/edges concatenated).

    Returns (node_feat, edge_index, edge_feat, batch, num_graphs).  Cluster c maps to packed
    graph id c (identity), so an example's graph id is simply its `cluster_id`.  Used by the fast
    training path: message-passing is run once per epoch over all clusters, and the cheap head then
    runs per example by gathering each example's cluster embedding.
    """
    node_feat = ds["node_feat"]
    edge_index = ds["edge_index"]
    edge_feat = ds["edge_feat"]
    nC = ds["n_clusters"]

    node_feats, edge_indices, edge_feats, batch_idx = [], [], [], []
    offset = 0
    for c in range(nC):
        g = M.collate_graph(node_feat[c], edge_index[c], edge_feat[c])
        ni = g["node_feat"].shape[0]
        node_feats.append(g["node_feat"])
        if g["edge_index"].numel() > 0:
            edge_indices.append(g["edge_index"] + offset)
            edge_feats.append(g["edge_feat"])
        batch_idx.append(torch.full((ni,), c, dtype=torch.long))
        offset += ni

    nf = torch.cat(node_feats, dim=0).to(device)
    if edge_indices:
        ei = torch.cat(edge_indices, dim=0).to(device)
        ef = torch.cat(edge_feats, dim=0).to(device)
    else:
        ei = torch.zeros((0, 2), dtype=torch.long, device=device)
        ef = torch.zeros((0, 2), dtype=torch.float32, device=device)
    batch = torch.cat(batch_idx, dim=0).to(device)
    return nf, ei, ef, batch, int(nC)


# --------------------------------------------------------------------------- #
# full-H ablation head
# --------------------------------------------------------------------------- #
class FullHGNN(GeoGNN):
    """GeoGNN variant whose head consumes the full H-dim graph embedding (no 1-D bottleneck).

    Identical message passing + pooling as GeoGNN, but the prediction head reads
    [h_graph (H-dim), n_scaled, frac] instead of [z (1-D), n_scaled, frac].  Used to measure the
    accuracy cost of squeezing the geometry through a single scalar.
    """

    def __init__(self, hidden: int = M.H_DEFAULT, n_layers: int = 3, edge_dim: int = 2):
        super().__init__(hidden=hidden, n_layers=n_layers, edge_dim=edge_dim)
        H = self.hidden
        # head reads the full graph embedding + 2 scalar context features
        self.head = nn.Sequential(
            nn.Linear(H + 2, H),
            nn.ReLU(),
            nn.Linear(H, 1),
        )

    def _graph_embed(self, batch: GraphBatch) -> torch.Tensor:
        h = self._message_passing(batch.node_feat, batch.edge_index, batch.edge_feat)
        return self._pool(h, batch.batch, batch.num_graphs)  # [num_graphs, H]

    def forward(self, batch: GraphBatch) -> torch.Tensor:
        h_graph = self._graph_embed(batch)              # [num_graphs, H]
        h_ex = h_graph[batch.graph_id]                  # [Nex, H]
        head_in = torch.cat(
            [
                h_ex,
                batch.n_scaled.to(h_ex.dtype).unsqueeze(1),
                batch.frac.to(h_ex.dtype).unsqueeze(1),
            ],
            dim=1,
        )                                               # [Nex, H+2]
        return self.head(head_in).squeeze(1)


def build_model(full_h: bool = False, hidden: int = M.H_DEFAULT, n_layers: int = 3) -> GeoGNN:
    """Construct the 1-D-bottleneck GeoGNN (default) or its full-H ablation variant."""
    if full_h:
        return FullHGNN(hidden=hidden, n_layers=n_layers)
    return GeoGNN(hidden=hidden, n_layers=n_layers)


# --------------------------------------------------------------------------- #
# fast path: embed every cluster once, then run the cheap head per example
# --------------------------------------------------------------------------- #
def cluster_embeddings(model: GeoGNN, packed) -> torch.Tensor:
    """Per-cluster graph embedding for the packed-all-clusters graph.

    Returns z [nC] for the 1-D-bottleneck GeoGNN, or h_graph [nC, H] for the FullHGNN ablation.
    Runs message passing + pooling exactly once over all clusters (the expensive part); the head is
    applied separately per example.  Differentiable end-to-end (gradients flow back through mp).
    """
    nf, ei, ef, batch, num_graphs = packed
    h = model._message_passing(nf, ei, ef)
    h_graph = model._pool(h, batch, num_graphs)         # [nC, H]
    if isinstance(model, FullHGNN):
        return h_graph                                  # [nC, H]
    return model.bottleneck(h_graph).squeeze(1)         # [nC]  (z)


def head_predict(model: GeoGNN, emb, cluster_id, n_scaled, frac) -> torch.Tensor:
    """Apply the prediction head to per-example (embedding, n_scaled, frac).

    `emb` is the cluster-indexed embedding from `cluster_embeddings`; `cluster_id`/`n_scaled`/`frac`
    are per-example tensors.  Mirrors GeoGNN.forward / FullHGNN.forward exactly so predictions match
    the model's own forward to numerical precision.
    """
    e_ex = emb[cluster_id]                               # [Nex] (z) or [Nex, H] (full-H)
    if isinstance(model, FullHGNN):
        head_in = torch.cat(
            [e_ex, n_scaled.unsqueeze(1).to(e_ex.dtype), frac.unsqueeze(1).to(e_ex.dtype)], dim=1
        )
    else:
        head_in = torch.stack([e_ex, n_scaled.to(e_ex.dtype), frac.to(e_ex.dtype)], dim=1)
    return model.head(head_in).squeeze(1)


@torch.no_grad()
def evaluate_mae_fast(model: GeoGNN, packed, ds: dict, idx: np.ndarray) -> float:
    """MAE (eV) over example rows `idx` using the fast (embed-once) path."""
    idx = np.asarray(idx, dtype=np.int64)
    if idx.size == 0:
        return float("nan")
    model.eval()
    emb = cluster_embeddings(model, packed)
    cid = torch.as_tensor(ds["cluster_id"][idx], dtype=torch.long)
    n_scaled = torch.as_tensor(ds["n"][idx].astype(np.float32) / M.N_SCALE)
    frac = torch.as_tensor(ds["frac"][idx].astype(np.float32))
    pred = head_predict(model, emb, cid, n_scaled, frac)
    y = labels_for(ds, idx)
    return float(torch.mean(torch.abs(pred - y)).item())


# --------------------------------------------------------------------------- #
# training
# --------------------------------------------------------------------------- #
@dataclass
class TrainHistory:
    train_loss: list[float] = field(default_factory=list)   # MSE per epoch
    val_mae: list[float] = field(default_factory=list)      # eV
    best_val_mae: float = float("inf")
    best_epoch: int = -1
    stopped_epoch: int = -1


def _split_indices(ds: dict, mask: np.ndarray):
    """Return (train_idx, val_idx) flat example indices: masked examples partitioned by cluster split.

    `mask` selects which flat examples are eligible at all (e.g. n<=20 for the extrap experiment).
    Within the mask, an example is a train example iff its cluster's split==0, val iff split==1.
    """
    mask = np.asarray(mask, dtype=bool)
    split = ds["split"]
    ex_split = split[ds["cluster_id"]]          # per-example split via its cluster
    train_idx = np.flatnonzero(mask & (ex_split == 0))
    val_idx = np.flatnonzero(mask & (ex_split == 1))
    return train_idx, val_idx


@torch.no_grad()
def evaluate_mae(model: GeoGNN, ds: dict, idx: np.ndarray, batch_size: int = 8192) -> float:
    """Mean absolute error (eV) of the model over the flat example rows in `idx`."""
    idx = np.asarray(idx, dtype=np.int64)
    if idx.size == 0:
        return float("nan")
    model.eval()
    abs_err_sum = 0.0
    for start in range(0, idx.size, batch_size):
        chunk = idx[start:start + batch_size]
        batch = make_batch(ds, chunk)
        pred = model(batch)
        y = labels_for(ds, chunk)
        abs_err_sum += float(torch.sum(torch.abs(pred - y)).item())
    return abs_err_sum / idx.size


def train_model(
    ds: dict,
    mask: np.ndarray,
    *,
    full_h: bool = False,
    hidden: int = M.H_DEFAULT,
    n_layers: int = 3,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    max_epochs: int = 150,
    batch_size: int = 8192,
    patience: int = 20,
    seed: int = 0,
    device: str = "cpu",
    verbose: bool = False,
):
    """Train a GeoGNN (or full-H variant) on the masked train examples; early-stop on val MAE.

    Parameters
    ----------
    ds : dataset dict (from data.build_dataset / load_dataset).
    mask : bool array over flat examples; the train/val split inside the mask follows ds['split'].
    full_h : use the full-H-head ablation variant instead of the 1-D bottleneck.

    Returns (model, history) where `model` holds the best-val-MAE weights (restored).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_idx, val_idx = _split_indices(ds, mask)
    if train_idx.size == 0:
        raise ValueError("empty train split for the given mask")

    model = build_model(full_h=full_h, hidden=hidden, n_layers=n_layers).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()

    # Pack all cluster graphs once: message passing runs once per epoch over this big graph (the
    # expensive part), then the cheap head runs per example.  Identical maths to per-example forward
    # but ~20x faster because clusters are not re-encoded per example.
    packed = pack_all_clusters(ds, device=device)
    train_cid = torch.as_tensor(ds["cluster_id"][train_idx], dtype=torch.long, device=device)
    train_ns = torch.as_tensor(ds["n"][train_idx].astype(np.float32) / M.N_SCALE, device=device)
    train_fr = torch.as_tensor(ds["frac"][train_idx].astype(np.float32), device=device)
    train_y = labels_for(ds, train_idx).to(device)

    history = TrainHistory()
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    rng = np.random.default_rng(seed)
    n_train = train_idx.size

    # Two paths.  full_batch=True (batch_size None or >= n_train): one mp forward over all clusters
    # per epoch (the embed-once trick) + a single Adam step — cheap per epoch but many epochs to
    # converge.  Otherwise minibatched SGD where each step packs only the batch's clusters via
    # make_batch (sample-efficient: converges in far fewer epochs).
    full_batch = batch_size is None or batch_size >= n_train

    epochs_since_improve = 0
    for epoch in range(max_epochs):
        model.train()
        if full_batch:
            opt.zero_grad()
            emb = cluster_embeddings(model, packed)            # mp+pool once over all clusters
            pred = head_predict(model, emb, train_cid, train_ns, train_fr)
            loss = loss_fn(pred, train_y)
            loss.backward()
            opt.step()
            epoch_loss = float(loss.item())
        else:
            # Minibatched SGD: each step packs only the batch's clusters (make_batch dedupes), so mp
            # runs over a few hundred clusters per step, not all of them — sample-efficient and fast.
            perm = rng.permutation(train_idx)
            epoch_loss = 0.0
            seen = 0
            for start in range(0, perm.size, batch_size):
                chunk = perm[start:start + batch_size]
                batch = make_batch(ds, chunk).to(device)
                y = labels_for(ds, chunk).to(device)
                opt.zero_grad()
                pred = model(batch)
                loss = loss_fn(pred, y)
                loss.backward()
                opt.step()
                epoch_loss += float(loss.item()) * chunk.size
                seen += chunk.size
            epoch_loss /= max(seen, 1)
        history.train_loss.append(epoch_loss)

        vmae = evaluate_mae_fast(model, packed, ds, val_idx)
        history.val_mae.append(vmae)

        improved = vmae < history.best_val_mae - 1e-6
        if improved:
            history.best_val_mae = vmae
            history.best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            epochs_since_improve = 0
        else:
            epochs_since_improve += 1

        if verbose:
            print(f"epoch {epoch:3d}  mse={epoch_loss:.5f}  val_mae={vmae:.5f}  "
                  f"best={history.best_val_mae:.5f}")

        if epochs_since_improve >= patience:
            history.stopped_epoch = epoch
            break
    else:
        history.stopped_epoch = max_epochs - 1

    model.load_state_dict(best_state)
    return model, history
