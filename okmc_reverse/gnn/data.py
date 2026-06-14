# okmc_reverse/gnn/data.py
"""GNN training-dataset builder from the real DFT-calibrated H-binding oracle.

For each sampled vacancy cluster we build one graph:
  * nodes   = the cluster's vacant sites (sorted for a deterministic node order);
  * node_feat[i] = [z1_i/8, z2_i/6] — the vacancy's vacant 1NN/2NN coordination *fractions*;
  * edges   = directed (i->j) for every ordered pair whose site_j is a 1NN or 2NN of site_i,
              with edge_feat = [1,0] for a 1NN bond, [0,1] for a 2NN bond.

Labels come straight from the calibrated oracle (artifacts/p7_oracle_calibration.npz):
  M       = min(SM.cluster_capacity(cluster), 23)   # de-trapping spectrum length (ODE-size cap)
  seq     = detrap_from_binding(incremental_binding(cluster, M, params))   # E_d for m = 1..M
  example = (cluster_id, n, m, frac = m/M, label = E_d(m)) for m = 1..M.

Splits:
  * an 80/10/10 train/val/test split by cluster (seeded) so no cluster's examples span splits;
  * a separate extrapolation mask is_extrap = (n > 20) so a model can train on n<=20 and test on
    n = 21..40 — the size-extrapolation gate.

The per-cluster 5-D feature_vector (lambda, kappa2, f_coord, angle_mean, angle_var) is stored for
later τ distillation. save_dataset writes a single npz (object arrays for the ragged graph lists).
"""
from __future__ import annotations
from pathlib import Path

import numpy as np

from ..geometry import lattice as L
from ..geometry import sampler as S
from ..geometry import features as F
from ..energy_model import site_model as SM

# Sampling grid: n = 2..40, eta sweeping ramified->compact.
N_VALUES = list(range(2, 41))
ETA_VALUES = [-2, -1, 0, 1, 2, 3, 4]

# De-trapping spectrum cap (ODE size); matches the GNN m-sequence length cap.
M_CAP = 23
# Size beyond which a cluster is held out for the extrapolation test (train n<=20, test n=21..40).
EXTRAP_N = 20

FEATURE_NAMES = ["lambda", "kappa2", "f_coord", "angle_mean", "angle_var"]

# Calibrated-oracle parameter artifact (the real DFT-anchored fit).
_ORACLE_NPZ = Path(__file__).resolve().parents[2] / "artifacts" / "p7_oracle_calibration.npz"


def load_oracle_params(path: str | None = None) -> SM.OracleParams:
    """Load the calibrated 6-vector oracle params from the p7 calibration artifact."""
    p = Path(path) if path is not None else _ORACLE_NPZ
    with np.load(str(p), allow_pickle=True) as d:
        vec = np.asarray(d["params"], dtype=float)
    return SM.OracleParams.from_vec(vec)


def _node_features(sites, cs) -> np.ndarray:
    """Per-node [z1/8, z2/6] vacant-coordination fractions for an ordered site list."""
    feat = np.empty((len(sites), 2), dtype=float)
    for i, s in enumerate(sites):
        z1 = sum(1 for nb in L.neighbors(s, 1) if nb in cs)
        z2 = sum(1 for nb in L.neighbors(s, 2) if nb in cs)
        feat[i, 0] = z1 / 8.0
        feat[i, 1] = z2 / 6.0
    return feat


def _edges(sites):
    """Directed (i->j) edges for 1NN/2NN site pairs, with [1,0]/[0,1] shell one-hot edge feats."""
    index = {s: i for i, s in enumerate(sites)}
    cs = set(sites)
    ei: list[tuple[int, int]] = []
    ef: list[tuple[float, float]] = []
    for i, s in enumerate(sites):
        for nb in L.neighbors(s, 1):
            if nb in cs:
                ei.append((i, index[nb]))
                ef.append((1.0, 0.0))
        for nb in L.neighbors(s, 2):
            if nb in cs:
                ei.append((i, index[nb]))
                ef.append((0.0, 1.0))
    edge_index = np.asarray(ei, dtype=np.int64).reshape(-1, 2)
    edge_feat = np.asarray(ef, dtype=float).reshape(-1, 2)
    return edge_index, edge_feat


def build_dataset(rng_seed: int = 0, per_cell: int = 40, oracle_path: str | None = None) -> dict:
    """Build the graph dataset + real-oracle labels over uniquely-sampled clusters (n=2..40).

    Returns a dict with ragged per-cluster graph lists (node_feat / edge_index / edge_feat),
    flat per-example arrays (cluster_id / n / m / frac / label), per-cluster split / is_extrap /
    n / 5-D feature matrix, and the list of clusters (for tests / re-derivation).
    """
    params = load_oracle_params(oracle_path)
    rng = np.random.default_rng(rng_seed)

    samples = S.sample_clusters(N_VALUES, ETA_VALUES, per_cell=per_cell, rng=rng)

    clusters: list[frozenset] = []
    node_feat: list[np.ndarray] = []
    edge_index: list[np.ndarray] = []
    edge_feat: list[np.ndarray] = []
    cluster_n: list[int] = []
    cluster_features: list[list[float]] = []

    ex_cluster_id: list[int] = []
    ex_n: list[int] = []
    ex_m: list[int] = []
    ex_frac: list[float] = []
    ex_label: list[float] = []

    for cid, rec in enumerate(samples):
        cl = rec["cluster"]
        n = rec["n"]
        sites = sorted(cl)                      # deterministic node order
        cs = set(sites)

        clusters.append(cl)
        node_feat.append(_node_features(sites, cs))
        ei, ef = _edges(sites)
        edge_index.append(ei)
        edge_feat.append(ef)
        cluster_n.append(n)

        fv = F.feature_vector(cl)
        cluster_features.append([fv[k] for k in FEATURE_NAMES])

        # Real-oracle de-trapping spectrum, length M = min(capacity, cap).
        M = min(SM.cluster_capacity(cl), M_CAP)
        eb = SM.incremental_binding(cl, M, params)
        seq = np.array([SM.detrap_from_binding(e) for e in eb], dtype=float)
        for m in range(1, M + 1):
            ex_cluster_id.append(cid)
            ex_n.append(n)
            ex_m.append(m)
            ex_frac.append(m / M)
            ex_label.append(seq[m - 1])

    n_clusters = len(clusters)
    cluster_n_arr = np.asarray(cluster_n, dtype=np.int64)
    split = _cluster_split(n_clusters, rng_seed)
    is_extrap = (cluster_n_arr > EXTRAP_N).astype(np.int64)

    return {
        # ragged graph lists (one entry per cluster)
        "node_feat": node_feat,
        "edge_index": edge_index,
        "edge_feat": edge_feat,
        "clusters": clusters,
        # per-cluster arrays
        "cluster_n": cluster_n_arr,
        "cluster_features": np.asarray(cluster_features, dtype=float),
        "feature_names": list(FEATURE_NAMES),
        "split": split,                      # 0=train, 1=val, 2=test (per cluster)
        "is_extrap": is_extrap,              # 1 iff n>20 (per cluster)
        # flat example arrays
        "cluster_id": np.asarray(ex_cluster_id, dtype=np.int64),
        "n": np.asarray(ex_n, dtype=np.int64),
        "m": np.asarray(ex_m, dtype=np.int64),
        "frac": np.asarray(ex_frac, dtype=float),
        "label": np.asarray(ex_label, dtype=float),
        # counts
        "n_clusters": n_clusters,
        "n_examples": len(ex_cluster_id),
    }


def _cluster_split(n_clusters: int, seed: int) -> np.ndarray:
    """Seeded 80/10/10 train/val/test split assigned by cluster (no cluster spans splits)."""
    rng = np.random.default_rng(seed + 12345)
    perm = rng.permutation(n_clusters)
    n_train = int(round(0.8 * n_clusters))
    n_val = int(round(0.1 * n_clusters))
    split = np.full(n_clusters, 2, dtype=np.int64)   # default: test
    split[perm[:n_train]] = 0                        # train
    split[perm[n_train:n_train + n_val]] = 1         # val
    return split


def save_dataset(path: str, ds: dict | None = None, **build_kwargs) -> str:
    """Write the dataset to `path` as a single npz (object arrays for the ragged graph lists).

    If `ds` is None the dataset is built first with **build_kwargs.
    """
    if ds is None:
        ds = build_dataset(**build_kwargs)

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    def _obj(lst):
        arr = np.empty(len(lst), dtype=object)
        for i, v in enumerate(lst):
            arr[i] = np.asarray(v)
        return arr

    np.savez(
        str(out),
        # ragged graph object arrays
        node_feat=_obj(ds["node_feat"]),
        edge_index=_obj(ds["edge_index"]),
        edge_feat=_obj(ds["edge_feat"]),
        # flat example arrays
        cluster_id=ds["cluster_id"],
        n=ds["n"],
        m=ds["m"],
        frac=ds["frac"],
        label=ds["label"],
        # per-cluster arrays
        split=ds["split"],
        is_extrap=ds["is_extrap"],
        cluster_n=ds["cluster_n"],
        cluster_features=ds["cluster_features"],
        feature_names=np.asarray(ds["feature_names"], dtype=object),
        # counts / metadata
        n_clusters=np.int64(ds["n_clusters"]),
        n_examples=np.int64(ds["n_examples"]),
    )
    return str(out)
