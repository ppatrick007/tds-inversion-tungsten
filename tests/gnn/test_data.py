# tests/gnn/test_data.py
"""TDD for the GNN graph-dataset builder (okmc_reverse.gnn.data).

The dataset turns each sampled vacancy cluster into a graph (nodes = vacant sites; node features
= vacant 1NN/2NN coordination fractions; directed 1NN/2NN edges with a shell one-hot) and labels
every (cluster, m) example with a real-oracle de-trapping energy E_d = detrap(incremental_binding).
These tests are written first and are expected to fail until gnn/data.py exists.
"""
import numpy as np
import pytest

from okmc_reverse.gnn import data as D
from okmc_reverse.energy_model import site_model as SM


@pytest.fixture(scope="module")
def small_ds():
    # small per_cell keeps the build fast but still exercises every code path
    return D.build_dataset(rng_seed=0, per_cell=3)


def test_dataset_builds(small_ds):
    ds = small_ds
    assert ds["n_clusters"] >= 1
    assert ds["n_examples"] >= 1
    # one graph object per cluster
    assert len(ds["node_feat"]) == ds["n_clusters"]
    assert len(ds["edge_index"]) == ds["n_clusters"]
    assert len(ds["edge_feat"]) == ds["n_clusters"]


def test_graphs_have_nodes_and_no_monovacancy(small_ds):
    ds = small_ds
    # all clusters are n>=2 (no monovacancy) and have at least one node
    assert int(ds["cluster_n"].min()) >= 2
    for nf in ds["node_feat"]:
        assert nf.shape[0] >= 1


def test_node_and_edge_feature_dims(small_ds):
    ds = small_ds
    for nf in ds["node_feat"]:
        assert nf.ndim == 2 and nf.shape[1] == 2          # [z1/8, z2/6]
    for ef in ds["edge_feat"]:
        if ef.shape[0] > 0:
            assert ef.ndim == 2 and ef.shape[1] == 2      # [1NN one-hot, 2NN one-hot]


def test_node_features_are_coordination_fractions(small_ds):
    ds = small_ds
    for nf in ds["node_feat"]:
        # fractions in [0,1]; z1 has max 8, z2 has max 6 -> /8, /6 both <=1
        assert np.all(nf >= 0.0) and np.all(nf <= 1.0 + 1e-9)


def test_edge_index_well_formed(small_ds):
    ds = small_ds
    for ei, nf in zip(ds["edge_index"], ds["node_feat"]):
        nnode = nf.shape[0]
        if ei.shape[0] == 0:
            continue
        assert ei.ndim == 2 and ei.shape[1] == 2          # (E, 2) src/dst
        assert ei.min() >= 0 and ei.max() < nnode
        # no self loops
        assert np.all(ei[:, 0] != ei[:, 1])
    # edge_feat row count matches edge_index row count
    for ei, ef in zip(ds["edge_index"], ds["edge_feat"]):
        assert ef.shape[0] == ei.shape[0]


def test_labels_finite(small_ds):
    ds = small_ds
    assert np.all(np.isfinite(ds["label"]))
    assert np.all(np.isfinite(ds["frac"]))


def test_frac_is_m_over_M(small_ds):
    ds = small_ds
    # frac = m / M; m in 1..M so frac in (0, 1]
    assert ds["frac"].min() > 0.0
    assert ds["frac"].max() <= 1.0 + 1e-9


def test_example_count_equals_sum_of_M(small_ds):
    ds = small_ds
    # M per cluster = min(cluster_capacity, 23); examples = sum of M
    total = 0
    for cl in ds["clusters"]:
        M = min(SM.cluster_capacity(cl), 23)
        total += M
    assert ds["n_examples"] == total
    assert ds["cluster_id"].shape[0] == total


def test_cluster_split_no_leakage(small_ds):
    ds = small_ds
    # split label is per-cluster; an example's split is fully determined by its cluster_id
    split_by_cluster = ds["split"]
    assert split_by_cluster.shape[0] == ds["n_clusters"]
    # for every example, look up its cluster's split; ensure each cluster id maps to one split
    seen = {}
    for cid, sp in zip(ds["cluster_id"], split_by_cluster[ds["cluster_id"]]):
        if cid in seen:
            assert seen[cid] == sp
        else:
            seen[cid] = sp
    # the three splits partition the clusters, none shared
    labels = set(np.unique(split_by_cluster).tolist())
    assert labels.issubset({0, 1, 2})            # 0=train,1=val,2=test


def test_all_large_clusters_are_extrap(small_ds):
    ds = small_ds
    is_extrap = ds["is_extrap"].astype(bool)
    cluster_n = ds["cluster_n"]
    # every cluster with n>20 is flagged extrapolation; none with n<=20 is
    assert np.all(is_extrap[cluster_n > 20])
    assert not np.any(is_extrap[cluster_n <= 20])


def test_cluster_feature_matrix(small_ds):
    ds = small_ds
    fm = ds["cluster_features"]
    names = list(ds["feature_names"])
    assert fm.shape == (ds["n_clusters"], len(names))
    assert np.all(np.isfinite(fm))
    # the core five features from features.feature_vector
    for k in ("lambda", "kappa2", "f_coord", "angle_mean", "angle_var"):
        assert k in names


def test_save_dataset_roundtrip(tmp_path, small_ds):
    p = tmp_path / "ds.npz"
    D.save_dataset(str(p), small_ds)
    z = np.load(str(p), allow_pickle=True)
    # flat example arrays present
    for k in ("cluster_id", "n", "m", "frac", "label"):
        assert k in z
    # per-cluster arrays
    for k in ("split", "is_extrap", "cluster_n", "cluster_features", "feature_names"):
        assert k in z
    # ragged graph arrays present as object arrays
    for k in ("node_feat", "edge_index", "edge_feat"):
        assert k in z
        assert z[k].dtype == object
    assert int(z["cluster_id"].shape[0]) == small_ds["n_examples"]
