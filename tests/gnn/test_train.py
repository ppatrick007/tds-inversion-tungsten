# tests/gnn/test_train.py
"""TDD smoke tests for the GeoGNN training loop (okmc_reverse.gnn.train).

Fast, accuracy-free contracts on a tiny synthetic dataset (no I/O, no real oracle):
  * a short train run makes the training MSE decrease (the optimiser is wired correctly);
  * evaluate_mae returns a finite scalar with the right semantics;
  * make_batch / labels_for produce aligned shapes (one prediction per masked example);
  * the full-H ablation variant trains and predicts with the right output shape too.

These deliberately do not gate on accuracy — accuracy is measured by scripts/p7_gnn_train.py on the
real dataset, not here.
"""
import numpy as np
import torch

from okmc_reverse.gnn import train as T


def _tiny_dataset(seed=0):
    """A small hand-built dataset dict in the data.build_dataset shape.

    6 clusters (a chain graph each), split into 4 train / 1 val / 1 test by cluster; each cluster
    contributes a few (m, frac, label) examples.  Labels are a smooth function of (n, frac) so the
    model has something learnable.
    """
    rng = np.random.default_rng(seed)
    node_feat, edge_index, edge_feat = [], [], []
    cluster_n = []
    cid_l, n_l, m_l, frac_l, label_l = [], [], [], [], []

    n_clusters = 6
    ns = [2, 3, 4, 5, 6, 7]
    for c in range(n_clusters):
        nn_nodes = ns[c]
        nf = rng.uniform(0.0, 1.0, size=(nn_nodes, 2)).astype(np.float64)
        ei, ef = [], []
        for i in range(nn_nodes - 1):
            ei.append((i, i + 1)); ef.append((1.0, 0.0))
            ei.append((i + 1, i)); ef.append((1.0, 0.0))
        node_feat.append(nf)
        edge_index.append(np.asarray(ei, dtype=np.int64).reshape(-1, 2))
        edge_feat.append(np.asarray(ef, dtype=float).reshape(-1, 2))
        cluster_n.append(nn_nodes)

        M = 4
        for m in range(1, M + 1):
            frac = m / M
            # smooth learnable target
            label = 1.0 + 0.3 * nn_nodes / 7.0 - 0.5 * frac
            cid_l.append(c); n_l.append(nn_nodes); m_l.append(m)
            frac_l.append(frac); label_l.append(label)

    split = np.array([0, 0, 0, 0, 1, 2], dtype=np.int64)  # 4 train, 1 val, 1 test (by cluster)
    cluster_n = np.asarray(cluster_n, dtype=np.int64)
    return {
        "node_feat": node_feat,
        "edge_index": edge_index,
        "edge_feat": edge_feat,
        "cluster_id": np.asarray(cid_l, dtype=np.int64),
        "n": np.asarray(n_l, dtype=np.int64),
        "m": np.asarray(m_l, dtype=np.int64),
        "frac": np.asarray(frac_l, dtype=float),
        "label": np.asarray(label_l, dtype=float),
        "split": split,
        "is_extrap": (cluster_n > 20).astype(np.int64),
        "cluster_n": cluster_n,
        "cluster_features": np.zeros((n_clusters, 5), dtype=float),
        "feature_names": ["lambda", "kappa2", "f_coord", "angle_mean", "angle_var"],
        "n_clusters": n_clusters,
        "n_examples": len(cid_l),
    }


def test_make_batch_and_labels_aligned():
    ds = _tiny_dataset()
    idx = np.arange(8, dtype=np.int64)  # 8 examples from clusters 0,1 (4 each)
    batch = T.make_batch(ds, idx)
    y = T.labels_for(ds, idx)
    # make_batch dedupes shared cluster graphs: 8 examples -> 2 unique graphs, one graph_id per ex
    assert batch.num_graphs == 2
    assert batch.graph_id.shape == (8,)
    assert y.shape == (8,)
    net = T.build_model()
    out = net(batch)
    assert out.shape == (8,)  # still one prediction per example
    assert torch.all(torch.isfinite(out))


def test_dedup_batch_matches_per_example_collate():
    """make_batch's deduped packing must give identical predictions to per-example collate."""
    from okmc_reverse.gnn import model as Mod
    ds = _tiny_dataset()
    idx = np.arange(ds["n_examples"], dtype=np.int64)
    torch.manual_seed(0)
    net = T.build_model().eval()
    b_dedup = T.make_batch(ds, idx)
    b_full = Mod.collate_examples(T._example_records(ds, idx))
    with torch.no_grad():
        p1 = net(b_dedup)
        p2 = net(b_full)
    assert torch.allclose(p1, p2, atol=1e-6), (p1, p2)
    assert p1.shape == (ds["n_examples"],)


def test_train_loss_decreases():
    ds = _tiny_dataset()
    mask = np.ones(ds["n_examples"], dtype=bool)
    model, hist = T.train_model(
        ds, mask, max_epochs=60, patience=60, lr=5e-3, batch_size=64, seed=0
    )
    assert len(hist.train_loss) >= 5
    # loss must trend down: late-epoch mean MSE well below the first epoch's
    first = hist.train_loss[0]
    last_mean = float(np.mean(hist.train_loss[-3:]))
    assert last_mean < first, (first, last_mean)
    # best val MAE recorded and finite
    assert np.isfinite(hist.best_val_mae)
    assert hist.best_epoch >= 0


def test_evaluate_mae_finite():
    ds = _tiny_dataset()
    mask = np.ones(ds["n_examples"], dtype=bool)
    model, _ = T.train_model(ds, mask, max_epochs=20, patience=20, batch_size=64, seed=1)
    test_idx = np.flatnonzero(ds["split"][ds["cluster_id"]] == 2)
    mae = T.evaluate_mae(model, ds, test_idx)
    assert np.isfinite(mae)
    assert mae >= 0.0


def test_full_h_variant_trains_and_predicts():
    ds = _tiny_dataset()
    mask = np.ones(ds["n_examples"], dtype=bool)
    model, hist = T.train_model(
        ds, mask, full_h=True, max_epochs=40, patience=40, lr=5e-3, batch_size=64, seed=0
    )
    assert isinstance(model, T.FullHGNN)
    first = hist.train_loss[0]
    last_mean = float(np.mean(hist.train_loss[-3:]))
    assert last_mean < first, (first, last_mean)
    idx = np.arange(8, dtype=np.int64)
    out = model(T.make_batch(ds, idx))
    assert out.shape == (8,)
    assert torch.all(torch.isfinite(out))


def test_reproducible_seed():
    ds = _tiny_dataset()
    mask = np.ones(ds["n_examples"], dtype=bool)
    m1, h1 = T.train_model(ds, mask, max_epochs=15, patience=15, batch_size=64, seed=42)
    m2, h2 = T.train_model(ds, mask, max_epochs=15, patience=15, batch_size=64, seed=42)
    assert np.allclose(h1.train_loss, h2.train_loss)
    assert np.isclose(h1.best_val_mae, h2.best_val_mae)
