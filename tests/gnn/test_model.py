# tests/gnn/test_model.py
"""TDD for the GeoGNN message-passing surrogate (okmc_reverse.gnn.model).

These tests are written first.  They assert the core architectural contracts:
  * forward runs on a tiny hand-built batch and returns one E_pred per example (right shape);
  * Permutation invariance — relabel a graph's node order (and remap its edges) and the predicted
    E for the same (n, frac) is unchanged within 1e-4 (sum aggregation + mean/sum pooling);
  * Size-extensivity — the model runs on a graph larger than any in the tiny batch with no shape
    error (no fixed node/edge counts);
  * embed_z returns a finite scalar for a single cluster graph.
"""
import numpy as np
import torch

from okmc_reverse.gnn import model as M


def _make_graph(n_nodes, edges, n, frac, seed=0):
    """A hand-built graph record. `edges` = list of (src, dst, is_1nn) directed bonds."""
    rng = np.random.default_rng(seed)
    node_feat = rng.uniform(0.0, 1.0, size=(n_nodes, 2)).astype(np.float64)
    if edges:
        edge_index = np.asarray([(s, d) for (s, d, _) in edges], dtype=np.int64)
        edge_feat = np.asarray(
            [[1.0, 0.0] if is1 else [0.0, 1.0] for (_, _, is1) in edges], dtype=np.float64
        )
    else:
        edge_index = np.zeros((0, 2), dtype=np.int64)
        edge_feat = np.zeros((0, 2), dtype=np.float64)
    return {
        "node_feat": node_feat,
        "edge_index": edge_index,
        "edge_feat": edge_feat,
        "n": n,
        "frac": frac,
    }


def _tiny_batch():
    # graph A: 2 nodes, one bidirectional 1NN bond
    gA = _make_graph(2, [(0, 1, True), (1, 0, True)], n=2, frac=0.5, seed=1)
    # graph B: 3 nodes, a small mix of 1NN/2NN directed bonds
    gB = _make_graph(
        3, [(0, 1, True), (1, 0, True), (1, 2, False), (2, 1, False)], n=3, frac=0.25, seed=2
    )
    return [gA, gB]


def test_forward_shape():
    torch.manual_seed(0)
    net = M.GeoGNN()
    batch = M.collate_examples(_tiny_batch())
    out = net(batch)
    assert out.shape == (2,)  # one E_pred per example/graph
    assert torch.all(torch.isfinite(out))


def test_permutation_invariance():
    torch.manual_seed(0)
    net = M.GeoGNN().eval()

    # base graph: 3 nodes with mixed bonds
    base = _make_graph(
        3, [(0, 1, True), (1, 0, True), (1, 2, False), (2, 1, False), (0, 2, False)],
        n=5, frac=0.4, seed=7,
    )

    # a node permutation perm: new_index = perm_position; build inverse mapping old->new
    perm = np.array([2, 0, 1])  # old node i goes to new position perm[i]
    inv = np.empty_like(perm)
    inv[perm] = np.arange(len(perm))
    # permuted node features: row at new position p holds old node inv[p]
    perm_node_feat = base["node_feat"][inv]
    # remap each edge (s, d) -> (perm[s], perm[d])
    ei = base["edge_index"]
    perm_edge_index = np.stack([perm[ei[:, 0]], perm[ei[:, 1]]], axis=1)
    permuted = {
        "node_feat": perm_node_feat,
        "edge_index": perm_edge_index,
        "edge_feat": base["edge_feat"].copy(),
        "n": base["n"],
        "frac": base["frac"],
    }

    with torch.no_grad():
        e_base = net(M.collate_examples([base]))
        e_perm = net(M.collate_examples([permuted]))
    assert torch.allclose(e_base, e_perm, atol=1e-4), (e_base, e_perm)

    # the bottleneck z itself must also be permutation-invariant
    z_base = net.embed_z(base)
    z_perm = net.embed_z(permuted)
    assert abs(z_base - z_perm) < 1e-4


def test_size_extensivity():
    torch.manual_seed(0)
    net = M.GeoGNN().eval()
    # a graph larger than any in the tiny batch (which max out at 3 nodes)
    n_big = 30
    edges = []
    for i in range(n_big - 1):
        edges.append((i, i + 1, True))
        edges.append((i + 1, i, True))
    big = _make_graph(n_big, edges, n=30, frac=0.6, seed=11)
    with torch.no_grad():
        out = net(M.collate_examples([big]))
    assert out.shape == (1,)
    assert torch.all(torch.isfinite(out))


def test_size_extensivity_mixed_batch():
    # a single batch that mixes tiny graphs with a much larger one must still work
    torch.manual_seed(0)
    net = M.GeoGNN().eval()
    tiny = _tiny_batch()
    edges = []
    for i in range(24):
        edges.append((i, i + 1, i % 2 == 0))
        edges.append((i + 1, i, i % 2 == 0))
    big = _make_graph(25, edges, n=25, frac=0.8, seed=13)
    batch = M.collate_examples(tiny + [big])
    with torch.no_grad():
        out = net(batch)
    assert out.shape == (3,)
    assert torch.all(torch.isfinite(out))


def test_embed_z_finite_scalar():
    torch.manual_seed(0)
    net = M.GeoGNN().eval()
    g = _make_graph(4, [(0, 1, True), (1, 2, True), (2, 3, False), (3, 0, False)], n=4, frac=0.5, seed=3)
    z = net.embed_z(g)
    assert isinstance(z, float)
    assert np.isfinite(z)


def test_isolated_node_graph_runs():
    # an edgeless graph (e.g. a single vacant node with no in-cluster neighbors) must not crash
    torch.manual_seed(0)
    net = M.GeoGNN().eval()
    g = _make_graph(1, [], n=2, frac=1.0, seed=5)
    with torch.no_grad():
        out = net(M.collate_examples([g]))
    assert out.shape == (1,)
    assert torch.all(torch.isfinite(out))
    assert np.isfinite(net.embed_z(g))
