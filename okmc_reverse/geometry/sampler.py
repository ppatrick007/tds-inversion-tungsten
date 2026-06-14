# okmc_reverse/geometry/sampler.py
"""Morphology-controlled connected vacancy-cluster growth and stratified sampling.

grow_cluster grows a connected cluster one 1NN site at a time; each candidate boundary site is
chosen with probability ∝ exp(eta·Δq), where Δq is the candidate's attachment coordination
(1NN count + ½·2NN count to the current cluster). eta sweeps morphology: eta ≪ 0 favours
low-coordination tips (ramified/dendritic), eta ≫ 0 favours high-coordination pockets (compact).
"""
from __future__ import annotations
import numpy as np

from . import lattice as L


def _delta_q(cand: L.Site, cluster: set) -> float:
    q = sum(1 for nb in L.neighbors(cand, 1) if nb in cluster)
    q += 0.5 * sum(1 for nb in L.neighbors(cand, 2) if nb in cluster)
    return q


def _boundary(cluster: set) -> list[L.Site]:
    cands = set()
    for s in cluster:
        for nb in L.neighbors(s, 1):
            if nb not in cluster:
                cands.add(nb)
    return list(cands)


def grow_cluster(n: int, eta: float, rng) -> frozenset:
    """Grow a connected n-vacancy cluster from the origin under morphology bias `eta`."""
    if n < 1:
        raise ValueError("n must be >= 1")
    cluster = {(0, 0, 0)}
    while len(cluster) < n:
        cands = _boundary(cluster)
        dq = np.array([_delta_q(c, cluster) for c in cands], dtype=float)
        w = np.exp(eta * (dq - dq.max()))          # shift for numerical stability
        w /= w.sum()
        cluster.add(cands[int(rng.choice(len(cands), p=w))])
    return frozenset(cluster)


def sample_clusters(n_values, eta_values, per_cell: int, rng) -> list[dict]:
    """Stratified sample over the (n, eta) grid, deduped to globally unique shapes.

    Returns dicts {cluster, n, eta}. Dedup is by canonical key across the whole (n, eta) grid, so
    every returned cluster is a distinct shape (no duplicate training graphs). The recorded `eta`
    is the *generating bias* of the cell that first produced the shape, not a guaranteed morphology
    label: for small n the shape space is tiny (e.g. n=4 has ~12 shapes), so whichever eta cell is
    visited first can exhaust it and later eta cells then contribute nothing. Consequently the
    realised count per cell may be << per_cell for small n, and downstream morphology splits (the
    leave-one-morphology-band-out test) must bin by measured geometry
    (features.kappa2 / features.lambda_compactness), not by this generating `eta`. eta still does
    its job where it matters — at large n, where the shape space is huge and each eta cell yields
    distinct, morphology-biased shapes.
    """
    seen: set = set()
    out: list[dict] = []
    for n in n_values:
        for eta in eta_values:
            for _ in range(per_cell):
                cl = grow_cluster(n, float(eta), rng)
                key = L.canonical(cl)
                if key in seen:
                    continue
                seen.add(key)
                out.append({"cluster": cl, "n": int(n), "eta": float(eta)})
    return out
