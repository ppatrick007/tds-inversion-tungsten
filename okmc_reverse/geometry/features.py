# okmc_reverse/geometry/features.py
"""Dimensionless geometric descriptors of a vacancy cluster.

All features are intensive ratios / normalised quantities so they are defined identically at any
cluster size n — the property that lets the distilled descriptor τ extrapolate.
"""
from __future__ import annotations
from functools import lru_cache
import numpy as np

from . import lattice as L


def gyration_eigs(cluster) -> np.ndarray:
    """Eigenvalues of the gyration tensor (nm^2), descending (λ1 ≥ λ2 ≥ λ3)."""
    pts = np.array([L.to_cart(s) for s in cluster], dtype=float)
    if len(pts) == 1:
        return np.zeros(3)
    pc = pts - pts.mean(axis=0)
    g = (pc.T @ pc) / len(pts)
    ev = np.linalg.eigvalsh(g)            # ascending
    return ev[::-1]


def rg(cluster) -> float:
    """Radius of gyration (nm)."""
    return float(np.sqrt(gyration_eigs(cluster).sum()))


def kappa2(cluster) -> float:
    """Relative shape anisotropy ∈ [0, 1]: 0 spherical, 1 linear."""
    ev = gyration_eigs(cluster)
    s = ev.sum()
    if s <= 0:
        return 0.0
    num = ev[0] * ev[1] + ev[1] * ev[2] + ev[2] * ev[0]
    return float(1.0 - 3.0 * num / (s * s))


def _greedy_compact(n: int) -> frozenset:
    """Deterministic max-compactness cluster of size n.

    Greedy: add the boundary candidate with the highest attachment coordination Δq. Ties are
    broken deterministically — prefer the most central site (smallest summed |coord|), then by a
    total order on the signed coordinates — so the result is reproducible across runs and platforms
    with no reliance on set/hash iteration order. NOTE: not cached; rg_min(n) caches its radius.
    """
    cluster = {(0, 0, 0)}
    while len(cluster) < n:
        cands = set()
        for s in cluster:
            for nb in L.neighbors(s, 1):
                if nb not in cluster:
                    cands.add(nb)

        def score(c):
            q = sum(1 for nb in L.neighbors(c, 1) if nb in cluster)
            q += 0.5 * sum(1 for nb in L.neighbors(c, 2) if nb in cluster)
            return (q, -(abs(c[0]) + abs(c[1]) + abs(c[2])), c[0], c[1], c[2])

        cluster.add(max(cands, key=score))
    return frozenset(cluster)


@lru_cache(maxsize=64)
def rg_min(n: int) -> float:
    """Radius of gyration of the most-compact size-n cluster (the compactness reference)."""
    return rg(_greedy_compact(n))


def lambda_compactness(cluster) -> float:
    """Compactness ratio Rg_min(n)/Rg ∈ (0, 1]; 1 for the most-compact shape, smaller as it spreads."""
    n = len(cluster)
    r = rg(cluster)
    if r <= 0:
        return 1.0
    return float(rg_min(n) / r)


def vacant_coord_fraction(cluster) -> float:
    """Mean vacant 1NN coordination fraction (z1/8) over the cluster's sites."""
    cs = set(cluster)
    fr = [sum(1 for nb in L.neighbors(s, 1) if nb in cs) / 8.0 for s in cluster]
    return float(np.mean(fr))


def _angle_moments(cluster) -> tuple[float, float]:
    """Mean and variance of cos(angle) between pairs of 1NN bond vectors sharing a site."""
    cs = set(cluster)
    coss = []
    for s in cluster:
        bonds = [np.asarray(nb, float) - np.asarray(s, float)
                 for nb in L.neighbors(s, 1) if nb in cs]
        for i in range(len(bonds)):
            for j in range(i + 1, len(bonds)):
                a, b = bonds[i], bonds[j]
                coss.append(float(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    if not coss:
        return 0.0, 0.0
    return float(np.mean(coss)), float(np.var(coss))


def feature_vector(cluster) -> dict:
    """All dimensionless features as a stable-keyed dict (input to the tau distillation)."""
    am, av = _angle_moments(cluster)
    return {
        "lambda": lambda_compactness(cluster),
        "kappa2": kappa2(cluster),
        "f_coord": vacant_coord_fraction(cluster),
        "angle_mean": am,
        "angle_var": av,
    }
