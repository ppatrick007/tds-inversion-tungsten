# okmc_reverse/energy_model/site_model.py
"""Local face-slot bond-count incremental-binding oracle.

H binds at the vacancy cluster's *external ⟨100⟩ faces*: each vacancy has six ⟨100⟩ faces (the NN2
axis directions); a face whose across-site is empty (not another cluster vacancy) is *external* and
hosts up to two H (the tetrahedral pair), so an isolated monovacancy offers 6*2 = 12 H slots —
matching the DFT capacity. Faces shared with a neighbouring cluster vacancy are *internal* and host
no H, so capacity per vacancy falls as the cluster compacts (the observed 12 -> ~2 H/vacancy trend).

H atoms fill greedily: the m-th H takes the still-open vacancy with the highest *effective* binding
(a geometry-set base minus non-additive crowding penalties for H already at that vacancy and at its
1NN-neighbour vacancies). Every term is local, so the oracle is size-extensive — defined for any
cluster size with no new parameters (the extrapolation basis past the n<=15 DFT range).
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from ..forward.physics import EH_MIGRATION
from ..geometry import lattice as L

N_PARAMS = 6


@dataclass(frozen=True)
class OracleParams:
    c0: float   # base offset
    c1: float   # weight on vacant 1NN fraction z1/8
    c2: float   # weight on vacant 2NN fraction z2/6
    c3: float   # weight on curvature proxy
    c4: float   # same-vacancy H crowding penalty
    c5: float   # neighbour-vacancy H crowding penalty

    def to_vec(self) -> np.ndarray:
        return np.array([self.c0, self.c1, self.c2, self.c3, self.c4, self.c5], float)

    @staticmethod
    def from_vec(v) -> "OracleParams":
        return OracleParams(*[float(x) for x in v])


def _z(s: L.Site, cluster: set, shell: int) -> int:
    return sum(1 for nb in L.neighbors(s, shell) if nb in cluster)


def _curvature(s: L.Site, cluster: set) -> float:
    """Signed curvature proxy ∈ [-1, 1] from integer lattice coordinates only (no fit).

    Direction from the cluster centroid to the vacancy, dotted with the mean direction to its
    vacant 1NN neighbours, normalised. Convex tips → +; concave pockets → −. Purely geometric.
    """
    cs = cluster
    centroid = np.mean([np.asarray(p, float) for p in cs], axis=0)
    out = np.asarray(s, float) - centroid
    nbs = [np.asarray(nb, float) - np.asarray(s, float)
           for nb in L.neighbors(s, 1) if nb in cs]
    if not nbs or np.linalg.norm(out) < 1e-9:
        return 0.0
    mean_nb = np.mean(nbs, axis=0)
    if np.linalg.norm(mean_nb) < 1e-9:
        return 0.0
    c = float(out @ mean_nb) / (np.linalg.norm(out) * np.linalg.norm(mean_nb))
    return float(np.clip(-c, -1.0, 1.0))


def _vacancy_capacity(v: L.Site, cluster: set) -> int:
    """H capacity of a vacancy = 2 per external ⟨100⟩ face (across-site empty)."""
    ext = sum(1 for d in L.NN2 if (v[0] + d[0], v[1] + d[1], v[2] + d[2]) not in cluster)
    return 2 * ext


def cluster_capacity(cluster) -> int:
    """Total H capacity of the cluster (sum of external-face slots). Monovacancy → 12."""
    cs = set(cluster)
    return sum(_vacancy_capacity(v, cs) for v in cs)


def _site_base(v: L.Site, cluster: set, p: OracleParams) -> float:
    return (p.c0
            + p.c1 * (_z(v, cluster, 1) / 8.0)
            + p.c2 * (_z(v, cluster, 2) / 6.0)
            + p.c3 * _curvature(v, cluster))


def incremental_binding(cluster, m_max: int, params: OracleParams) -> np.ndarray:
    """Incremental binding energies E_b(m), m = 1..m_max, on a fixed cluster geometry.

    Greedy fill across external-face H slots: the m-th H takes the still-open vacancy with the
    highest effective binding (base − crowding from H already at that vacancy and its 1NN-neighbour
    vacancies). Ties are broken by a deterministic total order on coordinates. If m_max exceeds the
    cluster's total face capacity (does not occur for the real DFT m_max, which is always ≤ the
    geometric capacity), the pool reopens to all vacancies with the crowding penalty still applied,
    so the sequence stays consistent.
    """
    cs = set(cluster)
    p = params
    base = {v: _site_base(v, cs, p) for v in cs}
    cap = {v: _vacancy_capacity(v, cs) for v in cs}
    nH = {v: 0 for v in cs}
    seq = []
    for _ in range(int(m_max)):
        pool = [v for v in cs if nH[v] < cap[v]] or list(cs)

        def eff(v):
            nn = sum(nH[w] for w in L.neighbors(v, 1) if w in cs)
            return base[v] - p.c4 * nH[v] - p.c5 * nn

        v = max(pool, key=lambda vv: (eff(vv), vv))   # deterministic total-order tiebreak
        nn = sum(nH[w] for w in L.neighbors(v, 1) if w in cs)
        seq.append(base[v] - p.c4 * nH[v] - p.c5 * nn)
        nH[v] += 1
    return np.asarray(seq, float)


def detrap_from_binding(eb: float) -> float:
    """De-trapping energy = binding + H migration barrier (repo convention)."""
    return float(eb) + EH_MIGRATION
