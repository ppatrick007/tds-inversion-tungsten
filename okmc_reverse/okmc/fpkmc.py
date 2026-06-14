"""First-passage KMC (walk-on-spheres) for the dilute fast mobile-H species.

A de-trapped H either re-traps at a nearby cluster or desorbs at a z-surface. The
absorbing outcome is purely geometric (harmonic measure), independent of D; D only
sets the negligible elapsed time. Grounding: Opplestrup & Bulatov, PRL 97 230602 (2006);
Donev et al., J. Comput. Phys. 230 (2011) 2946. Validated against explicit_hop_walk.

Performance: the per-step nearest-cluster search is numpy-vectorised over all clusters
(clusters are static during a single walk), which is algorithmically identical to a
per-cluster Python loop — same minimum-image distances, same ε-shell, same argmin — but
removes the O(N) interpreted inner loop that dominated dense runs.
"""
from __future__ import annotations
import numpy as np
from ..forward import physics
from .box import Box
from .cluster import VacancyCluster, cluster_radius_nm


# Walk-on-spheres absorption skin (nm). A WoS protective sphere shrinks to zero as
# the walker approaches an absorbing surface, so without an ε-shell the walker
# asymptotically pins itself just outside a capture sphere and never crosses d<=0
# (it would hit max_steps and be mis-counted as a desorption). Absorbing when the
# walker is within ε of a surface recovers the exact harmonic measure as ε->0; the
# re-trap fraction is stable across ε in [1e-6, 1e-3] nm (>=3 decades), far below the
# ~0.3 nm cluster radius and the 0.01 nm capture skin, so it introduces no bias.
_EPS_NM: float = 1.0e-6


def _random_unit(rng) -> np.ndarray:
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def _cluster_arrays(clusters):
    """Static per-walk position/capture-radius arrays (clusters do not move during a walk)."""
    n = len(clusters)
    cx = np.fromiter((c.x for c in clusters), float, n)
    cy = np.fromiter((c.y for c in clusters), float, n)
    cz = np.fromiter((c.z for c in clusters), float, n)
    radii = np.fromiter((cluster_radius_nm(c.n) for c in clusters), float, n)
    return cx, cy, cz, radii


def walk_on_spheres(start, clusters, box: Box, T: float, rng, *, max_steps: int = 100000):
    """Returns (outcome, idx, elapsed_s): ('trap', cluster_index, t) or ('desorb', -1, t)."""
    pos = np.asarray(start, float).copy()
    D = physics.h_diffusivity(T) * 1.0e6           # µm²/s -> nm²/s
    Lx, Ly, Lz = box.Lx, box.Ly, box.Lz
    lateral_cap = 0.5 * min(Lx, Ly)
    n = len(clusters)
    if n:
        cx, cy, cz, radii = _cluster_arrays(clusters)
    t = 0.0
    for _ in range(max_steps):
        if n:
            dx = cx - pos[0]; dx -= Lx * np.round(dx / Lx)
            dy = cy - pos[1]; dy -= Ly * np.round(dy / Ly)
            dz = cz - pos[2]
            surf = np.sqrt(dx * dx + dy * dy + dz * dz) - radii   # distance to capture surface
            j = int(np.argmin(surf))
            dmin = float(surf[j])
            if dmin <= _EPS_NM:
                return ("trap", j, t)
        else:
            dmin = np.inf
        d_top = pos[2]
        d_bot = Lz - pos[2]
        if d_top <= _EPS_NM or d_bot <= _EPS_NM:
            return ("desorb", -1, t)
        R = min(dmin, d_top, d_bot, lateral_cap)
        pos = pos + R * _random_unit(rng)
        w = box.wrap_xy(pos)
        pos[0], pos[1] = w[0], w[1]
        t += R * R / (6.0 * D)
    return ("desorb", -1, t)


def explicit_hop_walk(start, clusters, box: Box, T: float, rng, *, hop_nm: float = 0.1,
                      max_hops: int = 5_000_000):
    """Slow reference: explicit fixed-length random walk with the same absorbing geometry.
    Returns (outcome, idx). Used only to validate walk_on_spheres — never in production."""
    pos = np.asarray(start, float).copy()
    Lx, Ly, Lz = box.Lx, box.Ly, box.Lz
    n = len(clusters)
    if n:
        cx, cy, cz, radii = _cluster_arrays(clusters)
    for _ in range(max_hops):
        if n:
            dx = cx - pos[0]; dx -= Lx * np.round(dx / Lx)
            dy = cy - pos[1]; dy -= Ly * np.round(dy / Ly)
            dz = cz - pos[2]
            surf = np.sqrt(dx * dx + dy * dy + dz * dz) - radii
            j = int(np.argmin(surf))
            if surf[j] <= 0.0:
                return ("trap", j)
        if pos[2] <= 0.0 or pos[2] >= Lz:
            return ("desorb", -1)
        pos = pos + hop_nm * _random_unit(rng)
        w = box.wrap_xy(pos)
        pos[0], pos[1] = w[0], w[1]
    return ("desorb", -1)
