"""3D off-lattice vacancy object-KMC (BKL residence-time): migration + clustering + surface sink."""
from __future__ import annotations
import math
from functools import lru_cache
import numpy as np
from ..forward import physics
from .box import Box
from .celllist import CellList
from .cluster import VacancyCluster, cluster_radius_nm, reaction_radius_nm
from .fpkmc import walk_on_spheres

HOP_LENGTH_NM: float = math.sqrt(3.0) * physics.A0_NM / 2.0   # bcc 1st-nn jump


def _random_unit_vector(rng) -> np.ndarray:
    """Isotropic 3D unit vector."""
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def _pick_index(rates: np.ndarray, total: float, rng) -> int:
    """Pick a cluster index with probability proportional to its rate (BKL)."""
    return int(np.searchsorted(np.cumsum(rates), rng.random() * total))


@lru_cache(maxsize=8192)
def _detrap_rate_nmT(n: int, m: int, T: float) -> float:
    """Cached BKL de-trap rate (1/s) for the weakest (mth) H of a Vac_n cluster.

    Pure function of (n, m, T): memoised because the same (n, m) at the same
    temperature recurs across thousands of identical clusters/events in one run.
    Uses the faithful OKMC emission energy ``E_emit = binding + migration``
    (``physics.detrap_energy``) and the ref attempt frequency
    ``physics.attempt_freq_detrap(binding_energy_H(n, m))``. 0.0 when no H or no
    tabulated (n, m) binding entry.
    """
    if m <= 0 or not physics.has_binding_H(n, m):
        return 0.0
    eb = physics.binding_energy_H(n, m)
    return physics.arrhenius_rate(
        physics.attempt_freq_detrap(eb), physics.detrap_energy(n, m), T)


def _detrap_rate(c: VacancyCluster, T: float) -> float:
    """BKL de-trap rate (1/s) of cluster ``c``'s weakest H (E_emit = binding + migration)."""
    return _detrap_rate_nmT(c.n, c.m, T)


def run_isothermal(clusters, box: Box, T: float, *, max_hops: int, rng,
                   top_absorbing: bool = True, enable_clustering: bool = True,
                   enable_H: bool = False, stop_when_no_H: bool = False,
                   t_max: float = float("inf")) -> dict:
    """Run the BKL residence-time loop for up to ``max_hops`` events.

    Each iteration: compute every cluster's vacancy-migration rate (and, when
    ``enable_H``, its weakest-H de-trapping rate), advance time by
    ``-ln(s)/R_total`` with ``s=1-U in (0,1]``, pick exactly one event
    proportional to its rate, and dispatch it:

    * Migration: move the cluster one hop of fixed length ``HOP_LENGTH_NM`` in a
      random 3D direction, wrap x,y (PBC), absorb at the top surface (z<=0) if
      enabled, reflect off the bottom, and (if enabled) merge overlaps. When an
      H-bearing cluster is absorbed at the top surface its trapped H leaves
      through the surface and is recorded as desorption (one ``(time_s, T)`` per
      H), so no hydrogen is ever silently dropped on the absorption path.
    * H de-trapping (``enable_H``): decrement the source cluster's ``m``, launch a
      first-passage walk-on-spheres from one capture-skin + one hop outside the
      source, and resolve the H's fate -- re-trap (increment the target cluster's
      ``m``; re-trap into the source is allowed and physical) or desorb (record
      ``(time_s, T)``). Hydrogen is conserved exactly: at every step
      ``sum(c.m) + len(desorbed) == initial sum(c.m)``.
    """
    clusters = list(clusters)
    t = 0.0
    n_merges = 0
    n_absorbed = 0
    n_retrap = 0
    desorbed: list = []
    initial_H = sum(c.m for c in clusters) if enable_H else 0
    for _ in range(max_hops):
        if not clusters:
            break
        # H-focused runs: once every H has left the system there is nothing left to
        # desorb, so stop instead of burning iterations on inert vacancy migration.
        if stop_when_no_H and enable_H and len(desorbed) >= initial_H:
            break
        ncl = len(clusters)
        mig = np.array([physics.vacancy_migration_rate(c.n, T) for c in clusters])
        if enable_H:
            det = np.array([_detrap_rate(c, T) for c in clusters])
            rates = np.concatenate([mig, det])
        else:
            rates = mig
        total = rates.sum()
        if total <= 0.0:
            break
        t += -np.log(1.0 - rng.random()) / total   # s = 1-U in (0,1]; avoids u==0 -> inf
        if t > t_max:
            break
        k = _pick_index(rates, total, rng)
        if k < ncl:
            # --- vacancy migration of cluster k ---
            i = k
            c = clusters[i]
            step = _random_unit_vector(rng) * HOP_LENGTH_NM
            c.x, c.y, c.z = c.x + step[0], c.y + step[1], c.z + step[2]
            wrapped = box.wrap_xy([c.x, c.y, c.z])
            c.x, c.y = wrapped[0], wrapped[1]
            if top_absorbing and c.z <= 0.0:
                # The cluster (and any H it still carries) leaves through the free
                # surface: its trapped H desorbs -- record one (time, T) per H so
                # sum(c.m) + len(desorbed) stays exactly conserved (never dropped).
                desorbed.extend([(t, T)] * c.m)
                clusters.pop(i)
                n_absorbed += 1
                continue
            if c.z > box.Lz:                       # reflective bottom
                c.z = 2.0 * box.Lz - c.z
            if enable_clustering:
                n_merges += _merge_overlaps(clusters, box, i)
        else:
            # --- H de-trapping from cluster (k - ncl): m -> m-1, then FPKMC fate ---
            i = k - ncl
            c = clusters[i]
            c.m -= 1
            offset = (cluster_radius_nm(c.n) + HOP_LENGTH_NM) * _random_unit_vector(rng)
            start = np.array([c.x, c.y, c.z]) + offset
            ws = box.wrap_xy(start)
            start[0], start[1] = ws[0], ws[1]
            outcome, j, _dt = walk_on_spheres(start, clusters, box, T, rng)
            if outcome == "trap":
                clusters[j].m += 1
                n_retrap += 1
            else:
                desorbed.append((t, T))
    return {"clusters": clusters, "time_s": t, "n_merges": n_merges,
            "n_absorbed": n_absorbed, "n_retrap": n_retrap, "desorbed": desorbed}


def run_ramp(clusters, box: Box, stage, rng, *, n_T_steps: int = 120, enable_H: bool = True,
             enable_clustering: bool = True, top_absorbing: bool = True,
             max_hops_per_step: int = 2_000_000) -> dict:
    """Drive the BKL through an isochronal ramp (Stage kind='ramp') as piecewise-constant
    T steps. Returns {'clusters', 'desorbed': [(global_time_s, T)], 'time_s'}."""
    T0, T1 = stage.T_start, stage.T_end
    dt_step = stage.duration_s / n_T_steps
    desorbed: list = []
    cl = list(clusters)
    cum_t = 0.0
    n_retrap = 0
    for s in range(n_T_steps):
        T_mid = T0 + (T1 - T0) * (s + 0.5) / n_T_steps
        out = run_isothermal(cl, box, T_mid, max_hops=max_hops_per_step, rng=rng,
                             top_absorbing=top_absorbing, enable_clustering=enable_clustering,
                             enable_H=enable_H, stop_when_no_H=not enable_clustering, t_max=dt_step)
        cl = out["clusters"]
        for (lt, _T) in out["desorbed"]:
            desorbed.append((cum_t + lt, T_mid))
        n_retrap += out["n_retrap"]
        cum_t += dt_step
    return {"clusters": cl, "desorbed": desorbed, "time_s": cum_t, "n_retrap": n_retrap}


def tds_spectrum(desorbed, beta: float, T_edges):
    """Desorption rate dN/dt vs T from desorption events. desorbed: [(time, T)].
    Returns (T_centers, rate) with rate = counts * beta / bin_width (since dT = beta*dt)."""
    temps = np.array([T for (_t, T) in desorbed]) if desorbed else np.array([])
    edges = np.asarray(T_edges, float)
    counts, _ = np.histogram(temps, bins=edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    rate = counts * beta / np.diff(edges)
    return centers, rate


def _merge_into(ci: VacancyCluster, cj: VacancyCluster, box: Box) -> None:
    """Merge cluster ``cj`` into ``ci`` in place: size-weighted, minimum-image centre.

    Conserves total vacancies (ci.n + cj.n). The new centre is computed around ci
    using the minimum-image displacement to cj so it is periodic-safe in x,y, then
    wrapped back into the box.
    """
    d = box.minimum_image_delta([cj.x, cj.y, cj.z], [ci.x, ci.y, ci.z])
    w = cj.n / (ci.n + cj.n)
    new = box.wrap_xy([ci.x + w * d[0], ci.y + w * d[1], ci.z + w * d[2]])
    ci.x, ci.y = new[0], new[1]
    ci.z = ci.z + w * d[2]
    ci.m = ci.m + cj.m
    ci.n = ci.n + cj.n


def _merge_overlaps(clusters, box: Box, i: int) -> int:
    """Merge cluster ``i`` with the lowest-index neighbour within their reaction radius.

    Cell-list accelerated. This gives results identical to the
    linear-scan reference: the linear scan iterates candidate neighbours in
    ascending index order and merges the *first* overlapping one, so here we
    gather the cell-list neighbours, keep those within their pair reaction
    radius, and merge the one with the smallest index. Vacancies are conserved;
    indices shift after the pop, so at most one merge per call and further
    overlaps resolve on subsequent hops.
    """
    if len(clusters) < 2:
        return 0
    ci = clusters[i]
    # Cell side must cover the largest possible pair reaction radius so no
    # overlapping neighbour is ever missed (correctness contract vs. brute force).
    rmax = reaction_radius_nm(ci.n, max(c.n for c in clusters))
    cl = CellList(box, max(rmax, 1e-3))
    cl.build([[c.x, c.y, c.z] for c in clusters])
    best = None
    for j in cl.neighbors(i):
        cj = clusters[j]
        if box.distance([ci.x, ci.y, ci.z], [cj.x, cj.y, cj.z]) <= reaction_radius_nm(ci.n, cj.n):
            if best is None or j < best:
                best = j
    if best is None:
        return 0
    _merge_into(ci, clusters[best], box)
    clusters.pop(best)
    return 1
