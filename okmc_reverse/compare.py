"""Bridge the P1 mean-field CD model and the P2 spatial OKMC: same Configuration -> both TDS."""
from __future__ import annotations
import numpy as np
from scipy.stats import wasserstein_distance
from .config.configuration import Configuration
from .forward import cd, physics
from .forward.protocol import Stage
from .okmc.box import Box
from .okmc.cluster import instantiate_clusters
from .okmc.kmc import run_ramp, tds_spectrum


def config_to_cd_traps(config: Configuration) -> list:
    """Map a Configuration to P1 CD traps at matching number densities.
    Each Vac_n cluster holding m H -> one cd.Trap per occupancy level 1..m."""
    vol_um3 = config.area_nm2 * config.depth_nm / 1.0e9
    traps = []
    for spec in config.clusters:
        if spec.m <= 0:
            continue
        density = spec.count / vol_um3
        for level in range(1, spec.m + 1):
            traps.append(cd.Trap(spec.n, level, density))
    return traps


def _bin_traps_by_energy(traps, max_traps: int = 24):
    """Collapse many (n, m) traps into <=max_traps energy bins to bound the CD ODE size.

    The CD de-trapping dynamics depend on a trap only through its de-trapping energy and
    attempt frequency (both functions of binding_energy_H(n, m)); two traps at the same
    energy that both start full evolve identically, so merging them (summing density) is
    exact. Binning *near*-equal energies is a small approximation within the bin width.
    Without this, a filled config (one trap per H level, 1..m per cluster) can reach 130+
    traps -> a (1+k)*nz stiff ODE that costs ~80 s/run; binning makes the cost uniform and
    bounded. TDS is set by the de-trapping energy spectrum, which binning preserves.
    """
    if len(traps) <= max_traps:
        return traps
    edet = np.array([physics.detrap_energy(t.n, t.m) for t in traps])
    dens = np.array([t.density_um3 for t in traps])
    lo, hi = float(edet.min()), float(edet.max())
    if hi <= lo:
        return [cd.Trap(traps[0].n, traps[0].m, float(dens.sum()))]
    edges = np.linspace(lo, hi + 1e-9, max_traps + 1)
    out = []
    for b in range(max_traps):
        mask = (edet >= edges[b]) & (edet < edges[b + 1])
        if not mask.any():
            continue
        idx = np.where(mask)[0]
        mean_e = float(np.average(edet[idx], weights=dens[idx]))
        rep = idx[int(np.argmin(np.abs(edet[idx] - mean_e)))]   # representative (n,m) in the bin
        out.append(cd.Trap(traps[rep].n, traps[rep].m, float(dens[idx].sum())))
    return out


def _peak_T(centers, rate):
    return None if (len(rate) == 0 or rate.max() <= 0) else float(centers[int(np.argmax(rate))])


def cd_tds(config: Configuration, *, beta: float = 0.05, T_edges, cd_n_points: int = 40):
    """CD (mean-field, P1) TDS for a Configuration, binned onto T_edges. (T_centers, rate)."""
    edges = np.asarray(T_edges, float)
    T0, T1 = float(edges[0]), float(edges[-1])
    stage = Stage("ramp", (T1 - T0) / beta, T0, T1, beta, 0.0, {})

    # --- CD (P1) ---  (cd.solve_stage: keyword-only c_trap_init / c_mobile_init)
    # The mean-field CD re-trapping rate is D/lambda^2; the physical trapping length
    # lambda is the mean inter-cluster spacing c^(-1/3) (the distance a mobile H
    # diffuses before meeting a trap), not the fixed sub-atomic CAPTURE_LENGTH_UM
    # default. Using c^(-1/3) puts the CD in the same spatial regime as the OKMC, so
    # both reduce to first-order desorption when clusters are dilute (far apart) and
    # the CD<->OKMC gap then reflects genuine re-trapping, not an artefact of a
    # hard-coded capture length. (Verified: at this lambda the dilute CD peak lands
    # at the OKMC/Redhead peak; at lambda=1e-4 um it spuriously sits ~300 K higher.)
    traps = _bin_traps_by_energy(config_to_cd_traps(config))   # bound ODE size (see fn docstring)
    grid = cd.Grid(length_um=config.depth_nm / 1000.0, n_points=cd_n_points)
    total_density_um3 = sum(t.density_um3 for t in traps)
    capture_length_um = (total_density_um3 ** (-1.0 / 3.0)) if total_density_um3 > 0 \
        else cd.CAPTURE_LENGTH_UM
    # The trap-coupling Jacobian is ~1% dense (mobile<->local traps only); supplying its
    # sparsity lets BDF skip the dense (1+k)*nz finite-difference Jacobian -- a ~5x speed-up
    # at high trap counts with no change to the ODE (peak flux identical to ~1e-4).
    jac = cd.trap_jac_sparsity(cd_n_points, len(traps)) if traps else None
    cd_res = cd.solve_stage(traps, grid, stage, c_trap_init=[t.density_um3 for t in traps],
                            c_mobile_init=0.0, capture_length_um=capture_length_um,
                            jac_sparsity=jac)
    T_cd, rate_cd = cd.tds_from_results([cd_res])
    # resample CD onto the same temperature bins for a like-for-like shape comparison
    centers = 0.5 * (edges[:-1] + edges[1:])
    rate_cd_binned = np.interp(centers, T_cd, rate_cd, left=0.0, right=0.0)
    return centers, rate_cd_binned


def compare_tds(config: Configuration, *, beta: float = 0.05, T0: float = 300.0,
                T1: float = 1000.0, n_T_steps: int = 80, okmc_seed: int = 0,
                cd_n_points: int = 40, T_bin: float = 15.0) -> dict:
    """Run CD (P1) and OKMC (P2) on the same Configuration + ramp; return spectra + gap metrics."""
    edges = np.arange(T0, T1 + T_bin, T_bin)
    stage = Stage("ramp", (T1 - T0) / beta, T0, T1, beta, 0.0, {})

    # --- OKMC ---
    lx = ly = float(np.sqrt(config.area_nm2))
    box = Box(lx, ly, config.depth_nm)
    rng = np.random.default_rng(okmc_seed)
    clusters = instantiate_clusters(config, box, rng)
    okmc = run_ramp(clusters, box, stage, rng, n_T_steps=n_T_steps, enable_clustering=False)
    T_ok, rate_ok = tds_spectrum(okmc["desorbed"], beta, edges)

    # --- CD (P1) ---  (factored into cd_tds; same spatial-regime capture length)
    centers, rate_cd_binned = cd_tds(config, beta=beta, T_edges=edges, cd_n_points=cd_n_points)

    def _norm(c, r):
        s = np.trapezoid(r, c)
        return r / s if s > 0 else r

    wd = wasserstein_distance(centers, centers, _norm(centers, rate_ok), _norm(centers, rate_cd_binned)) \
        if (rate_ok.sum() > 0 and rate_cd_binned.sum() > 0) else float("nan")

    return {"okmc": (T_ok, rate_ok), "cd": (centers, rate_cd_binned),
            "peak_okmc": _peak_T(T_ok, rate_ok), "peak_cd": _peak_T(centers, rate_cd_binned),
            "wasserstein": float(wd), "n_retrap": okmc["n_retrap"]}
