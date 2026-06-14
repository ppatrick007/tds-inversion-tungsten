"""Generate (theta, TDS) training pairs via the CD forward.

The forward is the mean-field CD (``cd_tds``) by default. Pass ``warp=<fitted warp dict>`` to
route through the CD<->OKMC temperature-calibrated forward (``cd_tds_calibrated``), which shifts
each CD curve cooler by the fitted DeltaT(T) so its de-trapping peak matches the OKMC gold
standard. The raw forward stays the default, so existing callers/tests are unaffected.
"""
from __future__ import annotations
import numpy as np
from ..config.parameterization import sample_prior, theta_to_config, THETA_NAMES
from ..config.energy_spectrum import sample_prior_E, energy_tds
from ..compare import cd_tds
from ..calibration import cd_tds_calibrated
from .noise import add_noise


def _generate_one(args):
    """One (theta, rate) pair from a per-sample seed (module-level so it is picklable)."""
    seed, edges, beta, noise, cd_n_points, warp = args
    rng = np.random.default_rng(seed)
    theta = sample_prior(rng)
    config = theta_to_config(theta)
    if warp is None:
        _, rate = cd_tds(config, beta=beta, T_edges=edges, cd_n_points=cd_n_points)
    else:
        _, rate = cd_tds_calibrated(config, beta=beta, T_edges=edges, cd_n_points=cd_n_points,
                                    warp=warp)
    if noise:
        rate = add_noise(rate, rng)
    return theta, rate


def generate_dataset(n_samples: int, T_edges, rng, *, beta: float = 0.05, noise: bool = True,
                     cd_n_points: int = 40, n_jobs: int = 1, warp=None):
    """Sample θ, run the CD forward to a TDS curve, add noise -> (Theta, X, T_centers).

    Reproducible: the per-sample seeds are drawn from ``rng`` up front, so the result is
    identical for a given base seed regardless of ``n_jobs``. Set ``n_jobs > 1`` to
    parallelise the CD-bound work across processes (the CD solve dominates wall time).

    ``warp`` : if given (a fitted CD<->OKMC warp dict), each curve is produced by the
    temperature-calibrated forward ``cd_tds_calibrated`` instead of the raw ``cd_tds`` -- the
    training distribution then carries the OKMC-corrected (cooler) peak temperatures.
    """
    edges = np.asarray(T_edges, float)
    centers = 0.5 * (edges[:-1] + edges[1:])
    seeds = rng.integers(0, 2**31 - 1, size=n_samples)
    args = [(int(s), edges, beta, noise, cd_n_points, warp) for s in seeds]
    if n_jobs == 1:
        results = [_generate_one(a) for a in args]
    else:
        from multiprocessing import Pool
        with Pool(processes=n_jobs) as pool:
            results = pool.map(_generate_one, args)
    Theta = np.array([r[0] for r in results])
    X = np.array([r[1] for r in results])
    return Theta, X, centers


def _generate_one_energy(args):
    """One (theta_E, rate) pair from a per-sample seed (module-level so it is picklable).

    Mirrors _generate_one but samples the continuous energy theta_E (sample_prior_E) and runs
    the continuous-energy forward (energy_tds) instead of the (n,m) config forward.
    """
    seed, edges, beta, noise, cd_n_points, warp = args
    rng = np.random.default_rng(seed)
    theta_E = sample_prior_E(rng)
    _, rate = energy_tds(theta_E, beta=beta, T_edges=edges, cd_n_points=cd_n_points, warp=warp)
    if noise:
        rate = add_noise(rate, rng)
    return theta_E, rate


def generate_energy_dataset(n_samples: int, T_edges, rng, *, betas=None, cd_n_points: int = 12,
                            noise: bool = True, n_jobs: int = 1, warp=None):
    """Sample θ_E, run the continuous-energy forward to a TDS curve, add noise -> (Theta, X, centers).

    The continuous-energy analogue of ``generate_dataset``: each per-sample seed (drawn from
    ``rng`` up front, so the result is identical for a given base seed regardless of ``n_jobs``)
    yields a θ_E via ``sample_prior_E`` and its TDS curve via ``energy_tds`` (the re-trapping-aware
    explicit-energy forward). Reproducible; BLAS pinned single-thread via conftest/env; the
    multiprocessing Pool is guarded by the caller (``if __name__ == "__main__"``).

    ``betas`` : the (single) heating rate β (K/s). Default ``None`` -> 3 K/min (0.05 K/s), the
    same single-β core the rest of the pipeline uses. Pass a scalar to override. (Multi-β stacks
    are handled by ``generate_multibeta_dataset``; the energy core is single-β.)

    ``warp`` : optional fitted CD<->OKMC temperature warp passed through to ``energy_tds`` (shifts
    every curve cooler by the ~50 K CD-hot offset). Default None -> the raw mirror of cd_tds, so
    the dataset tests are unaffected; the Fig.10b energy inversion passes the warp so the
    training distribution carries the OKMC-corrected (cooler) peak temperatures.

    Returns ``(Theta[n, len(THETA_E_NAMES)], X[n, n_T], centers)``.
    """
    edges = np.asarray(T_edges, float)
    centers = 0.5 * (edges[:-1] + edges[1:])
    beta = 3.0 / 60.0 if betas is None else float(betas)
    seeds = rng.integers(0, 2**31 - 1, size=n_samples)
    args = [(int(s), edges, beta, noise, cd_n_points, warp) for s in seeds]
    if n_jobs == 1:
        results = [_generate_one_energy(a) for a in args]
    else:
        from multiprocessing import Pool
        with Pool(processes=n_jobs) as pool:
            results = pool.map(_generate_one_energy, args)
    Theta = np.array([r[0] for r in results])
    X = np.array([r[1] for r in results])
    return Theta, X, centers


def _generate_one_multibeta(args):
    """One (theta, K-curve stack) pair from a per-sample seed (picklable, module-level).

    The same theta/config is run through the CD forward at each heating rate in ``betas``
    (same 300-1000 K / 58-bin grid), and the K curves are stacked -> (K, n_T). Per-curve
    noise uses the same per-sample rng so the stack is reproducible for a given seed.
    """
    seed, edges, betas, noise, cd_n_points, warp = args
    rng = np.random.default_rng(seed)
    theta = sample_prior(rng)
    config = theta_to_config(theta)
    curves = []
    for beta in betas:
        if warp is None:
            _, rate = cd_tds(config, beta=beta, T_edges=edges, cd_n_points=cd_n_points)
        else:
            _, rate = cd_tds_calibrated(config, beta=beta, T_edges=edges,
                                        cd_n_points=cd_n_points, warp=warp)
        if noise:
            rate = add_noise(rate, rng)
        curves.append(rate)
    return theta, np.stack(curves, axis=0)


def generate_multibeta_dataset(n_samples: int, T_edges, rng, *, betas, cd_n_points: int = 12,
                               noise: bool = True, n_jobs: int = 1, warp=None):
    """Multi-condition dataset: each theta -> a stack of K TDS curves, one per heating rate.

    For each per-sample seed (drawn from ``rng`` up front, like ``generate_dataset``) the
    same sampled theta/config is run through the CD forward at every beta in ``betas`` on the
    same T_edges grid; the K curves are stacked into ``(K, n_T)`` with per-curve noise.

    This is the multi-beta family the OED demonstration inverts: a single curve under-
    determines the low-T (small-cluster) theta directions; a beta-family supplies the
    Kissinger information (peak temperatures shift with beta by an amount set by the
    de-trapping energy) that separates the otherwise-degenerate parameters.

    Returns ``(Theta[n,7], X[n,K,58], centers)``. Reproducible for a given base seed
    regardless of ``n_jobs`` (the CD solves dominate wall time; set ``n_jobs > 1`` to
    parallelise across processes -- BLAS is pinned single-thread via conftest/env).
    """
    edges = np.asarray(T_edges, float)
    centers = 0.5 * (edges[:-1] + edges[1:])
    betas = [float(b) for b in betas]
    seeds = rng.integers(0, 2**31 - 1, size=n_samples)
    args = [(int(s), edges, betas, noise, cd_n_points, warp) for s in seeds]
    if n_jobs == 1:
        results = [_generate_one_multibeta(a) for a in args]
    else:
        from multiprocessing import Pool
        with Pool(processes=n_jobs) as pool:
            results = pool.map(_generate_one_multibeta, args)
    Theta = np.array([r[0] for r in results])
    X = np.array([r[1] for r in results])           # (n, K, n_T)
    return Theta, X, centers


def save_dataset(path, Theta, X, T_centers):
    np.savez(path, Theta=Theta, X=X, T_centers=T_centers, theta_names=np.array(THETA_NAMES))


def load_dataset(path):
    d = np.load(path, allow_pickle=True)
    return d["Theta"], d["X"], d["T_centers"]
