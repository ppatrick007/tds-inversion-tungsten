# tests/data/test_energy_generate.py
"""Continuous-energy (theta_E, TDS) dataset.

generate_energy_dataset mirrors generate_dataset/_generate_one (per-sample seeds drawn
from rng up front -> reproducible for a given base seed regardless of n_jobs; BLAS pinned
via conftest; guarded multiprocessing) but samples theta_E via sample_prior_E and runs the
continuous-energy forward energy_tds instead of the (n,m) config forward. Returns the 7-D
theta_E matrix, the (noisy) TDS curves, and the bin centers.
"""
import numpy as np

from okmc_reverse.config.energy_spectrum import THETA_E_NAMES, THETA_E_BOUNDS
from okmc_reverse.data.generate import generate_energy_dataset


# A coarse CD grid keeps the suite fast; resolution is irrelevant to these
# shape/determinism assertions (the science is anchored in test_energy_spectrum).
_NPTS = 8


def test_generate_energy_dataset_shapes_and_determinism():
    edges = np.arange(300.0, 1001.0, 20.0)
    Theta, X, centers = generate_energy_dataset(
        5, edges, np.random.default_rng(0), betas=3.0 / 60.0, cd_n_points=_NPTS)
    assert Theta.shape == (5, len(THETA_E_NAMES))
    assert X.shape == (5, len(edges) - 1)
    assert (X >= 0).all() and np.isfinite(X).all()
    assert len(centers) == len(edges) - 1
    # theta_E lies inside the energy bounds (the energy prior, not the old (n,m) bounds)
    for row in Theta:
        for v, name in zip(row, THETA_E_NAMES):
            lo, hi = THETA_E_BOUNDS[name]
            assert lo - 1e-9 <= v <= hi + 1e-9
    # seeded -> reproducible (same base seed -> identical dataset)
    Theta2, X2, _ = generate_energy_dataset(
        5, edges, np.random.default_rng(0), betas=3.0 / 60.0, cd_n_points=_NPTS)
    assert np.allclose(Theta, Theta2) and np.allclose(X, X2)


def test_generate_energy_dataset_reproducible_across_n_jobs():
    """The per-sample seeds are drawn from rng up front, so n_jobs does not change the result."""
    edges = np.arange(300.0, 1001.0, 25.0)
    Theta1, X1, _ = generate_energy_dataset(
        4, edges, np.random.default_rng(2), betas=3.0 / 60.0, cd_n_points=_NPTS, n_jobs=1)
    Theta2, X2, _ = generate_energy_dataset(
        4, edges, np.random.default_rng(2), betas=3.0 / 60.0, cd_n_points=_NPTS, n_jobs=2)
    assert np.allclose(Theta1, Theta2) and np.allclose(X1, X2)


def test_generate_energy_dataset_curves_mostly_nontrivial():
    edges = np.arange(300.0, 1001.0, 15.0)
    _, X, _ = generate_energy_dataset(
        10, edges, np.random.default_rng(5), betas=3.0 / 60.0, cd_n_points=_NPTS)
    assert (X.max(axis=1) > 0).mean() > 0.6     # most carry a real desorption signal


def test_generate_energy_dataset_noise_off_is_clean():
    edges = np.arange(300.0, 1001.0, 25.0)
    _, X, _ = generate_energy_dataset(
        3, edges, np.random.default_rng(3), betas=3.0 / 60.0, noise=False, cd_n_points=_NPTS)
    assert np.isfinite(X).all() and (X >= 0).all()
