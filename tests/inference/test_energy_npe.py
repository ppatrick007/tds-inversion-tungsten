# tests/inference/test_energy_npe.py
"""train_npe prior override + energy_spectrum.build_prior_E.

train_npe used to hardcode build_prior() (the old (n,m) THETA_BOUNDS); the energy theta_E
has different bounds, so training the energy-NPE with the wrong prior support would clip /
distort the posterior. train_npe now takes an optional prior= (default build_prior(), so the
existing single/multi-beta path is byte-for-byte identical), and energy_spectrum exposes
build_prior_E() (BoxUniform over THETA_E_BOUNDS in THETA_E_NAMES order). When prior=build_prior_E()
is passed, the posterior samples land inside THETA_E_BOUNDS.
"""
import numpy as np
import torch

from okmc_reverse.config.energy_spectrum import (
    THETA_E_NAMES, THETA_E_BOUNDS, build_prior_E,
)


def test_build_prior_E_box_matches_bounds_in_name_order():
    prior = build_prior_E()
    lo = np.array([THETA_E_BOUNDS[n][0] for n in THETA_E_NAMES])
    hi = np.array([THETA_E_BOUNDS[n][1] for n in THETA_E_NAMES])
    assert np.allclose(prior.support.base_constraint.lower_bound.numpy(), lo)
    assert np.allclose(prior.support.base_constraint.upper_bound.numpy(), hi)
    s = prior.sample((200,)).numpy()
    assert s.shape == (200, len(THETA_E_NAMES))   # K=3 energy theta_E is 10-D
    assert (s >= lo - 1e-6).all() and (s <= hi + 1e-6).all()


def test_train_npe_default_prior_unchanged():
    """Omitting prior= keeps the old behaviour: samples land in the (n,m) THETA_BOUNDS."""
    from okmc_reverse.inference.npe import train_npe, posterior_samples, build_prior
    from okmc_reverse.config.parameterization import THETA_NAMES, THETA_BOUNDS

    rng = np.random.default_rng(0)
    Theta = build_prior().sample((60,)).numpy()
    X = rng.random((60, 58)) * 1000.0
    post, _ = train_npe(Theta, X, out_dim=8, max_epochs=3, seed=0)   # no prior= -> default
    lo = np.array([THETA_BOUNDS[n][0] for n in THETA_NAMES])
    hi = np.array([THETA_BOUNDS[n][1] for n in THETA_NAMES])
    s = posterior_samples(post, X[0], n=100)
    assert s.shape == (100, 7)
    assert (s >= lo - 1e-4).all() and (s <= hi + 1e-4).all()


def test_train_npe_energy_prior_samples_in_energy_bounds():
    """A tiny energy train+sample with prior=build_prior_E() lands inside THETA_E_BOUNDS."""
    from okmc_reverse.inference.npe import train_npe, posterior_samples

    prior = build_prior_E()
    Theta = prior.sample((60,)).numpy()
    rng = np.random.default_rng(1)
    X = rng.random((60, 58)) * 1000.0
    post, info = train_npe(Theta, X, out_dim=8, max_epochs=3, seed=0, prior=prior)
    s = posterior_samples(post, X[0], n=100)
    assert s.shape == (100, len(THETA_E_NAMES))   # K=3 energy theta_E is 10-D
    lo = np.array([THETA_E_BOUNDS[n][0] for n in THETA_E_NAMES])
    hi = np.array([THETA_E_BOUNDS[n][1] for n in THETA_E_NAMES])
    # the energy prior bounds the support -> every sample is inside THETA_E_BOUNDS
    assert (s >= lo - 1e-4).all() and (s <= hi + 1e-4).all()
