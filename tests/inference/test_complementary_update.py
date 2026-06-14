# tests/inference/test_complementary_update.py
"""TDS + complementary characterization joint inference: the degeneracy breaker.

Data provenance: the TDS posterior is real (it derives from the real Ma Fig.10b ABC theta_E
samples via okmc_reverse.inference.config_posterior). The complementary inputs -- the PAS mean
cluster size, the NRA trap depth, the TEM size distribution -- are synthetic / illustrative
assumed values. We have no real PAS / NRA / TEM measurements for these samples. This module is an
explicitly synthetic methodological demonstration of how multi-modal data collapses the
energy->config degeneracy; the numbers chosen (e.g. PAS n_bar = 6 +/- 2) are assumed for
illustration, not measured.

What these tests pin down (the contract of a proper Bayesian reweight + the demonstration claim):
  (a) each complementary update is a proper reweight: it touches only tabulated (n,m) cells that
      were already in the TDS posterior (it never fabricates a config), the returned posterior is
      normalised, and it is mass-conserving (the total weight is preserved -- a likelihood reweight
      redistributes probability, it does not create or destroy it);
  (b) the two degeneracy routes are honoured: complementary characterization is what breaks the
      energy->config (n,m) degeneracy, so the TDS+PAS n-marginal must be genuinely narrower than
      the TDS-only n-marginal -- by a real, measured margin (not asserted into existence);
  (c) stacking more complementary data (TDS+PAS+NRA) shrinks the candidate (n,m) set further (or
      at worst not wider) relative to TDS+PAS.
"""
import numpy as np
import pytest

from okmc_reverse.forward import physics
from okmc_reverse.inference.config_posterior import (
    theta_E_samples_to_config_posterior,
)
from okmc_reverse.inference.joint_inference import (
    pas_likelihood_update,
    nra_likelihood_update,
    tem_likelihood_update,
    cell_depth_nm,
    n_marginal_from_cell_weight,
    n_marginal_width,
    candidate_set_size,
)


def _real_like_abc(n=60, seed=0):
    """A theta_E ABC set whose two modes land on the real Fig.10b energies (E_low~1.58, E_high~1.97).

    Mimics the shape of the real ABC posterior (scripts.p6_energy_inverse.abc_posterior) closely
    enough to exercise the degeneracy-breaking contract without running the slow real inversion.
    """
    rng = np.random.default_rng(seed)
    S = np.zeros((n, 7))
    S[:, 0] = rng.normal(1.58, 0.03, n)    # E_low  (real Fig.10b low mode)
    S[:, 1] = rng.uniform(0.05, 0.09, n)   # w_low
    S[:, 2] = rng.uniform(-5.6, -5.4, n)   # log_c_low
    S[:, 3] = rng.normal(1.97, 0.03, n)    # E_high (real Fig.10b high mode)
    S[:, 4] = rng.uniform(0.05, 0.09, n)   # w_high
    S[:, 5] = rng.uniform(-5.6, -5.4, n)   # log_c_high
    S[:, 6] = rng.uniform(400, 900, n)     # depth_nm
    return S


def _tds_only():
    return theta_E_samples_to_config_posterior(_real_like_abc(), tol=0.03)


# --- (a) each complementary update is a proper reweight ----------------------------------------

@pytest.mark.parametrize("update,kwargs", [
    ("pas", dict(n_bar_obs=6.0, sigma=2.0)),
    ("nra", dict(depth_obs_nm=5.0, sigma_nm=3.0)),
    ("tem", dict(n_mean_obs=6.0, n_width_obs=2.0)),
])
def test_update_is_proper_reweight(update, kwargs):
    """Synthetic complementary update: only tabulated cells, normalised, mass-conserving."""
    tds = _tds_only()
    cw0 = tds["cell_weight"]
    fn = {"pas": pas_likelihood_update, "nra": nra_likelihood_update,
          "tem": tem_likelihood_update}[update]
    cw1 = fn(cw0, **kwargs)

    # only tabulated cells, and a subset of the original support (never fabricates a config)
    assert set(cw1).issubset(set(cw0))
    for (n, m) in cw1:
        assert physics.has_binding_H(n, m), f"Vac_{n}H_{m} is not a tabulated cell"

    # mass-conserving: the total posterior weight is preserved (reweight redistributes, not creates)
    assert sum(cw1.values()) == pytest.approx(sum(cw0.values()), rel=1e-9)

    # the n-marginal derived from it is a normalised distribution
    nv, pm = n_marginal_from_cell_weight(cw1)
    assert pm.sum() == pytest.approx(1.0, rel=1e-9)
    assert np.all(pm >= 0.0)


# --- (b) TDS+PAS n-marginal is genuinely narrower than TDS-only --------------------------------

def test_tds_plus_pas_narrows_n_marginal_by_real_margin():
    """Synthetic PAS (n_bar=6+-2) collapses the energy->config degeneracy: n-marginal narrower.

    This is the degeneracy-breaking claim. The PAS likelihood adds information about the
    unidentifiable (n,m) split (specifically the cluster size), so the TDS+PAS n-marginal must be
    narrower than the TDS-only one by a real, measured margin -- not by an asserted epsilon.
    """
    tds = _tds_only()
    cw_tds = tds["cell_weight"]
    cw_pas = pas_likelihood_update(cw_tds, n_bar_obs=6.0, sigma=2.0)

    w_tds = n_marginal_width(cw_tds, cred=0.90)
    w_pas = n_marginal_width(cw_pas, cred=0.90)

    # genuinely narrower, by a real margin (the synthetic PAS removes degeneracy mass far from n=6)
    assert w_pas < w_tds, f"TDS+PAS width {w_pas} not < TDS width {w_tds}"
    assert (w_tds - w_pas) >= 2.0, (
        f"narrowing margin too small to be a real demonstration: {w_tds}->{w_pas}")

    # and the candidate (n,m) set has not grown (a likelihood reweight cannot add cells)
    assert candidate_set_size(cw_pas) <= candidate_set_size(cw_tds)


# --- (c) stacking TDS+PAS+NRA shrinks the candidate set further --------------------------------

def test_tds_pas_nra_shrinks_candidate_set_further():
    """Adding synthetic NRA depth on top of TDS+PAS shrinks (or at worst holds) the (n,m) set.

    NRA constrains the trap depth (a different non-identifiable axis), so stacking it on TDS+PAS
    cannot widen the candidate set and -- with a depth far from the bulk of the prior -- shrinks it.
    """
    tds = _tds_only()
    cw_tds = tds["cell_weight"]
    cw_pas = pas_likelihood_update(cw_tds, n_bar_obs=6.0, sigma=2.0)
    # NRA depth chosen near the small-cluster depth so it further disfavours large-n degeneracy mass
    cw_pas_nra = nra_likelihood_update(cw_pas, depth_obs_nm=cell_depth_nm(4, 4), sigma_nm=2.0)

    s_tds = candidate_set_size(cw_tds, thresh=1e-3)
    s_pas = candidate_set_size(cw_pas, thresh=1e-3)
    s_pas_nra = candidate_set_size(cw_pas_nra, thresh=1e-3)

    assert s_pas <= s_tds
    assert s_pas_nra <= s_pas
    # the full stack is strictly smaller than TDS-only (the demonstration's headline)
    assert s_pas_nra < s_tds


# --- cell_depth_nm is an explicitly synthetic illustrative depth model -------------------------

def test_cell_depth_model_is_monotonic_illustrative():
    """cell_depth_nm is an assumed illustrative depth(n) map (larger clusters sit deeper)."""
    d_small = cell_depth_nm(2, 2)
    d_large = cell_depth_nm(12, 6)
    assert d_large > d_small          # illustrative monotone-in-n depth
    assert d_small > 0.0
