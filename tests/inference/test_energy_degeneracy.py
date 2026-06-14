# tests/inference/test_energy_degeneracy.py
"""The energy spectrum is well-determined, but the energy->config map is
many-to-one -- the genuine ill-posedness of the configuration target.

The continuous-energy inverse recovers a de-trapping-energy spectrum. That spectrum
is the trustworthy quantity. Mapping each inferred energy mode back to a vacancy-hydrogen
cluster `Vac_nH_m` is fundamentally degenerate: many tabulated (n,m) cells share (to within
the experiment's energy resolution) the same detrap_energy(n,m). These tests pin that down:

  (1) `degenerate_configs(E)` returns all (n,m) in the binding_H table whose detrap_energy is
      within `tol` of E -- and for a physically relevant E (~1.58 eV) there is more than one,
      i.e. the map is provably non-injective (not a unique config);
  (2) every returned candidate genuinely satisfies |detrap_energy(n,m) - E| <= tol (no false
      members), and a too-tiny tol returns an empty/near-empty set: the function does not
      invent candidates;
  (3) `posterior_mode_summary` turns the posterior theta_E samples into a (median, lo, hi)
      credible interval per energy mode -- the UQ that the spectrum panel draws.
"""
import numpy as np

from okmc_reverse.forward import physics
from scripts.p6_energy_inverse import (
    degenerate_configs, posterior_mode_summary, THETA_E_NAMES,
)


def test_degenerate_configs_is_many_to_one():
    """At a physically relevant de-trapping energy many (n,m) cells coincide -> not unique."""
    E = 1.58
    cands = degenerate_configs(E, tol=0.03)
    assert len(cands) > 1, "energy->config should be many-to-one"
    # candidates are (n, m, detrap_E) tuples, sorted by closeness to E
    ns_ms = {(n, m) for (n, m, _e) in cands}
    assert len(ns_ms) == len(cands), "no duplicate (n,m) cells"
    # the same energy maps to genuinely different vacancy sizes n (not just different fills m)
    assert len({n for (n, _m, _e) in cands}) > 1, "degeneracy spans multiple vacancy sizes"


def test_degenerate_configs_members_are_within_tol_and_real():
    """Every candidate truly has detrap_energy within tol of E (no false members)."""
    E, tol = 1.80, 0.03
    cands = degenerate_configs(E, tol=tol)
    assert len(cands) > 1
    for (n, m, e) in cands:
        assert physics.has_binding_H(n, m), f"Vac_{n}H_{m} is not a tabulated cell"
        assert abs(physics.detrap_energy(n, m) - E) <= tol + 1e-9
        assert abs(e - physics.detrap_energy(n, m)) < 1e-9, "reported energy matches the table"
    # sorted by closeness: errors are non-decreasing
    errs = [abs(e - E) for (_n, _m, e) in cands]
    assert errs == sorted(errs)


def test_degenerate_configs_empty_for_unreachable_energy():
    """An energy with no nearby tabulated cell (and a tight tol) returns an empty set --
    the function does not fabricate a config to claim a unique answer."""
    # detrap_energy max in the table is ~2.225 eV; 5.0 eV is unreachable
    assert degenerate_configs(5.0, tol=0.001) == []


def test_posterior_mode_summary_credible_intervals():
    """posterior_mode_summary -> per-mode (E_med, E_lo, E_hi, c_med) with lo<=med<=hi."""
    rng = np.random.default_rng(0)
    # fake posterior: N draws of the (K=2) theta_E
    N = 500
    cols = {n: None for n in THETA_E_NAMES}
    samples = np.zeros((N, len(THETA_E_NAMES)))
    for j, n in enumerate(THETA_E_NAMES):
        if n.startswith("E_"):
            samples[:, j] = rng.normal(1.7, 0.05, N)
        elif n.startswith("w_"):
            samples[:, j] = rng.uniform(0.05, 0.12, N)
        elif n.startswith("log_c"):
            samples[:, j] = rng.uniform(-6, -4, N)
        else:
            samples[:, j] = rng.uniform(200, 500, N)
    summ = posterior_mode_summary(samples, cred=0.9)
    assert len(summ) == 2, "K=2 energy modes summarized"
    for mode in summ:
        assert mode["E_lo"] <= mode["E_med"] <= mode["E_hi"]
        assert mode["E_hi"] - mode["E_lo"] > 0, "a non-degenerate credible interval"
        assert "E_med" in mode and "name" in mode
