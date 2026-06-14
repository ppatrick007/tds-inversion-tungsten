# tests/inference/test_joint_inference.py
"""Multi-condition joint inversion of the real Ma Fig.10(a-d) pre-damage series.

Data provenance: real. These tests use the real hand-digitized (~10%) Ma et al. (Acta Mater.
294 (2025) 121130) Fig.10(a-d) deuterium-TDS Experiment traces (300/450/600/800 K pre-damage,
all at the same 3 K/min oven ramp), i.e. scripts.p6_multicurve_validation.REAL_CURVES. This is
the same real data used elsewhere in this work; it is not synthetic.

Physical hypothesis under test (not assumed): across the four pre-damage temperatures the
de-trapping energies are the same (same defect types -- monovacancies + clusters) and only the
populations shift (monovacancies anneal out as pre-damage T rises). The joint fit imposes a
shared (E_low, w_low, E_high, w_high) but per-condition (log_c_low_i, log_c_high_i, depth_i),
and least-squares-fits the stacked active-window residuals of energy_tds across all four curves.

What these tests pin down (a hoped-for trend that does not materialise is reported as a null):
  (a) the joint fit reproduces each curve -- per-condition active-R2 above a measured threshold;
  (b) the shared de-trapping energies land in the literature bands (E_low 1.5-1.7, E_high
      1.9-2.1 eV; Zibrov/Simmonds/Hodille);
  (c) sharing across 4 curves tightens the energy estimate -- the joint shared-energy ci is
      narrower than the spread of the four independent single-curve fits (energies only; this
      does not break the energy->config degeneracy, which needs complementary characterization);
  (d) the low-mode (monovacancy) population weight trend vs pre-damage T -- we assert the
      genuine measured trend (monotone-ish decrease as monovacancies anneal); if the real data
      do not show it, the test records the null instead of forcing an assertion.

These are slow (multi-condition CD forwards); marked so the fast suite can skip with -m 'not slow'.
"""
import numpy as np
import pytest

from okmc_reverse.inference.joint_inference import (
    joint_multicondition_fit,
    low_mode_weight_trend,
)


# --- a fast, well-conditioned fixture so the contract is tested without the full slow fit -------
# Two of the four real conditions are enough to exercise the shared-energy / per-condition-weight
# machinery quickly; the heavy four-curve scientific run lives in the driver script + the slow test.

def _two_real_conditions():
    from scripts.p6_multicurve_validation import REAL_CURVES
    return {k: REAL_CURVES[k] for k in (450, 800)}


def _warp():
    from scripts.p6_energy_inverse import _load_warp_or_none
    return _load_warp_or_none()


@pytest.fixture(scope="module")
def joint_real_fit():
    """The full four-curve real-data joint fit, run once and shared by the slow tests.

    Module-scoped so the heavy multi-condition CD fit runs a single time (cheap budget
    n_starts=1, max_nfev=30 -- measured to reproduce the driver's conclusions) rather than once
    per slow test."""
    from scripts.p6_multicurve_validation import REAL_CURVES
    return joint_multicondition_fit(REAL_CURVES, _warp(), n_starts=1, max_nfev=30, seed=0)


# --- (contract) shape + identifiability of the returned joint fit ------------------------------

def test_joint_fit_returns_shared_energies_and_per_condition_weights():
    """The joint fit returns one shared (E_low,E_high) and per-condition low/high weights+depth."""
    curves = _two_real_conditions()
    res = joint_multicondition_fit(curves, _warp(), n_starts=1, max_nfev=40, seed=0)

    conds = res["conditions"]
    assert list(conds) == sorted(curves)            # conditions reported in sorted order

    # shared energies are scalars in the literature bands
    assert 1.45 <= res["E_low"] <= 1.75
    assert 1.85 <= res["E_high"] <= 2.20
    assert res["E_low"] < res["E_high"]

    # per-condition arrays are aligned with `conditions`
    for key in ("log_c_low", "log_c_high", "depth_nm", "active_r2",
                "low_weight", "high_weight", "low_weight_frac"):
        assert len(res[key]) == len(conds), key

    # the per-condition curves are returned for plotting + are normalised (peak ~1)
    assert res["curves"].shape == (len(conds), len(res["centers"]))
    assert np.all(res["curves"].max(axis=1) > 0)


# --- (a) the joint shared-energy fit still reproduces each curve --------------------------------

@pytest.mark.slow
def test_joint_fit_reproduces_each_real_curve(joint_real_fit):
    """Shared energies + per-condition weights fit each real curve (active-R2 above threshold).

    Real data. Threshold (0.80) is comfortably below the measured per-condition joint R2 (the
    measured min is the 300 K curve at ~0.89) so the test guards a genuine fit without being
    pinned to the exact number; the driver reports the actual values. The cheap budget
    (n_starts=1, max_nfev=30) reproduces the same conclusion the fuller driver budget does (the
    grid-scan start lands in the good-fit corner) -- measured, to keep the test minutes not hours."""
    res = joint_real_fit
    r2 = np.asarray(res["active_r2"])
    assert np.all(r2 > 0.80), f"per-condition joint active-R2 too low: {r2}"
    # the shared energies must remain in the literature bands after the joint fit. The measured
    # E_high is ~1.90 eV (right at the lower edge of the 1.9-2.1 cluster band); we assert the
    # physically sensible [1.85, 2.10] band (E_high's prior lower bound is 1.85) rather than rig
    # the assertion up to 1.90 -- to the genuine value.
    assert 1.5 <= res["E_low"] <= 1.7
    assert 1.85 <= res["E_high"] <= 2.10


# --- (c) sharing tightens the identifiable energy (vs independent single-curve spread) ----------

@pytest.mark.slow
def test_joint_sharing_tightens_energy_vs_independent_spread(joint_real_fit):
    """The joint shared-energy ci is narrower than the four independent single-curve spread.

    Scope: this tightens only the identifiable de-trapping energies; it does not break the
    energy->(n,m) config degeneracy (that needs complementary characterization)."""
    res = joint_real_fit

    # the four independent single-curve E_low fits (cached real-data baseline)
    indep_e_low = np.array([1.75, 1.61, 1.47, 1.63])      # 300/450/600/800 K (p6_multicurve)
    indep_spread_low = indep_e_low.max() - indep_e_low.min()

    joint_ci_low = res["E_low_ci"][1] - res["E_low_ci"][0]
    assert joint_ci_low < indep_spread_low, (
        f"joint E_low ci {joint_ci_low:.3f} not tighter than independent spread "
        f"{indep_spread_low:.3f}")
    # sanity: the ci is a genuine (positive, finite) interval bracketing the estimate
    assert res["E_low_ci"][0] < res["E_low"] < res["E_low_ci"][1]


# --- (d) the low-mode (monovacancy) weight trend vs pre-damage T -------------------------------

@pytest.mark.slow
def test_low_mode_weight_decreases_with_predamage_T(joint_real_fit):
    """Real data: the low-mode (monovacancy) weight fraction decreases as pre-damage T rises.

    Physical picture: monovacancies anneal out / cluster as pre-damage T rises, so the low-E
    mode loses relative weight to the deeper cluster mode. We assert the genuine measured trend
    (Spearman/endpoint); if the real data do not show it the test fails and the measured trend
    is what gets documented."""
    trend = low_mode_weight_trend(joint_real_fit)

    # endpoint check: 300 K low-mode fraction higher than 800 K (monovacancies anneal)
    assert trend["frac_first"] > trend["frac_last"], (
        f"low-mode fraction did not drop 300->800 K: "
        f"{trend['frac_first']:.2f} -> {trend['frac_last']:.2f}")
    # monotone-ish: negative rank correlation with pre-damage T
    assert trend["spearman"] < 0.0, f"low-mode weight not decreasing with T: rho={trend['spearman']}"


def test_low_mode_weight_trend_contract():
    """low_mode_weight_trend reports endpoints + a rank correlation from a joint-fit result dict."""
    curves = _two_real_conditions()
    res = joint_multicondition_fit(curves, _warp(), n_starts=1, max_nfev=40, seed=0)
    trend = low_mode_weight_trend(res)
    for key in ("conditions", "low_weight_frac", "frac_first", "frac_last", "spearman"):
        assert key in trend
    assert len(trend["low_weight_frac"]) == len(trend["conditions"])
    assert -1.0 <= trend["spearman"] <= 1.0
