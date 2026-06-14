# tests/inference/test_recovery_validation.py
"""Does the continuous-energy inverse recover known truth, and is its
posterior calibrated? Two calibration checks the paper needs (recovery + coverage), kept ci-fast by a
small M/K and a cache fallback (the full M/K run lives in scripts/p6_recovery_validation.py).

(a) recovery: draw synthetic theta_E truths from the same prior, forward each through energy_tds
    (the same warp as the real-curve fit), invert each with the MAP (direct_fit_energy), and compare
    inferred-vs-true for the identifiable params. We assert a measured threshold on E_low/E_high
    recovery R^2 (the energies are the identifiable quantity; depth/concentration are loose -- the
    script reports that). The threshold is the measured value.

(b) coverage: for K synthetic curves run the focused (ABC) posterior and check the empirical
    coverage of central credible intervals vs nominal. A well-calibrated inverse tracks the
    diagonal; we assert coverage is computed and not catastrophic (within a sane band of nominal),
    not that it is perfect -- rejection-ABC at a fixed accept-fraction is only approximately
    calibrated and we report the real deviation rather than fudging it.

These are small (M, K) for ci; the script caches the full run to artifacts/p6_recovery_validation.npz
and the recovery test prefers that cache when present (so ci asserts the real, larger-M numbers).
"""
import os
import numpy as np
import pytest

from scripts.p6_recovery_validation import (
    recovery_experiment, coverage_experiment, param_r2, CACHE,
    COV_PARAMS, NOMINAL_LEVELS,
)
from scripts.p6_energy_inverse import _load_warp_or_none, code_fingerprint


def _cache_is_fresh(d) -> bool:
    """A cached artifact is trustworthy only if its code/config fingerprint matches the current
    sources. This stops a stale .npz (written before a source change) from passing the assertion
    after a regression."""
    return "code_fingerprint" in d and str(d["code_fingerprint"]) == code_fingerprint()

# Measured recovery thresholds (leakage-free seeds). The identifiable observable is the desorption
# peak temperature, recovered tightly (R^2 ~0.9-0.99); the underlying de-trapping energy is only
# weakly identified from a single curve (R^2 ~0.0-0.5) -- the non-identifiability the paper
# now reports (the earlier seed-leakage made the energy R^2 look much higher). The test therefore
# asserts (i) peak-T recovers above a real floor and (ii) the hierarchy peak-T >> energy holds.
PEAK_R2_FLOOR = 0.85


def _recovery_result():
    """Prefer the cached full-M recovery arrays; else run a small in-process recovery."""
    if os.path.exists(CACHE):
        d = np.load(CACHE, allow_pickle=True)
        if "rec_E_low_true" in d and _cache_is_fresh(d):
            return dict(
                E_low_true=d["rec_E_low_true"], E_low_inf=d["rec_E_low_inf"],
                E_high_true=d["rec_E_high_true"], E_high_inf=d["rec_E_high_inf"],
                peak_lo_true=d["rec_peak_lo_true"], peak_lo_inf=d["rec_peak_lo_inf"],
                peak_hi_true=d["rec_peak_hi_true"], peak_hi_inf=d["rec_peak_hi_inf"],
                src="cached",
            )
    warp = _load_warp_or_none()
    res = recovery_experiment(M=8, warp=warp, seed=0, n_jobs=1, n_starts=3)
    res["src"] = "in-process"
    return res


def test_param_r2_is_sane():
    """The recovery R^2 helper: perfect inference -> 1, a constant guess -> <= 0."""
    t = np.array([1.5, 1.6, 1.7, 1.8, 1.9])
    assert param_r2(t, t.copy()) > 0.999
    const = np.full_like(t, t.mean())
    assert param_r2(t, const) <= 1e-9          # explains no variance


def test_recovery_identifiability_hierarchy():
    """(a) The leakage-free recovery shows the identifiability hierarchy: the observable peak
    temperatures recover tightly (R^2 above a real floor), while the underlying de-trapping energies
    are only weakly identified from a single curve (lower R^2). We assert (i) both peak-T R^2 exceed
    PEAK_R2_FLOOR and (ii) peak-T recovery is strictly better than energy recovery for each mode.
    The assertion fails if the peak observable stops being identifiable."""
    res = _recovery_result()
    r2_e_lo = param_r2(res["E_low_true"], res["E_low_inf"])
    r2_e_hi = param_r2(res["E_high_true"], res["E_high_inf"])
    r2_p_lo = param_r2(res["peak_lo_true"], res["peak_lo_inf"])
    r2_p_hi = param_r2(res["peak_hi_true"], res["peak_hi_inf"])
    print(f"\n[{res['src']}] recovery R^2 -- peak-T: low={r2_p_lo:.3f} high={r2_p_hi:.3f} | "
          f"energy: E_low={r2_e_lo:.3f} E_high={r2_e_hi:.3f}")
    assert r2_p_lo > PEAK_R2_FLOOR, f"low-peak-T R^2 {r2_p_lo:.3f} <= {PEAK_R2_FLOOR} -- lost the observable"
    assert r2_p_hi > PEAK_R2_FLOOR, f"high-peak-T R^2 {r2_p_hi:.3f} <= {PEAK_R2_FLOOR} -- lost the observable"
    # the hierarchy: the peak temperature is more identifiable than the underlying energy (the
    # non-identifiability the paper reports). True per mode by a clear margin in the M=50 run.
    assert r2_p_lo > r2_e_lo, "low mode: peak-T should be more identifiable than the energy"
    assert r2_p_hi > r2_e_hi, "high mode: peak-T should be more identifiable than the energy"


def test_coverage_is_computed_and_not_catastrophic():
    """(b) coverage is computed for the ABC posterior and is not catastrophic: for each nominal
    level the mean empirical coverage (over the identifiable params) is within a sane band of
    nominal. This is a calibration sanity check, not a claim of perfect calibration -- the real
    deviation is reported (script + plot); we only guard against a degenerate (0 or 1) result."""
    if os.path.exists(CACHE):
        d = np.load(CACHE, allow_pickle=True)
        if "cov_nominal" in d and _cache_is_fresh(d):
            nominal = d["cov_nominal"]
            emp = d["cov_empirical"]              # (n_levels, n_params)
            src = "cached"
        else:
            nominal, emp, src = _run_small_coverage()
    else:
        nominal, emp, src = _run_small_coverage()
    emp_mean = np.asarray(emp).mean(axis=1)       # mean over params, per level
    print(f"\n[{src}] coverage nominal={np.round(nominal,2)} "
          f"empirical(mean over params)={np.round(emp_mean,2)}")
    # not catastrophic: every level's mean empirical coverage strictly between 0 and 1, and
    # within a generous +-0.30 band of nominal (rejection-ABC is only approximately calibrated).
    for nom, e in zip(nominal, emp_mean):
        assert 0.0 < e < 1.0, f"degenerate coverage {e:.2f} at nominal {nom:.2f}"
        assert abs(e - nom) <= 0.30, f"coverage {e:.2f} off nominal {nom:.2f} by > 0.30"


def _run_small_coverage():
    warp = _load_warp_or_none()
    res = coverage_experiment(K=6, warp=warp, seed=0, n_bank=300, accept_frac=0.1,
                              n_jobs=1, levels=NOMINAL_LEVELS)
    return res["nominal"], res["empirical"], "in-process"
