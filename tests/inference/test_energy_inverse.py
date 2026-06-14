# tests/inference/test_energy_inverse.py
"""P6 -- the payoff: the continuous-energy forward+inverse fits the real Fig.10b D-TDS curve
(low ~590 K and high ~750 K) with a resolved valley, not just the right peak positions.

History (): the first P6 fit reported "both peaks within 40 K" but that metric measured
only peak position -- the curve itself was a washed-out plateau (active-window R2~0.87 but
valley/peak ~0.88 vs the real 0.67). A 9216-point grid scan then proved the same forward fits
the real curve at active-R2 0.97 with a clean valley (0.69) using a simple K=2 (two dilute
energy modes). So this test now asserts the shape, not just the peaks:

  direct-fit active-R2 > 0.92  and  valley/peak < 0.80  and  both peaks within 40 K.

The direct fit (scripts.p6_energy_inverse.direct_fit_energy) is the point estimate -- the
right tool for one target curve (the amortized NPE is broad here; the good-fit region is a narrow
corner). The test loads the cached fit if present (ci time); else it runs a quick direct fit.
The assertion fails if the forward cannot fit the real curve in shape.
"""
import os
import numpy as np

from scripts.p6_energy_inverse import (
    direct_fit_energy, modal_peaks, active_r2, valley_peak_ratio, real_obs,
    _load_warp_or_none, code_fingerprint, CACHE, REAL_LOW, REAL_HIGH, CENTERS, SPLIT,
)

TOL_K = 40.0


def _load_or_fit():
    """Prefer the cached direct fit from the script (only if its fingerprint matches the current
    sources, so a stale cache cannot mask a regression); else run a quick direct fit."""
    obs_n = real_obs() / max(real_obs().max(), 1e-12)
    if os.path.exists(CACHE):
        d = np.load(CACHE, allow_pickle=True)
        fresh = "code_fingerprint" in d and str(d["code_fingerprint"]) == code_fingerprint()
        if "r2_star" in d and fresh:             # the current (direct-fit) cache layout, not stale
            lp = float(d["low_peak"]); hp = float(d["high_peak"])
            return (float(d["r2_star"]), float(d["valley_star"]),
                    (lp if lp > 0 else None), (hp if hp > 0 else None), "cached")
    warp = _load_warp_or_none()
    theta_star, curve_star, r2, valley = direct_fit_energy(obs_n, warp, n_starts=5, seed=0)
    lp, hp = modal_peaks(curve_star)
    return r2, valley, lp, hp, "in-process"


def test_modal_peaks_splits_a_bimodal_curve():
    """The peak finder separates a synthetic bimodal curve into low/high halves at 690 K."""
    curve = (np.exp(-0.5 * ((CENTERS - 590.0) / 30.0) ** 2)
             + np.exp(-0.5 * ((CENTERS - 750.0) / 30.0) ** 2))
    lo, hi = modal_peaks(curve)
    assert lo is not None and hi is not None
    assert abs(lo - 590.0) <= 15.0 and abs(hi - 750.0) <= 15.0
    assert lo < CENTERS[SPLIT] <= hi


def test_active_r2_and_valley_are_sane():
    """The shape metrics behave: a perfect copy scores R2=1; a flat plateau has no valley."""
    obs_n = real_obs() / real_obs().max()
    assert active_r2(obs_n.copy(), obs_n) > 0.999
    # the real curve has a clean valley (well below 1); a flat line has valley/peak ~1
    assert valley_peak_ratio(obs_n) < 0.80
    flat = np.ones_like(CENTERS)
    assert valley_peak_ratio(flat) > 0.95


def test_continuous_energy_FITS_real_curve_shape_not_just_peaks():
    """The payoff: the continuous-energy forward fits the real Fig.10b curve in shape --
    active-R2 > 0.92 and a resolved valley (valley/peak < 0.80) and both peaks within 40 K.
    This is what the discrete (n,m) theta could not do (it quantized the energies and lost the
    low mode); and it is stronger than the peak-position-only metric that earlier masked a
    washed-out plateau. Fails if the forward cannot fit."""
    r2, valley, lp, hp, src = _load_or_fit()
    real_valley = valley_peak_ratio(real_obs() / real_obs().max())
    print(f"\n[{src}] direct fit: active-R2={r2:.3f}  valley/peak={valley:.2f} "
          f"(real {real_valley:.2f})  peaks low={lp} high={hp}")
    assert lp is not None and hp is not None, "a peak was missing -> not a resolved two-peak fit"
    assert r2 > 0.92, f"active-R2 {r2:.3f} <= 0.92 -- the forward did not fit the real curve shape"
    assert valley < 0.80, f"valley/peak {valley:.2f} >= 0.80 -- washed-out plateau, peaks not resolved"
    assert abs(lp - REAL_LOW) <= TOL_K, f"low peak {lp:.0f} K not within {TOL_K:.0f} K of {REAL_LOW:.0f}"
    assert abs(hp - REAL_HIGH) <= TOL_K, f"high peak {hp:.0f} K not within {TOL_K:.0f} K of {REAL_HIGH:.0f}"
